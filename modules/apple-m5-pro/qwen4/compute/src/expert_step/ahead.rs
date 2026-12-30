//! Which experts to read before a block asks for them.
//!
//! The route of a block leaves a [`Guess`] for each row. A [`Planner`] turns them
//! into experts by a [`ReadAhead`] rule, for the device and for [`count`], which
//! runs the same rule over a recorded [`Trace`].

use super::shared::{Guess, Guesses};
use crate::routing::{BLOCKS, EXPERTS, KEYS, USED};
use std::io;
use std::str::FromStr;

/// Where a guess comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The router of the next block on the rows of this one, as in Splash. The
    /// next block asks at once.
    NextBlock,
    /// The best experts that this block did not choose. It asks in the next pass.
    SameBlock,
    /// An expert that both name: the next block's router now, and the scores of
    /// that block in the pass before.
    Agreed,
}

/// A rule for guesses. It parses from its source and what differs from the
/// defaults, as in `next-block:most=2:least=0.1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadAhead {
    pub source: Source,
    /// Guesses for each block of a pass.
    pub most: usize,
    /// What a guess has to weigh. Of `NextBlock`, the routing weights added over
    /// the rows. Of `SameBlock`, the weight as a share of that of the row's last
    /// expert, added over the rows.
    pub least: f32,
    /// Guesses only while recent passes miss this many experts or more.
    pub misses: f32,
    /// Guesses only in the passes that begin before this token after the prompt, which is
    /// token 0. The engine takes the rooms back after them.
    pub first: Option<u32>,
    /// Counts a row by the chance that its token stays, not each row alike.
    pub likely: bool,
}

impl ReadAhead {
    /// Tokens after the prompt within which the default rule guesses.
    pub const START_TOKENS: u32 = 256;
    /// The default rule of an engine. It reads ahead at the start of a reply, where the
    /// store misses most, and makes no guess after that (QWEN4-49).
    pub const START: Self = Self { most: 2, misses: 4.0, first: Some(Self::START_TOKENS), ..Self::new(Source::NextBlock) };

    pub const fn new(source: Source) -> Self {
        Self { source, most: 1, least: 0.0, misses: 0.0, first: None, likely: false }
    }

    /// Whether a pass that begins `after` tokens behind the prompt can have guesses.
    pub fn reaches(&self, after: u32) -> bool {
        self.first.is_none_or(|first| after < first)
    }

    /// What the route has to write for this rule.
    pub fn guesses(&self) -> Guesses {
        if self.source == Source::SameBlock { Guesses::SameBlock } else { Guesses::Both }
    }

    /// Rooms that hold every guess until its block has asked. Those for the next
    /// block live for one block, and a few reads can last longer.
    pub fn rooms(&self) -> usize {
        self.most * if self.source == Source::SameBlock { BLOCKS } else { 8 }
    }
}

impl FromStr for ReadAhead {
    type Err = io::Error;

    fn from_str(text: &str) -> io::Result<Self> {
        let wrong = |part: &str| io::Error::new(io::ErrorKind::InvalidInput, format!("{part} is no part of a read-ahead rule"));
        let mut parts = text.split(':');
        let mut rule = Self::new(match parts.next() {
            Some("next-block") => Source::NextBlock,
            Some("same-block") => Source::SameBlock,
            Some("agreed") => Source::Agreed,
            _ => return Err(wrong(text)),
        });
        for part in parts {
            let number = |value: &str| value.parse::<f32>().ok().filter(|value| *value >= 0.0).ok_or_else(|| wrong(part));
            match part.split_once('=') {
                Some(("most", value)) => rule.most = value.parse().ok().filter(|most| *most > 0).ok_or_else(|| wrong(part))?,
                Some(("least", value)) => rule.least = number(value)?,
                Some(("misses", value)) => rule.misses = number(value)?,
                Some(("first", value)) => rule.first = Some(value.parse().ok().filter(|first| *first > 0).ok_or_else(|| wrong(part))?),
                None if part == "likely" => rule.likely = true,
                _ => return Err(wrong(part)),
            }
        }
        Ok(rule)
    }
}

/// Passes in which a miss loses half its weight in the recent count.
const HALF_LIFE: f32 = 8.0;

/// A rule and what it remembers of earlier passes.
#[derive(Debug, Clone)]
pub struct Planner {
    rule: Option<ReadAhead>,
    /// The chance of each row of the pass. A row past the end counts as sure.
    chances: Vec<f32>,
    /// For each block, the experts that its last scores would have used next, best first.
    unchosen: Vec<Vec<u32>>,
    /// Experts missed in a recent pass, a mean that fades.
    missed: f32,
    active: bool,
}

impl Planner {
    pub fn new(rule: Option<ReadAhead>) -> Self {
        Self { rule, chances: Vec::new(), unchosen: vec![Vec::new(); BLOCKS], missed: f32::INFINITY, active: false }
    }

    /// Forgets what earlier passes missed, so that the first ones of a reply guess.
    pub fn restart(&mut self) {
        self.missed = f32::INFINITY;
    }

    /// Begins a pass `after` tokens behind the prompt, or one that has no rooms for
    /// guesses, and says what its routes have to write.
    pub fn begin(&mut self, chances: &[f32], after: Option<u32>) -> Guesses {
        self.chances = chances.to_vec();
        self.active = self.rule.is_some_and(|rule| self.missed >= rule.misses && after.is_some_and(|after| rule.reaches(after)));
        // An idle rule keeps no old scores.
        if !self.active {
            self.unchosen.iter_mut().for_each(Vec::clear);
        }
        self.rule.filter(|_| self.active).map_or(Guesses::Off, |rule| rule.guesses())
    }

    pub fn rule(&self) -> Option<ReadAhead> {
        self.rule
    }

    pub fn active(&self) -> bool {
        self.active
    }

    /// The experts to read once `block` has its own, best first, by key. `rows`
    /// has the guess of each row, and `absent` tells which experts are not in the store.
    pub fn choose(&mut self, block: usize, rows: &[Guess], absent: impl Fn(u32) -> bool) -> Vec<u32> {
        let Some(rule) = self.rule.filter(|_| self.active) else { return Vec::new() };
        let chance = |row: usize| if rule.likely { self.chances.get(row).copied().unwrap_or(1.0) } else { 1.0 };
        let same = || same_block(block, rows, chance);
        let next = || {
            let mut found = next_block(block, rows, chance);
            found.retain(|&(key, _)| absent(key));
            found
        };
        let mut found = match rule.source {
            Source::SameBlock => same(),
            Source::NextBlock => next(),
            Source::Agreed => {
                let mut found = next();
                if let Some(before) = self.unchosen.get(block + 1) {
                    found.retain(|(key, _)| before.contains(key));
                }
                let same = same().into_iter().map(|(key, _)| key).collect();
                self.unchosen[block] = same;
                found
            }
        };
        found.retain(|&(_, weight)| weight >= rule.least);
        found.truncate(rule.most);
        found.into_iter().map(|(key, _)| key).collect()
    }

    /// Ends a pass that missed so many experts.
    pub fn end(&mut self, missed: usize) {
        let missed = missed as f32;
        let kept = 0.5_f32.powf(1.0 / HALF_LIFE);
        self.missed = if self.missed.is_finite() { kept * self.missed + (1.0 - kept) * missed } else { missed };
    }
}

/// Adds a weight to that of an expert.
fn add(sums: &mut Vec<(u32, f32)>, key: u32, weight: f32) {
    match sums.iter_mut().find(|(other, _)| *other == key) {
        Some((_, sum)) => *sum += weight,
        None => sums.push((key, weight)),
    }
}

/// The heaviest first, and the lower key first among equals.
fn sorted(mut sums: Vec<(u32, f32)>) -> Vec<(u32, f32)> {
    sums.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    sums
}

/// The experts that the next block's router chooses for the rows, with their
/// routing weights added over the rows, as Splash ranks them (`ExpertStore.cpp:830-852`).
pub fn next_block(block: usize, rows: &[Guess], chance: impl Fn(usize) -> f32) -> Vec<(u32, f32)> {
    let mut sums = Vec::new();
    for (row, guess) in rows.iter().enumerate() {
        let Some(next) = &guess.next else { continue };
        let weights = next.map(|(_, score)| (score - next[0].1).exp());
        let total: f32 = weights.iter().sum();
        for (&(expert, _), weight) in next.iter().zip(weights) {
            add(&mut sums, ((block + 1) * EXPERTS) as u32 + expert, chance(row) * weight / total);
        }
    }
    sorted(sums)
}

/// The absent experts that came closest to being chosen, each with its weight as
/// a share of that of the row's last expert, added over the rows that name it.
pub fn same_block(block: usize, rows: &[Guess], chance: impl Fn(usize) -> f32) -> Vec<(u32, f32)> {
    let mut sums = Vec::new();
    for (row, guess) in rows.iter().enumerate() {
        if let Some((expert, score)) = guess.same {
            add(&mut sums, (block * EXPERTS) as u32 + expert, chance(row) * (score - guess.last).exp());
        }
    }
    sorted(sums)
}

/// What the routes of some passes guessed and what the blocks then missed, as
/// words. Read-ahead changes neither, so one trace serves every rule.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Trace(pub Vec<u32>);

/// Stands before a pass, where a block would have its number.
const PASS: u32 = u32::MAX;
/// Stands for no expert.
const NONE: u32 = u32::MAX;

/// A pass of a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct TracedPass {
    /// Tokens after the prompt when it began.
    pub after: u32,
    /// The chance of each row.
    pub chances: Vec<f32>,
    pub blocks: Vec<Traced>,
}

/// A block of a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct Traced {
    pub block: usize,
    /// The missing experts, by key.
    pub missing: Vec<u32>,
    pub rows: Vec<Guess>,
    /// For each row, a bit for each expert of `next` that is in the store.
    pub held: Vec<u32>,
}

impl Trace {
    /// Words of a row: its guess and `held`.
    const ROW: usize = 3 + 2 * USED + 1;

    pub fn begin(&mut self, chances: &[f32], after: u32) {
        self.0.extend([PASS, chances.len() as u32 + 1, after]);
        self.0.extend(chances.iter().map(|chance| chance.to_bits()));
    }

    pub fn block(&mut self, block: usize, missing: impl ExactSizeIterator<Item = u32>, rows: &[Guess], absent: impl Fn(u32) -> bool) {
        let next = rows.first().is_some_and(|guess| guess.next.is_some());
        self.0.extend([block as u32, missing.len() as u32]);
        self.0.extend(missing);
        self.0.extend([rows.len() as u32, next.into()]);
        for guess in rows {
            let (expert, score) = guess.same.unwrap_or((NONE, 0.0));
            self.0.extend([expert, score.to_bits(), guess.last.to_bits()]);
            let next = guess.next.unwrap_or_default();
            self.0.extend(next.iter().map(|(expert, _)| *expert));
            self.0.extend(next.iter().map(|(_, score)| score.to_bits()));
            let held = |expert: u32| u32::from(!absent(((block + 1) * EXPERTS) as u32 + expert));
            let held = if guess.next.is_some() { next.iter().enumerate().map(|(at, one)| held(one.0) << at).sum() } else { 0 };
            self.0.push(held);
        }
    }

    pub fn passes(&self) -> io::Result<Vec<TracedPass>> {
        let mut words = self.0.as_slice();
        let mut take = |count: usize| {
            let (own, rest) = words.split_at_checked(count)
                .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "The trace ends inside a block"))?;
            words = rest;
            io::Result::Ok(own)
        };
        let mut passes: Vec<TracedPass> = Vec::new();
        while let Ok(&[block, count]) = take(2) {
            let list = take(count as usize)?;
            if block == PASS {
                let (after, chances) = list.split_first()
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "The trace has a pass without a place"))?;
                passes.push(TracedPass { after: *after, chances: chances.iter().map(|word| f32::from_bits(*word)).collect(), blocks: Vec::new() });
                continue;
            }
            let &[rows, next] = take(2)? else { unreachable!("two words") };
            let (mut guesses, mut held) = (Vec::new(), Vec::new());
            for row in take(rows as usize * Self::ROW)?.chunks(Self::ROW) {
                let score = |at: usize| f32::from_bits(row[at]);
                guesses.push(Guess {
                    same: (row[0] != NONE).then(|| (row[0], score(1))),
                    last: score(2),
                    next: (next != 0).then(|| std::array::from_fn(|place| (row[3 + place], score(3 + USED + place)))),
                });
                held.push(row[Self::ROW - 1]);
            }
            let TracedPass { blocks, .. } = passes.last_mut()
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "The trace has a block before its first pass"))?;
            if block as usize >= BLOCKS || list.iter().any(|&key| key as usize >= KEYS) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, format!("The trace has no block {block} or no such expert")));
            }
            blocks.push(Traced { block: block as usize, missing: list.to_vec(), rows: guesses, held });
        }
        Ok(passes)
    }
}

/// What a rule does over a trace, if every read ends in time.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Count {
    pub passes: u64,
    /// Experts that were missing, and the blocks that missed one.
    pub missing: u64,
    pub waits: u64,
    /// Guesses read, those without a room, and those that a block used.
    pub read: u64,
    pub refused: u64,
    pub right: u64,
    /// Blocks that would still miss an expert.
    pub waits_left: u64,
    /// Passes in which the rule was active.
    pub active: u64,
}

/// Runs a rule over a trace, with so many rooms for the guesses. The rooms follow
/// the rules of [`crate::expert_store::Ahead`]. A pass at the start of a text begins a reply.
pub fn count(passes: &[TracedPass], rule: ReadAhead, rooms: usize) -> Count {
    let mut planner = Planner::new(Some(rule));
    let mut total = Count::default();
    // The guesses in the rooms, oldest first, and whether their block has passed.
    let mut held: Vec<(u32, bool)> = Vec::new();
    for TracedPass { after, chances, blocks } in passes {
        if *after == 0 {
            planner.restart();
        }
        planner.begin(chances, Some(*after));
        total.passes += 1;
        total.active += u64::from(planner.active());
        let mut missed = 0;
        for traced in blocks {
            let before = held.len();
            held.retain(|(key, _)| !traced.missing.contains(key));
            let right = before - held.len();
            total.right += right as u64;
            total.missing += traced.missing.len() as u64;
            total.waits += u64::from(!traced.missing.is_empty());
            total.waits_left += u64::from(right < traced.missing.len());
            missed += traced.missing.len();
            if !planner.active() {
                continue;
            }
            held.iter_mut().filter(|(key, _)| *key as usize / EXPERTS == traced.block).for_each(|(_, passed)| *passed = true);
            let absent = |key: u32| traced.rows.iter().zip(&traced.held).any(|(guess, held)| {
                guess.next.is_some_and(|next| next.iter().enumerate().any(|(at, (expert, _))| *expert == key % EXPERTS as u32 && held >> at & 1 == 0))
            });
            for key in planner.choose(traced.block, &traced.rows, absent) {
                if let Some(at) = held.iter().position(|(other, _)| *other == key) {
                    held[at].1 = false;
                    continue;
                }
                if held.len() == rooms {
                    let Some(at) = held.iter().position(|(_, passed)| *passed) else {
                        total.refused += 1;
                        continue;
                    };
                    held.remove(at);
                }
                held.push((key, false));
                total.read += 1;
            }
        }
        planner.end(missed);
    }
    total
}
