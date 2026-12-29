//! The speculation loop over a recorded text, without a device.
//!
//! The record has the target's odds along a text that the target sampled, and the
//! draft's candidates at every position of it. A cycle draws its guesses and tests
//! them under the condition that its tokens are those of the text, so the cycles
//! are distributed as those of a request that happened to give this text.

use super::{
    accept, Chances, Copied, Copier, Copies, Costs, Draws, Lattice, Node, Pace, Seeded, Shape,
    Share, Start, Tree, CANDIDATES, LEVELS, ROWS,
};
use std::collections::VecDeque;
use std::io;

/// The guesses of a run of the draft, which `Lattice` explains.
#[derive(Debug, Clone)]
pub struct Run {
    pub ids: [[u32; CANDIDATES]; LEVELS],
    pub scores: Vec<f32>,
    /// Levels with guesses.
    pub levels: usize,
}

impl Run {
    pub fn lattice(&self) -> Lattice<'_> {
        Lattice {
            ids: &self.ids,
            scores: &self.scores,
        }
    }

    /// What the run guesses after `kept` more tokens, the last of which is `token`.
    /// None if the run did not have that token as a candidate, or has no level left.
    pub fn rest(&self, kept: usize, token: u32) -> Option<Self> {
        if kept == 0 || kept >= self.levels {
            return None;
        }
        let before = self.ids[kept - 1].iter().position(|&id| id == token)?;
        const LEVEL: usize = CANDIDATES * CANDIDATES;
        let mut rest = Self {
            ids: self.ids,
            scores: vec![f32::NEG_INFINITY; Lattice::SCORES],
            levels: self.levels - kept,
        };
        rest.ids.rotate_left(kept);
        rest.scores[..rest.levels * LEVEL]
            .copy_from_slice(&self.scores[kept * LEVEL..self.levels * LEVEL]);
        rest.scores
            .copy_within(before * CANDIDATES..(before + 1) * CANDIDATES, 0);
        Some(rest)
    }
}

/// A text with the target's odds along it.
#[derive(Debug, Clone)]
pub struct Text {
    pub name: String,
    pub tokens: Vec<u32>,
    /// The known tokens of the first cycle and of the last one.
    pub starts: std::ops::RangeInclusive<usize>,
    /// By the number of tokens before: the odds of the next one, as the request
    /// samples it.
    pub odds: Vec<Vec<Share>>,
}

/// Which rows a pass checks.
#[derive(Debug, Clone, PartialEq)]
pub enum Rows {
    /// The loop's floor and the size it chose before the draft ran.
    Sized,
    /// The loop's floor and any number of rows.
    Free,
    /// A fixed floor for each row after the first.
    Floors([f64; ROWS]),
}

/// What a cycle takes, in milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// Of a pass, by its rows.
    pub pass: [f64; ROWS + 1],
    /// Milliseconds that a row without a sibling before it, and one with, takes more
    /// than the row at its place in the timed trees.
    pub alone: [f64; ROWS],
    pub beside: [f64; ROWS],
    pub draft: f64,
    /// The rest of a cycle.
    pub rest: f64,
}

/// When a cycle runs the draft.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Saving {
    /// Takes what the last run guessed after the kept tokens, if the draft gave its
    /// best token at least this share.
    pub leftover: Option<f64>,
    /// No guesses after a cycle, if the recent cycles kept fewer than this.
    pub poor: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Arm {
    pub shape: Shape,
    pub rows: Rows,
    /// The pass takes the time of the size chosen, not of the rows in it.
    pub whole: bool,
    pub costs: Costs,
    pub saving: Saving,
}

/// What the cycles of a replay did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tally {
    pub cycles: u64,
    pub tokens: u64,
    pub rows: u64,
    /// Those with a sibling before them.
    pub beside: u64,
    /// Cycles by the rows they checked.
    pub sizes: [u64; ROWS + 1],
    pub drafts: u64,
    pub milliseconds: f64,
    /// Cycles with a match in the text, and copied guesses kept.
    pub matches: u64,
    pub copied: u64,
    /// Tokens and milliseconds of each cycle, at its first known token.
    pub trace: Vec<(usize, u32, f64)>,
    /// The guesses after the rows that the text went through.
    pub guesses: Vec<Guess>,
}

/// What the loop expected of a guess, and what came of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Guess {
    pub copied: bool,
    pub level: usize,
    /// Its place among the tests of its row, and the draft's odds of it.
    pub order: usize,
    pub odds: f64,
    pub cap: f64,
    pub chance: f64,
    /// Whether the text went on with it.
    pub taken: bool,
}

/// Guesses and tests that end in the tokens of the text.
///
/// Only the draws that decide a token are conditioned: those of the rows that the
/// text goes through. A row that gets no pass, or that the text leaves, draws as in
/// any request, and nothing reads its draws.
struct Follow<'a, R> {
    random: &'a mut Seeded,
    text: &'a Text,
    /// The known tokens before the cycle.
    start: usize,
    run: &'a Run,
    shape: Shape,
    /// Whether a node gets a row of the pass, if every node before it did.
    row: R,
    closed: bool,
    /// The last row on the text, if the target kept a guess after it.
    tip: Option<usize>,
    /// The index and the level of a row on the text that has drawn nothing yet, with
    /// its copied guess.
    pending: Option<(usize, usize, Option<u32>)>,
    draws: VecDeque<usize>,
    tests: VecDeque<usize>,
    testing: bool,
}

/// A row's draws and tests, repeated until they give `token`. The rule is that of
/// `accept`. A copied guess is tested before the ones drawn from `odds`, which has
/// no share of it. Returns the places drawn, the picks of the tests, and whether a
/// guess was kept. It takes about as many tries as the token's share goes into one,
/// so `possible` comes first.
fn conditioned(
    random: &mut Seeded,
    (copied, odds, ids): (Option<u32>, &[f64], &[u32; CANDIDATES]),
    children: usize,
    target: &[Share],
    token: u32,
) -> (Vec<usize>, Vec<usize>, bool) {
    let wanted = target
        .iter()
        .position(|share| share.0 == token)
        .expect("the target can give the token");
    let total: f64 = target.iter().map(|share| share.1).sum();
    loop {
        let (mut left, mut places) = (odds.to_vec(), Vec::with_capacity(children));
        while places.len() < children && left.iter().sum::<f64>() > 0.0 {
            let place = random.pick(&left);
            left[place] = 0.0;
            places.push(place);
        }
        let mut draft = odds.to_vec();
        let mut rest: Vec<f64> = target.iter().map(|share| share.1 / total).collect();
        let mut tests = Vec::with_capacity(children + 2);
        let mut kept = None;
        for (guess, place) in copied
            .map(|token| (token, None))
            .into_iter()
            .chain(places.iter().map(|&place| (ids[place], Some(place))))
        {
            let sum: f64 = draft.iter().sum();
            let guessed = |id| match place {
                None => f64::from(u8::from(id == guess)),
                Some(_) => ids
                    .iter()
                    .position(|&other| other == id)
                    .map_or(0.0, |place| draft[place] / sum),
            };
            let own = target
                .iter()
                .position(|share| share.0 == guess)
                .map_or(0.0, |own| rest[own]);
            let keep = (own / guessed(guess)).min(1.0);
            tests.push(random.pick(&[keep, 1.0 - keep]));
            let next: Vec<f64> = rest
                .iter()
                .zip(target)
                .map(|(&own, share)| (own - guessed(share.0)).max(0.0))
                .collect();
            let sum: f64 = next.iter().sum();
            if tests.last() == Some(&0) || sum <= 0.0 {
                kept = Some(guess);
                break;
            }
            rest = next.into_iter().map(|share| share / sum).collect();
            place.into_iter().for_each(|place| draft[place] = 0.0);
        }
        if kept == Some(token) {
            return (places, tests, true);
        }
        if kept.is_none() && random.pick(&rest) == wanted {
            tests.push(wanted);
            return (places, tests, false);
        }
    }
}

/// The least share of the target's odds that a token of a sampled text may have.
const LEAST: f64 = 1e-6;

/// Whether the recorded odds can have given the text. Those of another run may not.
fn possible(text: &Text) -> io::Result<()> {
    // A cycle from the last start reads to the end of the text.
    for start in *text.starts.start()..text.tokens.len() {
        let (token, odds) = (text.tokens[start], &text.odds[start]);
        let total: f64 = odds.iter().map(|share| share.1).sum();
        let own = odds
            .iter()
            .find(|share| share.0 == token)
            .map_or(0.0, |share| share.1 / total);
        if own.is_nan() || own < LEAST {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!(
                "{}: token {token} at {start} has a share of {own:e} in the recorded odds, so the text was not sampled from them", text.name
            )));
        }
    }
    Ok(())
}

impl<R> Follow<'_, R> {
    /// Draws for the last row on the text, from the odds of its first draw. A row
    /// that draws nothing has none.
    fn settle(&mut self, odds: &[f64]) {
        let Some((index, level, copied)) = self.pending.take() else {
            return;
        };
        let known = self.start + level;
        let none = [0; CANDIDATES];
        let ids = self.run.ids.get(level).unwrap_or(&none);
        let (places, tests, kept) = conditioned(
            self.random,
            (copied, odds, ids),
            self.shape.children,
            &self.text.odds[known],
            self.text.tokens[known],
        );
        self.draws.extend(places);
        self.tests.extend(tests);
        self.tip = kept.then_some(index);
    }
}

impl<R: Fn(&[Node], &Node) -> bool> Draws for Follow<'_, R> {
    fn enter(&mut self, nodes: &[Node], node: &Node) {
        self.settle(&[]);
        self.closed = self.closed || !(self.row)(nodes, node);
        let known = self.start + node.level;
        let on = node.parent.is_none()
            || node.parent == self.tip && self.text.tokens[known - 1] == node.token;
        if self.closed || !on || self.shape.temperature == 0.0 {
            return;
        }
        self.tip = None;
        self.pending = Some((
            nodes.len(),
            node.level,
            node.children.first().map(|child| child.token),
        ));
    }

    fn pick(&mut self, weights: &[f64]) -> usize {
        if self.testing {
            return self
                .tests
                .pop_front()
                .unwrap_or_else(|| self.random.pick(weights));
        }
        self.settle(weights);
        self.draws
            .pop_front()
            .unwrap_or_else(|| self.random.pick(weights))
    }
}

/// Cycles that the average of the kept guesses goes back over.
const RECENT: f64 = 8.0;

/// Runs the cycles of a request that gives the text. `draft` gives the run of the
/// draft after a number of known tokens, and can look at the cycles so far. `copies` has
/// what earlier replies showed about copied guesses, and learns from this one.
pub fn replay(
    text: &Text,
    mut draft: impl FnMut(usize, &Tally) -> Run,
    table: &Table,
    arm: &Arm,
    copies: &mut Copies,
    seed: u64,
) -> io::Result<Tally> {
    if arm.shape.temperature != 0.0 {
        possible(text)?;
    }
    let mut random = Seeded::new(seed);
    let mut pace = Pace::new(arm.costs, false);
    // Leftover guesses are kept less often than those of a new run.
    let mut chances = [
        Chances::new(arm.shape.temperature),
        Chances::new(arm.shape.temperature),
    ];
    let mut tally = Tally::default();
    let mut copier = Copier::default();
    let (mut start, last) = (*text.starts.start(), *text.starts.end());
    let mut old: Option<Run> = None;
    let mut recent = arm.saving.poor.unwrap_or(0.0) + 1.0;
    while start <= last {
        let token = text.tokens[start - 1];
        let known = &text.tokens[..start];
        let copied = arm.shape.lookup.map_or_else(Copied::default, |shortest| {
            copier.read(known, (shortest, arm.shape.trust), copies)
        });
        let plain = arm.saving.poor.is_some_and(|floor| recent < floor);
        let run = match old.take() {
            Some(run) if !plain => (run, 1),
            _ => (draft(start, &tally), 0),
        };
        let (run, age) = run;
        let beside = if matches!(arm.rows, Rows::Floors(_)) {
            arm.shape.beside
        } else {
            pace.less()
        };
        let shape = Shape {
            levels: if plain {
                0
            } else {
                arm.shape.levels.min(run.levels)
            },
            beside,
            ..arm.shape
        };
        let size = if arm.rows == Rows::Sized {
            pace.size(shape.rows, &copies.ahead(&copied))
        } else {
            shape.rows
        };
        let cut = pace.cut();
        let row = |nodes: &[Node], node: &Node| {
            let floors = if let Rows::Floors(floors) = &arm.rows {
                floors
            } else {
                &cut
            };
            let place = nodes.len();
            place == 0
                || place < size
                    && node.chance - floors[place]
                        + if node.beside {
                            shape.beside[place]
                        } else {
                            0.0
                        }
                        >= 0.0
        };
        let mut follow = Follow {
            random: &mut random,
            text,
            start,
            run: &run,
            shape,
            row,
            closed: false,
            tip: None,
            pending: None,
            draws: VecDeque::new(),
            tests: VecDeque::new(),
            testing: false,
        };
        let left = text.tokens.len() - start;
        let from = Start {
            token,
            copied: &copied,
            left,
            stops: &[],
        };
        let mut tree = Tree::grow(
            &from,
            &run.lattice(),
            &shape,
            (&chances[age], copies),
            &mut follow,
        );
        follow.settle(&[]);
        tree.rows = (0..tree.nodes.len())
            .take_while(|&index| (follow.row)(&tree.nodes[..index], &tree.nodes[index]))
            .count();
        follow.testing = true;
        let kept = accept(&tree, &mut follow, |row| {
            Ok(text.odds[start + tree.nodes[row].level].clone())
        })?;
        if kept.tokens != text.tokens[start..start + kept.tokens.len()] {
            return Err(io::Error::other(format!(
                "{}: a cycle after {start} tokens left the text",
                text.name
            )));
        }
        let rows = tree.rows;
        let drafted = !plain && age == 0;
        let places: f64 = tree.nodes[..rows]
            .iter()
            .enumerate()
            .skip(1)
            .map(|(row, node)| {
                if node.beside {
                    table.beside[row]
                } else {
                    table.alone[row]
                }
            })
            .sum();
        tally.beside += tree.nodes[..rows].iter().filter(|node| node.beside).count() as u64;
        let time = places
            + table.pass[if arm.whole { size } else { rows }]
            + table.rest
            + if drafted { table.draft } else { 0.0 };
        for (&row, &token) in kept.rows.iter().zip(&kept.tokens) {
            let node = &tree.nodes[row];
            tally.guesses.extend(
                node.children
                    .iter()
                    .enumerate()
                    .map(|(order, child)| Guess {
                        copied: child.copied.is_some(),
                        level: node.level,
                        order,
                        odds: child.odds,
                        cap: child.cap,
                        chance: child.chance,
                        taken: child.token == token,
                    }),
            );
        }
        chances[age].learn(&tree, &kept);
        copies.learn(&tree, &kept);
        pace.observe(&tree, size, kept.tokens.len(), time);
        recent = if plain {
            f64::INFINITY
        } else {
            recent + (kept.guesses as f64 - recent) / RECENT
        };
        if recent.is_infinite() {
            // A plain step is followed by a cycle with guesses, which judges the text again.
            recent = arm.saving.poor.unwrap_or(0.0);
        }
        tally.cycles += 1;
        tally.tokens += kept.tokens.len() as u64;
        tally.rows += rows as u64;
        tally.sizes[rows] += 1;
        tally.matches += u64::from(!copied.tokens.is_empty());
        tally.drafts += u64::from(drafted);
        tally.milliseconds += time;
        tally.trace.push((start, kept.tokens.len() as u32, time));
        start += kept.tokens.len();
        if let Some(floor) = arm.saving.leftover {
            old = run
                .rest(kept.tokens.len(), text.tokens[start - 1])
                .filter(|_| !plain)
                .filter(|rest| {
                    let scores = &rest.scores[..CANDIDATES];
                    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    1.0 / scores
                        .iter()
                        .map(|&score| f64::from(score - best).exp())
                        .sum::<f64>()
                        >= floor
                });
        }
    }
    tally.copied = tally
        .guesses
        .iter()
        .filter(|guess| guess.copied && guess.taken)
        .count() as u64;
    Ok(tally)
}
