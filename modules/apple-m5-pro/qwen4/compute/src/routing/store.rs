//! Replays recorded routes against a store with fewer slots than experts.
//!
//! A pass loads the 40 blocks in order. One load is the set of different
//! experts that the rows of the pass use in one block, and all of them must be
//! in slots at once. A prompt is read in chunks, and the replies in passes of
//! `rows` tokens, as if every proposed token had been accepted. The store keeps
//! its content from one session to the next.

use super::{Session, BLOCKS, EXPERTS, KEYS, USED};
use crate::expert_store::Replacement;
use std::collections::BTreeSet;

/// Read-ahead depths reported: how many absent experts a block reads for the next one.
pub const DEPTHS: [usize; 4] = [1, 2, 4, 8];
/// Score leads that a guess may need before it is read ahead.
pub const LEADS: [f32; 5] = [0.0, 0.25, 0.5, 1.0, 1.5];
/// Parts of each session that are counted apart, to show how much the result varies.
pub const PARTS: usize = 4;

/// One expert of a load, and how many rows of the load use it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Use {
    pub key: u32,
    pub rows: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Load {
    /// Its uses in [`Replay::uses`], in key order.
    pub uses: std::ops::Range<usize>,
    pub session: usize,
    /// The first token of the pass.
    pub token: usize,
    pub rows: usize,
    pub block: usize,
    /// Whether it belongs to a reply that is measured.
    pub counted: bool,
    /// Tokens replayed before this pass, over all sessions.
    pub clock: usize,
}

impl Load {
    /// Whether the rows route nearly every expert of the block, by the rule of
    /// Splash (`ExpertStore.cpp`, `longChunk`).
    pub fn scan(&self) -> bool {
        self.rows * USED >= 3 * EXPERTS
    }
}

pub struct Replay {
    pub uses: Vec<Use>,
    pub loads: Vec<Load>,
}

impl Replay {
    /// The first `earlier` sessions fill the store and are not counted.
    pub fn new(sessions: &[Session], earlier: usize, rows: usize, chunk: usize) -> Self {
        assert!(rows > 0 && chunk > 0, "a pass needs rows");
        let mut replay = Self {
            uses: Vec::new(),
            loads: Vec::new(),
        };
        let mut clock = 0;
        for (index, session) in sessions.iter().enumerate() {
            let mut token = 0;
            while token < session.tokens.len() {
                let reply = token >= session.prompt;
                let (end, most) = if reply {
                    (session.tokens.len(), rows)
                } else {
                    (session.prompt, chunk)
                };
                let rows = most.min(end - token);
                for block in 0..BLOCKS {
                    let mut counts = [0; EXPERTS];
                    for row in token..token + rows {
                        for &expert in session.chosen(row, block) {
                            counts[usize::from(expert)] += 1;
                        }
                    }
                    let start = replay.uses.len();
                    replay.uses.extend(
                        counts
                            .iter()
                            .enumerate()
                            .filter(|(_, rows)| **rows > 0)
                            .map(|(expert, &rows)| Use {
                                key: (block * EXPERTS + expert) as u32,
                                rows,
                            }),
                    );
                    replay.loads.push(Load {
                        uses: start..replay.uses.len(),
                        session: index,
                        token,
                        rows,
                        block,
                        counted: reply && index >= earlier,
                        clock,
                    });
                }
                token += rows;
                clock += rows;
            }
        }
        replay
    }

    /// The most experts that one load needs at once.
    pub fn widest(&self) -> usize {
        self.loads
            .iter()
            .map(|load| load.uses.len())
            .max()
            .unwrap_or(0)
    }

    /// For each use, the next load of the same expert, or `NEVER` when missing
    /// it costs nothing: there is none, or it is not counted.
    fn next(&self) -> Vec<u64> {
        let mut coming = vec![NEVER; KEYS];
        let mut next = vec![NEVER; self.uses.len()];
        for (index, load) in self.loads.iter().enumerate().rev() {
            for at in load.uses.clone() {
                let coming = &mut coming[self.uses[at].key as usize];
                next[at] =
                    std::mem::replace(coming, if load.counted { index as u64 } else { NEVER });
            }
        }
        next
    }
}

const NEVER: u64 = u64::MAX;

/// Tokens in which a miss loses half its weight when a policy chooses between two.
pub const WINDOW: f64 = 32.0;

/// Which experts stay in the slots.
#[derive(Clone, Debug, PartialEq)]
pub enum Policy {
    /// Adaptive replacement as Splash's `SlotRecycler` does it.
    Adaptive,
    /// The expert used longest ago leaves.
    Recent,
    /// The expert with the fewest uses leaves. A use loses half its value every
    /// so many tokens. The counts include experts that are not in a slot.
    Frequent(f64),
    /// Follows `Recent` or `Frequent`, whichever would have missed less in the
    /// last [`WINDOW`] tokens. Both run beside the store on expert numbers only.
    Switching(f64),
    /// These experts stay for good, and any other is read at every load.
    Fixed(Vec<usize>),
    /// The expert whose next use is furthest away leaves, and one whose next
    /// use is not counted or never comes leaves first. It knows the future, and
    /// no policy has fewer counted misses.
    Optimum,
}

/// What a policy did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    /// Per part of each session, in order: tokens generated and experts missed.
    pub parts: Vec<(usize, u64)>,
    pub tokens: usize,
    pub uses: u64,
    pub misses: u64,
    /// Blocks with at least one miss. Each one makes the pass wait once.
    pub waits: u64,
    /// Experts read by prompts and by the sessions that are not counted.
    pub other_reads: u64,
    /// For each of [`DEPTHS`], when the sessions hold predictions.
    pub ahead: Option<[Ahead; DEPTHS.len()]>,
    /// The same for the likeliest absent expert alone, read only when its score
    /// leads the ninth of its row by each of [`LEADS`].
    pub sure: Option<[Ahead; LEADS.len()]>,
}

/// What reading some absent experts of the next block ahead gives, if every
/// read ends in time.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ahead {
    pub reads: u64,
    /// Reads of an expert that the next block uses.
    pub right: u64,
    /// Blocks that still miss an expert.
    pub waits: u64,
}

impl Outcome {
    pub fn per_token(&self, count: u64) -> f64 {
        count as f64 / self.tokens as f64
    }
}

/// The rule of a policy for an empty store. `Fixed` reads an absent expert at
/// every load and never gives it a slot, so it runs in a replay only. `Optimum`
/// reads the future from `replay`, which the others do not use.
pub fn replacement(policy: &Policy, slots: usize, replay: &Replay) -> Box<dyn Replacement> {
    let frequent = |half_life: f64| {
        assert!(
            half_life > 0.0,
            "a half-life is a positive number of tokens"
        );
        Ordered::new(
            slots,
            Rank::Frequent {
                half_life,
                scores: vec![None; KEYS],
            },
        )
    };
    match policy {
        Policy::Adaptive => Box::new(Adaptive::new(slots)),
        Policy::Recent => Box::new(Ordered::new(slots, Rank::Recent)),
        Policy::Frequent(half_life) => Box::new(frequent(*half_life)),
        Policy::Switching(half_life) => Box::new(Switching {
            sides: [Ordered::new(slots, Rank::Recent), frequent(*half_life)],
            misses: [0.0; 2],
            store: Ordered::new(slots, Rank::Recent),
            outside: Default::default(),
        }),
        Policy::Fixed(set) => {
            let mut held = vec![false; KEYS];
            set.iter().take(slots).for_each(|&key| held[key] = true);
            Box::new(Fixed { held })
        }
        Policy::Optimum => Box::new(Ordered::new(slots, Rank::Future(replay.next()))),
    }
}

/// Runs a policy over a replay. A load may need no more experts than `slots`.
pub fn run(replay: &Replay, sessions: &[Session], policy: &Policy, slots: usize) -> Outcome {
    assert!(
        slots >= replay.widest(),
        "{slots} slots cannot hold a load of {} experts",
        replay.widest()
    );
    let mut store = replacement(policy, slots, replay);
    let predicted = sessions.iter().all(|session| session.predictions.is_some());
    let mut outcome = Outcome {
        parts: vec![(0, 0); sessions.len() * PARTS],
        ahead: predicted.then(Default::default),
        sure: predicted.then(Default::default),
        ..Outcome::default()
    };
    let (mut missed, mut evicted) = (Vec::new(), Vec::new());
    for (index, load) in replay.loads.iter().enumerate() {
        let session = &sessions[load.session];
        let mut candidates = Vec::new();
        if load.counted && load.block > 0 && predicted {
            // The block before filled its slots, and this load has not begun.
            candidates = ranking(session, load);
            candidates.retain(|&(key, _)| !store.holds(key));
        }
        missed.clear();
        evicted.clear();
        store.load(
            index,
            load,
            &replay.uses[load.uses.clone()],
            &mut missed,
            &mut evicted,
        );
        if !load.counted {
            outcome.other_reads += missed.len() as u64;
            continue;
        }
        let reply = session.generated();
        let part = load.session * PARTS + (load.token - reply.start) * PARTS / reply.len();
        if load.block == 0 {
            outcome.tokens += load.rows;
            outcome.parts[part].0 += load.rows;
        }
        outcome.parts[part].1 += missed.len() as u64;
        outcome.uses += load.uses.len() as u64;
        outcome.misses += missed.len() as u64;
        outcome.waits += u64::from(!missed.is_empty());
        let read = |ahead: &mut Ahead, guesses: &[(u32, f32)]| {
            let right = guesses
                .iter()
                .filter(|(key, _)| missed.contains(key))
                .count();
            ahead.reads += guesses.len() as u64;
            ahead.right += right as u64;
            ahead.waits += u64::from(right < missed.len());
        };
        for (ahead, depth) in outcome.ahead.iter_mut().flatten().zip(DEPTHS) {
            read(ahead, &candidates[..depth.min(candidates.len())]);
        }
        for (ahead, least) in outcome.sure.iter_mut().flatten().zip(LEADS) {
            let sure = candidates.first().is_some_and(|(_, lead)| *lead >= least);
            read(ahead, &candidates[..usize::from(sure)]);
        }
    }
    outcome
}

/// The experts that the block before predicts for this load, the likeliest
/// first: the routing weights of each row's best 8, added over the rows, as
/// Splash ranks them (`ExpertStore.cpp`, `predictedExperts`). Each comes with
/// the most that its score leads the ninth of a row.
fn ranking(session: &Session, load: &Load) -> Vec<(u32, f32)> {
    let mut sums = Vec::<(u32, f32, f32)>::new();
    for token in load.token..load.token + load.rows {
        let Some((experts, scores)) = session.predicted(token, load.block - 1) else {
            continue;
        };
        let weights: Vec<_> = scores[..USED]
            .iter()
            .map(|score| (score - scores[0]).exp())
            .collect();
        let total: f32 = weights.iter().sum();
        for ((&expert, weight), score) in experts.iter().zip(&weights).zip(scores) {
            let lead = score - scores[USED];
            let key = (load.block * EXPERTS + usize::from(expert)) as u32;
            match sums.iter_mut().find(|(other, ..)| *other == key) {
                Some((_, sum, most)) => (*sum, *most) = (*sum + weight / total, most.max(lead)),
                None => sums.push((key, weight / total, lead)),
            }
        }
    }
    sums.sort_by(|a, b| b.1.total_cmp(&a.1));
    sums.into_iter().map(|(key, _, lead)| (key, lead)).collect()
}

struct Fixed {
    held: Vec<bool>,
}

impl Replacement for Fixed {
    fn holds(&self, key: u32) -> bool {
        self.held[key as usize]
    }

    fn load(&mut self, _: usize, _: &Load, uses: &[Use], missed: &mut Vec<u32>, _: &mut Vec<u32>) {
        missed.extend(
            uses.iter()
                .map(|one| one.key)
                .filter(|&key| !self.holds(key)),
        );
    }

    fn fill(&mut self, _: &[u32]) {}

    fn resize(&mut self, _: usize, _: &mut Vec<u32>) {
        unreachable!("a fixed set runs in a replay only");
    }
}

/// What a use is worth. The expert with the lowest rank leaves first.
enum Rank {
    Recent,
    /// Scores are logarithms, so that old uses fade without touching them.
    Frequent {
        half_life: f64,
        scores: Vec<Option<f64>>,
    },
    /// The next load of each use of the replay.
    Future(Vec<u64>),
}

struct Ordered {
    slots: usize,
    rank: Rank,
    held: Vec<Option<u64>>,
    order: BTreeSet<(u64, u32)>,
}

impl Ordered {
    fn new(slots: usize, rank: Rank) -> Self {
        Self {
            slots,
            rank,
            held: vec![None; KEYS],
            order: BTreeSet::new(),
        }
    }
}

impl Ordered {
    /// Takes the experts of a load out of the order, so none of them can be evicted.
    fn detach(&mut self, uses: &[Use], missed: &mut Vec<u32>) {
        for one in uses {
            match self.held[one.key as usize] {
                Some(rank) => assert!(self.order.remove(&(rank, one.key))),
                None => missed.push(one.key),
            }
        }
    }

    /// Puts them back with their new ranks.
    fn attach(&mut self, index: usize, load: &Load, uses: &[Use]) {
        for (at, one) in uses.iter().enumerate() {
            let rank = match &mut self.rank {
                Rank::Recent => index as u64 + 1,
                Rank::Future(next) => NEVER - next[load.uses.start + at],
                Rank::Frequent { half_life, scores } => {
                    let new = load.clock as f64 / *half_life + f64::from(one.rows).log2();
                    let score = &mut scores[one.key as usize];
                    let sum = score.map_or(new, |old| {
                        old.max(new) + (-(old - new).abs()).exp2().ln_1p() / std::f64::consts::LN_2
                    });
                    *score = Some(sum);
                    // Scores are never negative, so their bits sort as they do.
                    // Zero is for the experts that nothing has used.
                    sum.to_bits() + 1
                }
            };
            self.held[one.key as usize] = Some(rank);
            self.order.insert((rank, one.key));
        }
    }

    /// Evicts the first of the order until at most `count` are left in it.
    fn shorten(&mut self, count: usize, evicted: &mut Vec<u32>) {
        while self.order.len() > count {
            let (_, key) = self.order.pop_first().expect("the order is not empty");
            self.held[key as usize] = None;
            evicted.push(key);
        }
    }
}

impl Replacement for Ordered {
    fn holds(&self, key: u32) -> bool {
        self.held[key as usize].is_some()
    }

    fn load(
        &mut self,
        index: usize,
        load: &Load,
        uses: &[Use],
        missed: &mut Vec<u32>,
        evicted: &mut Vec<u32>,
    ) {
        self.detach(uses, missed);
        self.shorten(
            self.slots
                .checked_sub(uses.len())
                .expect("the load fits in the slots"),
            evicted,
        );
        self.attach(index, load, uses);
    }

    /// With the lowest rank, so any used expert outranks them.
    fn fill(&mut self, keys: &[u32]) {
        for &key in keys {
            self.held[key as usize] = Some(0);
            self.order.insert((0, key));
        }
    }

    fn resize(&mut self, slots: usize, evicted: &mut Vec<u32>) {
        self.slots = slots;
        self.shorten(slots, evicted);
    }
}

/// Two policies that hold no experts, and the store that follows the better
/// one: it evicts, in its own order, what that one does not hold.
struct Switching {
    sides: [Ordered; 2],
    /// Misses of each side, the old ones faded.
    misses: [f64; 2],
    store: Ordered,
    /// For each side, the part of the store's order that the side does not hold.
    outside: [BTreeSet<(u64, u32)>; 2],
}

impl Switching {
    /// A side has begun to hold some experts and given up others.
    fn follow(&mut self, side: usize, taken: &[u32], left: &[u32]) {
        for &key in taken {
            if let Some(rank) = self.store.held[key as usize] {
                self.outside[side].remove(&(rank, key));
            }
        }
        for &key in left {
            if let Some(rank) = self.store.held[key as usize] {
                self.outside[side].insert((rank, key));
            }
        }
    }

    fn evict(&mut self, entry: (u64, u32), evicted: &mut Vec<u32>) {
        self.store.order.remove(&entry);
        self.outside.iter_mut().for_each(|outside| {
            outside.remove(&entry);
        });
        self.store.held[entry.1 as usize] = None;
        evicted.push(entry.1);
    }
}

impl Replacement for Switching {
    fn holds(&self, key: u32) -> bool {
        self.store.holds(key)
    }

    fn load(
        &mut self,
        index: usize,
        load: &Load,
        uses: &[Use],
        missed: &mut Vec<u32>,
        evicted: &mut Vec<u32>,
    ) {
        let fade = (-(load.rows as f64) / BLOCKS as f64 / WINDOW).exp2();
        for side in 0..self.sides.len() {
            let (mut taken, mut left) = (Vec::new(), Vec::new());
            self.sides[side].load(index, load, uses, &mut taken, &mut left);
            self.misses[side] = self.misses[side] * fade + taken.len() as f64;
            self.follow(side, &taken, &left);
        }
        // Both sides hold the experts of the load, so none of them is outside.
        self.store.detach(uses, missed);
        let better = usize::from(self.misses[1] < self.misses[0]);
        while self.store.order.len() + uses.len() > self.store.slots {
            let entry = *self.outside[better]
                .first()
                .expect("the load fits in the slots");
            self.evict(entry, evicted);
        }
        self.store.attach(index, load, uses);
    }

    fn fill(&mut self, keys: &[u32]) {
        self.sides.iter_mut().for_each(|side| side.fill(keys));
        self.store.fill(keys);
    }

    fn resize(&mut self, slots: usize, evicted: &mut Vec<u32>) {
        for side in 0..self.sides.len() {
            let mut left = Vec::new();
            self.sides[side].resize(slots, &mut left);
            self.follow(side, &[], &left);
        }
        self.store.slots = slots;
        while self.store.order.len() > slots {
            let entry = *self.store.order.first().expect("the order is not empty");
            self.evict(entry, evicted);
        }
    }
}

/// The lists of adaptive replacement. The first two hold slots, and the
/// others the experts that those two gave up lately.
const ONCE: usize = 0;
const AGAIN: usize = 1;
const ONCE_GONE: usize = 2;
const AGAIN_GONE: usize = 3;
const NOWHERE: usize = 4;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Entry {
    list: usize,
    before: u32,
    after: u32,
    load: usize,
    /// A scan brought it and nothing else has used it.
    scan: bool,
}

#[derive(Clone, Copy)]
struct List {
    oldest: u32,
    newest: u32,
    count: usize,
}

/// Adaptive replacement (ARC, Megiddo and Modha, 2003) with the two changes of
/// Splash: a load never evicts its own experts, and a scan moves nothing,
/// enters at the oldest end and leaves no trace. It follows the rules of
/// `runtime/model/SlotRecycler.cpp` at 4250b8664936b2cfb21d556bea517c9dfe1961a8,
/// rewritten in Rust over lists of experts.
struct Adaptive {
    slots: usize,
    /// The share of the slots that `ONCE` aims for.
    target: usize,
    entries: Vec<Entry>,
    lists: [List; 4],
    /// The experts that gave up their slots in the current call.
    evicted: Vec<u32>,
}

impl Adaptive {
    fn new(slots: usize) -> Self {
        let entry = Entry {
            list: NOWHERE,
            before: NONE,
            after: NONE,
            load: usize::MAX,
            scan: false,
        };
        let list = List {
            oldest: NONE,
            newest: NONE,
            count: 0,
        };
        Self {
            slots,
            target: 0,
            entries: vec![entry; KEYS],
            lists: [list; 4],
            evicted: Vec::new(),
        }
    }

    fn count(&self, list: usize) -> usize {
        self.lists[list].count
    }

    fn remove(&mut self, key: u32) {
        let Entry {
            list,
            before,
            after,
            ..
        } = self.entries[key as usize];
        match before {
            NONE => self.lists[list].oldest = after,
            before => self.entries[before as usize].after = after,
        }
        match after {
            NONE => self.lists[list].newest = before,
            after => self.entries[after as usize].before = before,
        }
        self.lists[list].count -= 1;
        self.entries[key as usize].list = NOWHERE;
    }

    fn insert(&mut self, key: u32, list: usize, oldest: bool) {
        let ends = self.lists[list];
        let (before, after) = if oldest {
            (NONE, ends.oldest)
        } else {
            (ends.newest, NONE)
        };
        match before {
            NONE => self.lists[list].oldest = key,
            before => self.entries[before as usize].after = key,
        }
        match after {
            NONE => self.lists[list].newest = key,
            after => self.entries[after as usize].before = key,
        }
        self.lists[list].count += 1;
        let entry = &mut self.entries[key as usize];
        (entry.list, entry.before, entry.after) = (list, before, after);
    }

    /// The oldest expert of a list that this load does not use.
    fn oldest(&self, list: usize, load: usize) -> Option<u32> {
        let mut key = self.lists[list].oldest;
        while key != NONE && self.entries[key as usize].load == load {
            key = self.entries[key as usize].after;
        }
        (key != NONE).then_some(key)
    }

    fn evict(&mut self, key: u32, trace: bool) {
        let Entry { list, scan, .. } = self.entries[key as usize];
        self.remove(key);
        self.evicted.push(key);
        if trace && !scan {
            self.insert(
                key,
                if list == ONCE { ONCE_GONE } else { AGAIN_GONE },
                false,
            );
        }
    }

    /// Frees a slot of the list that holds more than its share.
    fn replace(&mut self, load: usize, for_again: bool) {
        let once = self.count(ONCE);
        let from_once = once > 0 && (once > self.target || (for_again && once == self.target));
        let (first, second) = if from_once {
            (ONCE, AGAIN)
        } else {
            (AGAIN, ONCE)
        };
        let key = self
            .oldest(first, load)
            .or_else(|| self.oldest(second, load))
            .expect("the load fits in the slots");
        self.evict(key, true);
    }

    fn drop_oldest(&mut self, list: usize) {
        self.remove(self.lists[list].oldest);
    }

    fn claim(&mut self, key: u32, load: usize, scan: bool) {
        let gone = self.entries[key as usize].list;
        let full = self.count(ONCE) + self.count(AGAIN) == self.slots;
        let known = gone != NOWHERE;
        if known && !scan {
            let other = if gone == ONCE_GONE {
                AGAIN_GONE
            } else {
                ONCE_GONE
            };
            let step = (self.count(other) / self.count(gone)).max(1);
            self.target = if gone == ONCE_GONE {
                (self.target + step).min(self.slots)
            } else {
                self.target.saturating_sub(step)
            };
            self.remove(key);
            if full {
                self.replace(load, gone == AGAIN_GONE);
            }
        } else {
            if known {
                self.remove(key);
            }
            if full {
                let once = self.count(ONCE) + self.count(ONCE_GONE);
                if once >= self.slots {
                    if self.count(ONCE) < self.slots {
                        self.drop_oldest(ONCE_GONE);
                        self.replace(load, false);
                    } else {
                        let key = self.oldest(ONCE, load).expect("the load fits in the slots");
                        self.evict(key, false);
                    }
                } else {
                    let all = once + self.count(AGAIN) + self.count(AGAIN_GONE);
                    if all >= 2 * self.slots && self.count(AGAIN_GONE) > 0 {
                        self.drop_oldest(AGAIN_GONE);
                    }
                    self.replace(load, false);
                }
            }
        }
        self.entries[key as usize].load = load;
        self.entries[key as usize].scan = scan;
        self.insert(key, if known && !scan { AGAIN } else { ONCE }, scan);
    }
}

impl Replacement for Adaptive {
    fn holds(&self, key: u32) -> bool {
        self.entries[key as usize].list <= AGAIN
    }

    fn load(
        &mut self,
        index: usize,
        load: &Load,
        uses: &[Use],
        missed: &mut Vec<u32>,
        evicted: &mut Vec<u32>,
    ) {
        let scan = load.scan();
        for one in uses {
            if !self.holds(one.key) {
                missed.push(one.key);
                continue;
            }
            self.entries[one.key as usize].load = index;
            if !scan {
                self.remove(one.key);
                self.entries[one.key as usize].scan = false;
                self.insert(one.key, AGAIN, false);
            }
        }
        for &key in missed.iter() {
            self.claim(key, index, scan);
        }
        evicted.append(&mut self.evicted);
    }

    /// As a scan brings them: another load takes their slots first.
    fn fill(&mut self, keys: &[u32]) {
        for &key in keys.iter().rev() {
            self.entries[key as usize].scan = true;
            self.insert(key, ONCE, true);
        }
    }

    fn resize(&mut self, slots: usize, evicted: &mut Vec<u32>) {
        const NO_LOAD: usize = usize::MAX - 1;
        self.slots = slots;
        self.target = self.target.min(slots);
        while self.count(ONCE) + self.count(AGAIN) > slots {
            self.replace(NO_LOAD, false);
        }
        // The lists keep the limits that a claim relies on.
        while self.count(ONCE) + self.count(ONCE_GONE) > slots && self.count(ONCE_GONE) > 0 {
            self.drop_oldest(ONCE_GONE);
        }
        while self.lists.iter().map(|list| list.count).sum::<usize>() > 2 * slots
            && self.count(AGAIN_GONE) > 0
        {
            self.drop_oldest(AGAIN_GONE);
        }
        evicted.append(&mut self.evicted);
    }
}
