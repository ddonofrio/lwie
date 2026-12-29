//! Which expert is in which slot.

use super::{Replacement, ReplyUses};
use crate::memory::EXPERT_BYTES;
use crate::qwen4::{EXPERTS, LAYERS};
use crate::routing::store::{Load, Use};
use crate::routing::KEYS;
use std::ops::Range;
use std::time::Duration;

/// The slot number of an expert that is not in the store.
pub const ABSENT: u32 = u32::MAX;

/// An expert and the slot that it has or gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placed {
    pub key: u32,
    pub slot: u32,
}

/// What a load changes. The evicted experts leave the table first. Then the
/// reads fill their slots, and [`Residency::publish`] ends each one.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Admission {
    pub evicted: Vec<u32>,
    pub reads: Vec<Placed>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Move {
    pub key: u32,
    pub from: u32,
    pub to: u32,
}

/// What giving slots back changes.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Release {
    pub evicted: Vec<u32>,
    pub moves: Vec<Move>,
}

/// Counts since the store was built, without the first fill.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counters {
    /// Different experts that the loads used, added over the loads.
    pub routed: u64,
    pub read: u64,
    /// Experts that left their slots for others.
    pub replaced: u64,
    /// Loads that read at least one expert. Each one makes a pass wait.
    pub waits: u64,
    /// Of the experts whose reads ended.
    pub bytes: u64,
    /// The time of each read, added. Experts that are read at once overlap.
    pub read_time: Duration,
}

/// The account of the store. It moves no bytes.
pub struct Residency {
    policy: Box<dyn Replacement>,
    slots: usize,
    /// The first slots, which something else has.
    lent: usize,
    /// For each key, the slot that the policy's expert has.
    slot_of: Vec<u32>,
    /// Whether the bytes are in that slot. They are not after a read that failed.
    ready: Vec<bool>,
    free: Vec<u32>,
    loads: usize,
    counters: Counters,
    uses: ReplyUses,
}

/// The experts of the first `slots` slots before any use: as many of each
/// block, or one more in the first blocks.
pub fn first_fill(slots: usize) -> Vec<Placed> {
    assert!(slots <= KEYS, "there are {KEYS} experts");
    (0..slots)
        .map(|slot| Placed {
            key: (slot % LAYERS * EXPERTS as usize + slot / LAYERS) as u32,
            slot: slot as u32,
        })
        .collect()
}

impl Residency {
    /// An empty store. `policy` holds nothing and has as many slots.
    pub fn new(slots: usize, policy: Box<dyn Replacement>) -> Self {
        Self {
            policy,
            slots,
            lent: 0,
            slot_of: vec![ABSENT; KEYS],
            ready: vec![false; KEYS],
            free: (0..slots as u32).rev().collect(),
            loads: 0,
            counters: Counters::default(),
            uses: ReplyUses::default(),
        }
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The first slots that something else has.
    pub fn lent(&self) -> usize {
        self.lent
    }

    pub fn counters(&self) -> Counters {
        self.counters
    }

    /// Where the bytes of an expert are, if they are in the store.
    pub fn slot(&self, key: u32) -> Option<u32> {
        self.ready[key as usize].then(|| self.slot_of[key as usize])
    }

    /// Gives every slot of an empty store an expert: the first ones of `best`,
    /// which names each expert once, and then those that come first in the
    /// [first fill](first_fill). The best ones leave last. The caller reads the
    /// experts and publishes them.
    pub fn fill(&mut self, best: &[u32]) -> Vec<Placed> {
        assert!(
            self.loads == 0 && self.free.len() == self.slots,
            "only an empty store is filled"
        );
        let best = &best[..best.len().min(self.slots)];
        let mut chosen = [false; KEYS];
        best.iter().for_each(|&key| chosen[key as usize] = true);
        let others = first_fill(KEYS)
            .into_iter()
            .map(|one| one.key)
            .filter(|&key| !chosen[key as usize]);
        let keys: Vec<_> = others
            .take(self.slots - best.len())
            .chain(best.iter().rev().copied())
            .collect();
        assert_eq!(keys.len(), self.slots, "the best experts differ");
        self.policy.fill(&keys);
        self.free.clear();
        keys.into_iter()
            .zip(0..)
            .map(|(key, slot)| {
                self.slot_of[key as usize] = slot;
                Placed { key, slot }
            })
            .collect()
    }

    /// What the counted loads used since the last call.
    pub fn take_uses(&mut self) -> ReplyUses {
        std::mem::take(&mut self.uses)
    }

    /// Gives a slot to every expert that a block uses. Loads come in the order
    /// of the pass, those that miss nothing too. Nothing changes for them but
    /// the order of replacement.
    pub fn admit(&mut self, load: &Load, uses: &[Use]) -> Admission {
        let slots = self.slots - self.lent;
        assert!(
            uses.len() <= slots,
            "{slots} slots cannot hold a load of {} experts",
            uses.len()
        );
        if load.counted {
            self.uses.add(load, uses);
        }
        let mut change = Admission::default();
        let mut missed = Vec::new();
        self.policy
            .load(self.loads, load, uses, &mut missed, &mut change.evicted);
        self.loads += 1;
        self.leave(&change.evicted);
        for key in missed {
            self.slot_of[key as usize] = self
                .free
                .pop()
                .expect("the policy holds no more experts than slots");
        }
        // This also takes the experts whose earlier read failed.
        change.reads = uses
            .iter()
            .filter(|one| !self.ready[one.key as usize])
            .map(|one| Placed {
                key: one.key,
                slot: self.slot_of[one.key as usize],
            })
            .collect();
        self.counters.routed += uses.len() as u64;
        self.counters.read += change.reads.len() as u64;
        self.counters.replaced += change.evicted.len() as u64;
        self.counters.waits += u64::from(!change.reads.is_empty());
        change
    }

    /// As `admit`, but only experts for which `may_leave` holds leave. If they are
    /// too few, some of `uses` get no slot and are not in the result.
    pub fn admit_among(
        &mut self,
        load: &Load,
        uses: &[Use],
        may_leave: &dyn Fn(u32) -> bool,
    ) -> Admission {
        let absent = uses
            .iter()
            .filter(|one| !self.policy.holds(one.key))
            .count();
        let mut evicted = Vec::new();
        let may_leave = |key| may_leave(key) && uses.iter().all(|one| one.key != key);
        self.policy.let_go(
            absent.saturating_sub(self.free.len()),
            &may_leave,
            &mut evicted,
        );
        self.leave(&evicted);
        self.counters.replaced += evicted.len() as u64;
        let mut free = self.free.len();
        let fits: Vec<_> = uses
            .iter()
            .filter(|one| {
                let fits = self.policy.holds(one.key) || free > 0;
                free -= usize::from(fits && !self.policy.holds(one.key));
                fits
            })
            .copied()
            .collect();
        let mut change = self.admit(load, &fits);
        debug_assert!(change.evicted.is_empty());
        change.evicted = evicted;
        change
    }

    /// Counts reads that ended, with the time of each.
    pub fn count_reads(&mut self, each: &[Duration]) {
        self.counters.bytes += each.len() as u64 * EXPERT_BYTES;
        self.counters.read_time += each.iter().sum::<Duration>();
    }

    /// The bytes of these experts are in their slots.
    pub fn publish(&mut self, placed: &[Placed]) {
        for one in placed {
            assert_eq!(
                self.slot_of[one.key as usize], one.slot,
                "expert {} has another slot",
                one.key
            );
            self.ready[one.key as usize] = true;
        }
    }

    /// Gives the last `count` slots back. The experts that replacement would
    /// take first leave, and the others that are there move to their slots.
    pub fn release(&mut self, count: usize) -> Release {
        self.slots = self
            .slots
            .checked_sub(count)
            .expect("a store gives back slots that it has");
        self.keep_only(self.lent as u32..self.slots as u32)
    }

    /// Gives the first `count` slots away until `take_back`, as `release` does with
    /// the last ones. The others keep their numbers.
    pub fn lend(&mut self, count: usize) -> Release {
        assert!(
            self.lent == 0 && count <= self.slots,
            "a store lends slots that it has, once"
        );
        self.lent = count;
        self.keep_only(count as u32..self.slots as u32)
    }

    /// The slots after the first `kept` of those that `lend` gave away are back, all free.
    pub fn take_back(&mut self, kept: usize) {
        let lent = std::mem::replace(&mut self.lent, kept);
        assert!(kept <= lent, "only lent slots come back");
        let mut evicted = Vec::new();
        self.policy.resize(self.slots - kept, &mut evicted);
        assert!(evicted.is_empty(), "no expert leaves a store that grows");
        self.free.extend((kept as u32..lent as u32).rev());
    }

    /// Leaves the experts that replacement would take last, all of them in these slots.
    fn keep_only(&mut self, slots: Range<u32>) -> Release {
        let mut change = Release::default();
        self.policy.resize(slots.len(), &mut change.evicted);
        self.leave(&change.evicted);
        self.free.retain(|slot| slots.contains(slot));
        for key in 0..KEYS {
            let from = self.slot_of[key];
            if from == ABSENT || slots.contains(&from) {
                continue;
            }
            let to = self
                .free
                .pop()
                .expect("the policy holds no more experts than slots");
            self.slot_of[key] = to;
            if self.ready[key] {
                change.moves.push(Move {
                    key: key as u32,
                    from,
                    to,
                });
            }
        }
        change
    }

    /// Has `count` more slots from now on, all of them free. The experts that
    /// miss next take them, and nothing leaves while one is free.
    pub fn grow(&mut self, count: usize) {
        let first = self.slots as u32;
        self.slots += count;
        assert!(self.slots <= KEYS, "there are {KEYS} experts");
        let mut evicted = Vec::new();
        self.policy.resize(self.slots - self.lent, &mut evicted);
        assert!(evicted.is_empty(), "no expert leaves a store that grows");
        self.free.extend((first..self.slots as u32).rev());
    }

    fn leave(&mut self, keys: &[u32]) {
        for &key in keys {
            self.free
                .push(std::mem::replace(&mut self.slot_of[key as usize], ABSENT));
            self.ready[key as usize] = false;
        }
    }
}
