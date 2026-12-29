//! Which experts leave when others need their slots.

use crate::routing::store::{Load, Use};
use crate::routing::KEYS;

/// The rule that chooses which experts hold the slots of a store. It works on
/// keys only, and the store gives the slots.
///
/// The same trait drives the [offline replay](crate::routing::store), so every
/// policy studied there runs in the engine as it is.
pub trait Replacement: Send {
    fn holds(&self, key: u32) -> bool;

    /// Holds every expert of a load, `uses`, which are in key order and no more
    /// than the slots. Adds to `missed` those it did not hold, and to `evicted`
    /// those that left for them. A load that misses nothing evicts nothing.
    /// `index` counts the loads.
    fn load(
        &mut self,
        index: usize,
        load: &Load,
        uses: &[Use],
        missed: &mut Vec<u32>,
        evicted: &mut Vec<u32>,
    );

    /// Holds experts that nothing has used, in an empty store with room for
    /// them. They leave before any used one, the first of `keys` first if the
    /// rule has no other order.
    fn fill(&mut self, keys: &[u32]);

    /// Holds at most `slots` experts from now on, and adds to `evicted` those
    /// that leave, which are the ones that the next loads would have evicted.
    fn resize(&mut self, slots: usize, evicted: &mut Vec<u32>);

    /// Lets go of up to `count` experts before a load needs their slots, but only of
    /// those for which `may_leave` holds. Adds them to `evicted`. A rule that cannot
    /// choose among some experts lets go of none.
    fn let_go(&mut self, count: usize, may_leave: &dyn Fn(u32) -> bool, evicted: &mut Vec<u32>) {
        let _ = (count, may_leave, evicted);
    }
}

/// The expert used longest ago leaves first, and of one load the lowest key.
#[derive(Debug)]
pub struct Recent {
    slots: usize,
    count: usize,
    held: Vec<bool>,
    /// A ring of the held experts, oldest first. The entry past the last key
    /// closes it: its neighbors are the newest and the oldest.
    ring: Vec<Neighbors>,
}

#[derive(Debug, Clone, Copy)]
struct Neighbors {
    older: u32,
    newer: u32,
}

const END: u32 = KEYS as u32;

impl Recent {
    pub fn new(slots: usize) -> Self {
        Self {
            slots,
            count: 0,
            held: vec![false; KEYS],
            ring: vec![
                Neighbors {
                    older: END,
                    newer: END
                };
                KEYS + 1
            ],
        }
    }

    fn unlink(&mut self, key: u32) {
        let Neighbors { older, newer } = self.ring[key as usize];
        self.ring[older as usize].newer = newer;
        self.ring[newer as usize].older = older;
        self.count -= 1;
    }

    fn add_newest(&mut self, key: u32) {
        let newest = std::mem::replace(&mut self.ring[END as usize].older, key);
        self.ring[newest as usize].newer = key;
        self.ring[key as usize] = Neighbors {
            older: newest,
            newer: END,
        };
        self.held[key as usize] = true;
        self.count += 1;
    }

    /// Evicts until at most `count` experts are in the ring.
    fn shorten(&mut self, count: usize, evicted: &mut Vec<u32>) {
        while self.count > count {
            let oldest = self.ring[END as usize].newer;
            self.unlink(oldest);
            self.held[oldest as usize] = false;
            evicted.push(oldest);
        }
    }
}

impl Replacement for Recent {
    fn holds(&self, key: u32) -> bool {
        self.held[key as usize]
    }

    fn load(
        &mut self,
        _: usize,
        _: &Load,
        uses: &[Use],
        missed: &mut Vec<u32>,
        evicted: &mut Vec<u32>,
    ) {
        // The experts of the load are out of the ring while others leave.
        for one in uses {
            if self.holds(one.key) {
                self.unlink(one.key)
            } else {
                missed.push(one.key)
            }
        }
        self.shorten(
            self.slots
                .checked_sub(uses.len())
                .expect("a load fits in the slots"),
            evicted,
        );
        for one in uses {
            self.add_newest(one.key);
        }
    }

    fn fill(&mut self, keys: &[u32]) {
        keys.iter().for_each(|&key| self.add_newest(key));
    }

    fn resize(&mut self, slots: usize, evicted: &mut Vec<u32>) {
        self.slots = slots;
        self.shorten(slots, evicted);
    }

    fn let_go(&mut self, count: usize, may_leave: &dyn Fn(u32) -> bool, evicted: &mut Vec<u32>) {
        let mut key = self.ring[END as usize].newer;
        let most = evicted.len() + count;
        while key != END && evicted.len() < most {
            let newer = self.ring[key as usize].newer;
            if may_leave(key) {
                self.unlink(key);
                self.held[key as usize] = false;
                evicted.push(key);
            }
            key = newer;
        }
    }
}
