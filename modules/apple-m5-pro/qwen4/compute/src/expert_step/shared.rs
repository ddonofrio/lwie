//! What the host and the kernels of `expert_step.metal` share.

use crate::dense_product::MOST_ROWS;
use crate::expert_store::{Place, ABSENT};
use crate::routing::store::Use;
use crate::routing::USED;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, Ordering};

/// The routed experts of a row, and the shared one.
pub const PLACES: usize = USED + 1;
/// The most different experts that a pass uses in a block.
pub const MOST_USED: usize = MOST_ROWS * USED;

/// Which experts a dispatch computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tiles {
    All,
    Resident,
    Missing,
}

/// The two products of an expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Product {
    GateUp,
    Down,
    /// Both in one dispatch.
    Chained,
}

/// What the route of a block leaves for its passes.
#[repr(C)]
pub struct Step {
    groups: [[[u32; 3]; 3]; 3],
    tiles: u32,
    resident: u32,
    missing: u32,
    later: u32,
    stalled: u32,
    routed: u32,
    summed: [[u32; MOST_ROWS]; 32],
    converting: [u32; MOST_USED],
    slot: [u32; MOST_USED],
    tile: [[u32; 4]; MOST_USED + 2],
    routes: [u32; MOST_ROWS * PLACES],
    place: [u32; MOST_ROWS * PLACES],
    weights: [f32; MOST_ROWS * PLACES],
    chosen: [u32; MOST_USED],
    states: [u32; (MOST_USED + 2) * 33],
}

impl Step {
    /// Where a dispatch finds its number of threadgroups.
    pub const fn groups(tiles: Tiles, product: Product) -> usize {
        offset_of!(Self, groups) + (tiles as usize * 3 + product as usize) * 12
    }

    /// Where the experts of the rows are, best first, eight u32 for each.
    pub const CHOSEN: usize = offset_of!(Self, chosen);
    /// Where the weights are: for each row those of its eight experts, and then
    /// the one of the shared expert.
    pub const WEIGHTS: usize = offset_of!(Self, weights);
    pub const STALLED: usize = offset_of!(Self, stalled);
    /// The counts of the ended work, one after another, which a pass leaves at zero.
    pub const COUNTS: std::ops::Range<usize> =
        offset_of!(Self, routed)..offset_of!(Self, converting);
}

/// The record of a block, which the host reads while the pass runs.
#[derive(Debug, Clone, PartialEq)]
pub struct Record {
    /// In key order.
    pub uses: Vec<Use>,
    pub missing: usize,
    /// An expert of an earlier block did not come, and the pass is lost.
    pub stalled: bool,
}

impl Record {
    pub const WORDS: usize = MOST_USED + 4;

    /// The record, once the block has the ticket.
    pub fn read(words: &[AtomicU32], ticket: u32) -> Option<Self> {
        if words[MOST_USED + 3].load(Ordering::Acquire) != ticket {
            return None;
        }
        let word = |index: usize| words[index].load(Ordering::Relaxed);
        let uses = (0..(word(MOST_USED) as usize).min(MOST_USED))
            .map(|index| {
                let packed = word(index);
                Use {
                    key: packed & 0xFFFF,
                    rows: packed >> 16,
                }
            })
            .collect();
        Some(Self {
            uses,
            missing: word(MOST_USED + 1) as usize,
            stalled: word(MOST_USED + 2) != 0,
        })
    }
}

/// What the host tells about a missing expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arrival {
    pub key: u32,
    pub slot: u32,
    /// An expert that left the store for it.
    pub evicted: Option<u32>,
    /// The room of the staging memory, in bytes, and the matrices in it. `None`
    /// when the slot already has the converted expert.
    pub staged: Option<(usize, Place)>,
}

impl Arrival {
    pub const WORDS: usize = 8;

    /// The ticket comes last, after which a waiting kernel goes on.
    pub fn write(&self, words: &[AtomicU32], ticket: u32) {
        let (room, place) = self.staged.unwrap_or_default();
        let [gate, up, down] = place.map(|start| (room + start) as u32);
        let values = [
            self.slot,
            self.key,
            self.evicted.unwrap_or(ABSENT),
            gate,
            up,
            down,
            u32::from(self.staged.is_none()),
        ];
        for (word, value) in words[1..Self::WORDS].iter().zip(values) {
            word.store(value, Ordering::Relaxed);
        }
        words[0].store(ticket, Ordering::Release);
    }

    /// Tells that the expert will not come.
    pub fn refuse(words: &[AtomicU32], ticket: u32) {
        Self {
            key: 0,
            slot: ABSENT,
            evicted: None,
            staged: None,
        }
        .write(words, ticket);
    }
}

/// What the route of a block guesses for reading ahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guesses {
    Off,
    /// From the scores that the route has anyway.
    SameBlock,
    /// Also from the router of the next block, which the route then reads.
    Both,
}

/// The guesses of one row.
#[derive(Debug, Clone, PartialEq)]
pub struct Guess {
    /// The best expert of this block that is neither in the store nor used by
    /// the pass, and its score. `None` if there is none.
    pub same: Option<(u32, f32)>,
    /// The score of the last expert that the row uses.
    pub last: f32,
    /// The experts that the next block's router chooses for the row, best first,
    /// with their scores. Some can be in the store.
    pub next: Option<[(u32, f32); USED]>,
}

impl Guess {
    pub const WORDS: usize = 3 + 2 * USED;

    pub fn read(words: &[AtomicU32], next: bool) -> Self {
        let word = |index: usize| words[index].load(Ordering::Relaxed);
        let score = |index| f32::from_bits(word(index));
        Self {
            same: (word(0) != ABSENT).then(|| (word(0), score(1))),
            last: score(2),
            next: next
                .then(|| std::array::from_fn(|place| (word(3 + place), score(3 + USED + place)))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_structures_have_the_words_of_the_source() {
        // 27 + 6 + 32 * 16 + 128 words come before the slots of the missing experts.
        assert_eq!(offset_of!(Step, slot), 673 * 4);
        assert_eq!(offset_of!(Step, tile), (673 + 128) * 4);
        assert_eq!(
            size_of::<Step>(),
            (673 + 128 + 130 * 4 + 3 * 144 + 128 + 130 * 33) * 4
        );
        assert_eq!(Step::groups(Tiles::Missing, Product::Down), 21 * 4);
    }

    #[test]
    fn a_record_is_read_only_with_its_ticket() {
        let words: Vec<_> = (0..Record::WORDS).map(|_| AtomicU32::new(0)).collect();
        let set = |index: usize, value| words[index].store(value, Ordering::Relaxed);
        set(0, 10_239 | 16 << 16);
        set(MOST_USED, 1);
        set(MOST_USED + 1, 1);
        assert_eq!(Record::read(&words, 7), None);
        set(MOST_USED + 3, 7);
        let expected = Record {
            uses: vec![Use {
                key: 10_239,
                rows: 16,
            }],
            missing: 1,
            stalled: false,
        };
        assert_eq!(Record::read(&words, 7), Some(expected));
    }

    #[test]
    fn a_guess_has_the_places_of_the_source() {
        let words: Vec<_> = (0..Guess::WORDS as u32).map(AtomicU32::new).collect();
        let guess = Guess::read(&words, true);
        assert_eq!(guess.same, Some((0, f32::from_bits(1))));
        assert_eq!(guess.last, f32::from_bits(2));
        assert_eq!(guess.next.unwrap()[7], (10, f32::from_bits(18)));
        words[0].store(ABSENT, Ordering::Relaxed);
        let guess = Guess::read(&words, false);
        assert_eq!((guess.same, guess.next), (None, None));
    }

    #[test]
    fn an_arrival_ends_with_its_ticket() {
        let words: Vec<_> = (0..Arrival::WORDS).map(|_| AtomicU32::new(9)).collect();
        let read = || {
            words
                .iter()
                .map(|word| word.load(Ordering::Relaxed))
                .collect::<Vec<_>>()
        };
        Arrival {
            key: 300,
            slot: 4,
            evicted: Some(5),
            staged: Some((1000, [1, 2, 3])),
        }
        .write(&words, 8);
        assert_eq!(read(), [8, 4, 300, 5, 1001, 1002, 1003, 0]);
        Arrival {
            key: 300,
            slot: 4,
            evicted: None,
            staged: None,
        }
        .write(&words, 9);
        assert_eq!(read(), [9, 4, 300, ABSENT, 0, 0, 0, 1]);
        Arrival::refuse(&words, 10);
        assert_eq!(read()[..2], [10, ABSENT]);
    }
}
