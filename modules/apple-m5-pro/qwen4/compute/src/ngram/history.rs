//! Places the gated rows that the convolution reads.
//!
//! Its taps read a row and the ones 3, 6 and 9 tokens before it. Each row of a
//! pass takes a free slot, and the kept rows stay in theirs: a commit moves no bytes.

use crate::qwen4::{CONVOLUTION, NGRAM_SIZE};

pub const TAPS: usize = CONVOLUTION as usize;
/// Committed rows that a later token can read.
pub const REACH: usize = (TAPS - 1) * NGRAM_SIZE;
/// A slot that always holds zeros: the rows before the start of the text.
const ZEROS: u32 = 0;

/// For each tap, the slot that it reads, from the oldest to the row's own.
pub type Slots = [u32; TAPS];

#[derive(Debug)]
pub struct History {
    slots: u32,
    /// The slots of the last committed rows, the oldest first.
    committed: [u32; REACH],
    /// The slots of the rows of the last pass.
    pass: Vec<u32>,
}

impl History {
    /// The slots that passes of at most `rows` rows need.
    pub const fn slots(rows: usize) -> usize {
        1 + REACH + rows
    }

    pub fn new(rows: usize) -> Self {
        Self {
            slots: Self::slots(rows) as u32,
            committed: [ZEROS; REACH],
            pass: Vec::new(),
        }
    }

    /// Forgets the text.
    pub fn clear(&mut self) {
        self.committed = [ZEROS; REACH];
        self.pass.clear();
    }

    /// Gives slots to the rows of a pass. `parents` names for each row an earlier
    /// row of the pass, or none for one that follows the committed text. Rows of
    /// the pass before that were not kept lose their slots.
    pub fn place(&mut self, parents: &[Option<usize>]) -> Vec<Slots> {
        let free = (1..self.slots).filter(|slot| !self.committed.contains(slot));
        self.pass = free.take(parents.len()).collect();
        assert_eq!(
            self.pass.len(),
            parents.len(),
            "The pass has more rows than the history was made for"
        );
        (0..parents.len())
            .map(|row| {
                assert!(
                    parents[row].is_none_or(|parent| parent < row),
                    "A parent comes before its child"
                );
                std::array::from_fn(|tap| self.back(parents, row, (TAPS - 1 - tap) * NGRAM_SIZE))
            })
            .collect()
    }

    /// The slot of the token that stands `distance` tokens before a row.
    fn back(&self, parents: &[Option<usize>], mut row: usize, distance: usize) -> u32 {
        for left in (0..distance).rev() {
            match parents[row] {
                Some(parent) => row = parent,
                None => return self.committed[REACH - 1 - left],
            }
        }
        self.pass[row]
    }

    /// The slots of the last committed rows, the oldest first. A slot of zeros
    /// stands for a row before the text.
    pub fn committed(&self) -> [u32; REACH] {
        self.committed
    }

    /// Takes the first slots after the zeros for the last rows of a prompt, the
    /// oldest first. The rows before them have to be in no use.
    pub fn restart(&mut self) {
        self.pass.clear();
        self.committed = std::array::from_fn(|index| index as u32 + 1);
    }

    /// Commits rows of the last pass, in the order of the text.
    pub fn keep(&mut self, rows: impl IntoIterator<Item = usize>) {
        for row in rows {
            self.committed.rotate_left(1);
            self.committed[REACH - 1] = self.pass[row];
        }
        self.pass.clear();
    }
}
