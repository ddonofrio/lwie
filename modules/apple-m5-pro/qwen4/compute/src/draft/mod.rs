//! DFlash2, the draft that guesses the next seven tokens in one run.
//!
//! `benchmarks/dflash.py` is the scalar form of what the device computes, and
//! `../../../draft.md` explains the kernels. Every machine builds the reader
//! and the rounding of the weights. The run needs Apple silicon.

mod folder;
pub mod links;
pub mod list;
pub mod pack;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;
mod sizes;

pub use folder::Folder;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use run::{Dispatch, Draft, Guesses, Request, Tuning};
pub use sizes::{Sizes, Window};

use crate::qwen4;

pub const SOURCE: &str = include_str!("kernels.metal");

/// The rows of a run: the known token and the guesses.
pub const BLOCK: usize = 8;
pub const LEVELS: usize = BLOCK - 1;
/// Candidates of each guess.
pub const CANDIDATES: usize = 16;
/// Tokens that a row of the draft attends to.
pub const WINDOW: usize = 2048;
/// The most rows of the target that one run adds to the window.
pub const MOST_ROWS: usize = 64;

const WIDTH: usize = qwen4::WIDTH as usize;
const INNER: usize = 6144;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD: usize = 128;
const ATTENTION: usize = HEADS * HEAD;
/// The keys and the values of a row, one after the other.
const KV: usize = 2 * KV_HEADS * HEAD;
const QKV: usize = ATTENTION + KV;
/// Two convolutions of two taps, for groups of 16 columns.
const DYNAMIC: usize = 4 * WIDTH / 16;
const RANK: usize = 256;
/// Outputs side by side in a matrix, also in the head.
pub const TILE: usize = pack::TILE;

/// The tokens that a run guesses from. A smaller head takes less time to read,
/// and text that stays in one rarely leaves it (Splash 4250b866,
/// `runtime/model/DFlashDraft.hpp`, `proposesFrom`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vocabulary {
    /// The lowest IDs, which are the most frequent tokens because they follow the
    /// order of the merges. It goes with a [`list::List`] only.
    Listed,
    Narrow,
    Middle,
    Whole,
}

impl Vocabulary {
    /// The special tokens belong to every vocabulary.
    pub const SPECIAL: u32 = 248_000;
    /// How many of the last tokens decide, the known one included.
    pub const RECENT: usize = 64;

    /// Splash's choice without a list: the smallest one that holds the last tokens
    /// of `tokens`.
    pub fn of(tokens: &[u32]) -> Self {
        let recent = &tokens[tokens.len().saturating_sub(Self::RECENT)..];
        [Self::Narrow, Self::Middle]
            .into_iter()
            .find(|own| recent.iter().all(|&token| own.contains(token)))
            .unwrap_or(Self::Whole)
    }

    /// The tokens below this one and the special ones belong to it.
    pub const fn limit(self) -> u32 {
        match self {
            Self::Listed => 32_768,
            Self::Narrow => 95_744,
            Self::Middle => 148_288,
            Self::Whole => Self::SPECIAL,
        }
    }

    pub const fn contains(self, token: u32) -> bool {
        token < self.limit() || token >= Self::SPECIAL
    }

    /// Rows of the head that a run reads, without those of a list.
    pub const fn rows(self) -> usize {
        self.limit() as usize + (qwen4::VOCABULARY as u32 - Self::SPECIAL) as usize
    }
}
