//! Many tokens of a prompt through the model at once.
//!
//! A prompt is cut into chunks, and up to four chunks form a group. Each block
//! runs over all the chunks of a group before the next block starts. So a matrix
//! is decoded once for many rows, and an expert that is not in the store is read
//! once for the group. `../../../prompt-pass.md` explains the pass.
//!
//! The experts of a block that are absent run from the memory that the SSD filled,
//! in the order of the file. They take no slot, but for those that `Options::prime` keeps.

mod plan;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod attention;

pub use plan::{chunks, places, Part, ATTENTION_BATCH, NOT_NOW, ROOM, TILE_SETS};

/// The kernels, in the order in which `engine` compiles them.
pub const ROWS_SOURCE: &str = include_str!("rows.metal");
pub const PRODUCT_SOURCE: &str = include_str!("product.metal");
pub const RECURRENT_SOURCE: &str = include_str!("recurrent.metal");
pub const EXPERTS_SOURCE: &str = include_str!("experts.metal");
pub const ATTENTION_SOURCE: &str = include_str!("attention.metal");
/// Goes after `ATTENTION_SOURCE`.
pub const SHARED_SOURCE: &str = include_str!("shared.metal");

/// How the engine reads a prompt. The results do not depend on it beyond rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The most rows of a chunk, a multiple of 64.
    pub width: usize,
    /// The most chunks of a group.
    pub group: usize,
    /// Sets of 16 rows that share one decode of a dense matrix: 1, 2, 4 or 8.
    pub sets: usize,
    /// Rooms of 32 experts on their way from the SSD.
    pub rooms: usize,
    /// Groups of fewer rows wait for their routes and read only the experts that
    /// they use. Larger ones read every absent expert ahead.
    pub ahead_from: usize,
    /// Takes the working memory from the expert store, and gives it back.
    pub borrow: bool,
    /// Tokens at the end of the prompt whose captured rows `Prompt::window` has.
    pub window: usize,
    /// Tokens at the end of the prompt whose experts enter the store. They replace
    /// those used longest ago. 0 leaves the store alone.
    pub prime: usize,
    /// Takes them from the memory where the pass reads them, if experts of earlier
    /// blocks can leave. The others, or all without this, are read after the prompt.
    pub hand_over: bool,
    /// Scores the blocks of tokens in the matrix units first, where rows choose among them.
    pub near: bool,
    /// Rows that attend over one joined list of blocks: 1, 2 or 4. With 0 each row
    /// reads its own list, in the kernels of the rows that see less.
    pub together: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { width: 2048, group: 4, sets: 4, rooms: 3, ahead_from: 512, borrow: true, window: 2048, prime: 0, hand_over: true, near: false, together: 0 }
    }
}

impl Options {
    /// Why the options cannot run, if they cannot.
    pub fn problem(&self) -> Option<&'static str> {
        if self.width == 0 || !self.width.is_multiple_of(64) || self.width > MOST_WIDTH {
            return Some("A chunk has a multiple of 64 rows, up to 8,192");
        }
        if ![1, 2, 4, 8].contains(&self.sets) || self.group == 0 || self.rooms < 2 || self.window == 0 {
            return Some("A prompt needs a group, two rooms, a window, and 1, 2, 4 or 8 sets of rows");
        }
        if ![0, 1, 2, 4].contains(&self.together) {
            return Some("1, 2 or 4 rows share a list of blocks, or none do");
        }
        None
    }
}

/// Routes of a chunk are numbered in 16 bits.
const MOST_WIDTH: usize = 8192;
