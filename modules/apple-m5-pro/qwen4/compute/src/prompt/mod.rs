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
pub mod state;

pub use plan::{chunks, places, Part, ATTENTION_BATCH, NOT_NOW, ROOM, TILE_SETS};

/// The kernels, in the order in which `engine` compiles them.
pub const ROWS_SOURCE: &str = include_str!("rows.metal");
pub const PRODUCT_SOURCE: &str = include_str!("product.metal");
pub const RECURRENT_SOURCE: &str = include_str!("recurrent.metal");
/// Follows `RECURRENT_SOURCE`.
pub const RECURRENT_SUMS_SOURCE: &str = include_str!("recurrent_sums.metal");
pub const RECURRENT_BLOCKS_SOURCE: &str = include_str!("recurrent_blocks.metal");
pub const EXPERTS_SOURCE: &str = include_str!("experts.metal");
pub const ATTENTION_SOURCE: &str = include_str!("attention.metal");

/// How the recurrent state goes through the rows of a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StateForm {
    /// One row after another, with the operations of a plain step.
    #[default]
    Rows,
    /// The operations and the bits of `Rows`, laid out so that a thread reads fewer
    /// keys and queries.
    Sums,
    /// The same with two value heads in a SIMD group, those that share their keys.
    PairedSums,
    /// In blocks of 16 rows in the matrix units, with keys and queries as two FP16
    /// parts. The state differs from that of `Rows` by rounding.
    Blocks,
    /// The same with keys and queries rounded to BF16, as Splash takes them.
    RoundedBlocks,
}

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
    /// How the recurrent state goes through the rows.
    pub state: StateForm,
    /// Ends a command after each stage, so that `Prompt::stages` tells their times.
    /// For measurements.
    pub apart: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: 2048, group: 4, sets: 4, rooms: 3, ahead_from: 512, borrow: true, window: 2048, prime: 0, hand_over: true,
            state: StateForm::Rows, apart: false,
        }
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
        None
    }
}

/// Routes of a chunk are numbered in 16 bits.
const MOST_WIDTH: usize = 8192;
