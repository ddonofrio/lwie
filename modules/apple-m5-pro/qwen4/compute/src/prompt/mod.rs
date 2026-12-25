//! Many tokens of a prompt through the model at once.
//!
//! A prompt is cut into chunks, and up to four chunks form a group. Each block
//! runs over all the chunks of a group before the next block starts. So a matrix
//! is decoded once for many rows, and an expert that is not in the store is read
//! once for the group. `../../../prompt-pass.md` explains the pass.
//!
//! The experts of a block that are absent run from the memory that the SSD filled,
//! in the order of the file. They take no slot, but for those that `Options::prime` keeps.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod experts;
mod form;
mod forms;
mod plan;
pub mod product;
pub mod state;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod attention;

pub use form::{Cut, ExpertForm};
pub use forms::Forms;
pub use plan::{chunks, places, Part, ATTENTION_BATCH, NOT_NOW, ROOM};

/// The kernels, in the order in which `engine` compiles them.
pub const ROWS_SOURCE: &str = include_str!("rows.metal");
pub const MIXES_SOURCE: &str = include_str!("mixes.metal");
pub const PRODUCT_SOURCE: &str = include_str!("product.metal");
pub const STAGED_SOURCE: &str = include_str!("staged.metal");
/// `lwie_prompt_product` with weights in the operands of the matrix units.
pub const HELD_SOURCE: &str = include_str!("held.metal");
pub const ROUTER_SOURCE: &str = include_str!("router.metal");
pub const RECURRENT_SOURCE: &str = include_str!("recurrent.metal");
/// Follows `RECURRENT_SOURCE`.
pub const RECURRENT_SUMS_SOURCE: &str = include_str!("recurrent_sums.metal");
pub const RECURRENT_BLOCKS_SOURCE: &str = include_str!("recurrent_blocks.metal");
pub const EXPERTS_SOURCE: &str = include_str!("experts.metal");
pub const EXPERT_TILES_SOURCE: &str = include_str!("expert_tiles.metal");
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
    /// How the products with the dense matrices divide their work.
    pub products: product::Selection,
    /// How the products of the routed experts run.
    pub experts: ExpertForm,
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
    /// Ends a command after each stage, so that `Prompt::stages` tells their times.
    /// For measurements.
    pub apart: bool,
    /// The newer forms of the kernels that the pass takes.
    pub forms: Forms,
    /// Counts for `Prompt::strays`. For measurements.
    pub checks: bool,
    /// The kernels of `Forms::MIXES`.
    pub mixes: Mixes,
}

impl Default for Options {
    fn default() -> Self {
        Self { width: 2048, group: 4, products: product::Selection::ByMatrix, experts: ExpertForm::COPIED, rooms: 3, ahead_from: 512, borrow: true, window: 2048, prime: 0, hand_over: true, apart: false, forms: Forms::BEST, checks: false, mixes: Mixes::DEFAULT }
    }
}

impl Options {
    /// The form of the routed experts: `experts`, or in place of the first one the newer
    /// one of `Forms::EXPERTS`.
    pub fn expert_form(&self) -> ExpertForm {
        if self.experts == ExpertForm::COPIED && self.forms.has(Forms::EXPERTS) { ExpertForm::BEST } else { self.experts }
    }

    /// Whether the experts run over the rows of a whole group. Larger groups run them
    /// for each chunk.
    pub fn grouped(&self) -> bool {
        self.forms.has(Forms::GROUPED) && self.width * self.group <= MOST_WIDTH
    }

    /// Why the options cannot run, if they cannot.
    pub fn problem(&self) -> Option<&'static str> {
        if self.width == 0 || !self.width.is_multiple_of(64) || self.width > MOST_WIDTH {
            return Some("A chunk has a multiple of 64 rows, up to 8,192");
        }
        if self.group == 0 || self.rooms < 2 || self.window == 0 {
            return Some("A prompt needs a group, two rooms and a window");
        }
        if self.mixes.tiles().iter().any(|tile| !(1..=4).contains(&tile.sets) || !(1..=8).contains(&tile.simds)) {
            return Some("A product of a mix takes 1 to 4 sets of rows and 1 to 8 SIMD groups");
        }
        if [self.mixes.slice, self.mixes.piece].iter().any(|&rows| rows == 0 || !rows.is_multiple_of(16)) {
            return Some("The slices of a mix and their pieces have a multiple of 16 rows");
        }
        if self.mixes.staged_up.is_some_and(|staged| !staged.gather) {
            return Some("The second product of a mix gathers its outputs");
        }
        for staged in [self.mixes.staged, self.mixes.staged_up].into_iter().flatten() {
            if !self.mixes.slice.is_multiple_of(product::ROOM_ROWS) || !self.mixes.piece.is_multiple_of(product::ROOM_ROWS) {
                return Some("A slice before a staged product, and a piece of it, have a multiple of 64 rows");
            }
            if let Some(problem) = product::Form::Staged(staged).problem() {
                return Some(problem);
            }
        }
        self.products.problem().or_else(|| self.experts.problem())
    }
}

/// The work of a threadgroup in a product of `mixes.metal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    /// Sets of 16 rows that share one decode of the matrix.
    pub sets: usize,
    /// SIMD groups with 32 outputs each.
    pub simds: usize,
}

/// The kernels of `Forms::MIXES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mixes {
    pub down: Tile,
    /// Takes `staged.metal` in this form for the first product, and not `down`.
    pub staged: Option<product::Staged>,
    /// The same for the second product. It has to gather its outputs.
    pub staged_up: Option<product::Staged>,
    pub up: Tile,
    /// Keeps the sums of every set in the operands of the matrix units.
    pub hold: bool,
    /// Rows of a slice with `Forms::MIX_SLICES`.
    pub slice: usize,
    /// Rows of a dispatch there. The norm of one slice takes turns with the products of
    /// others piece by piece, so that the one waits for memory while the others compute.
    pub piece: usize,
}

impl Mixes {
    pub const DEFAULT: Self =
        Self { down: Tile { sets: 4, simds: 1 }, staged: None, staged_up: None, up: Tile { sets: 2, simds: 1 }, hold: true, slice: 1024, piece: 128 };

    /// The form of `staged` that won, over the first product alone.
    pub const STAGED: product::Staged =
        product::Staged { simds: 1, batch: 32, gather: true, decode: crate::dense_product::Decode::Subnormal, ..product::Staged::new(48) };

    fn tiles(&self) -> [Tile; 2] {
        [self.down, self.up]
    }
}

/// Routes of the rows whose experts run at once are numbered in 16 bits.
const MOST_WIDTH: usize = 8192;
