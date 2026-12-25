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
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod recurrent;
pub mod state;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod attention;

pub use form::{Cut, ExpertForm};
pub use forms::{Forms, Lists};
pub use plan::{chunks, places, Part, ATTENTION_BATCH, NOT_NOW, ROOM};

/// The kernels, in the order in which `engine` compiles them.
pub const ROWS_SOURCE: &str = include_str!("rows.metal");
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
/// Goes after `SHARED_SOURCE`.
pub const ATTENTION_TILE_SOURCE: &str = include_str!("attention_tile.metal");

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
    /// How `Forms::MIXES` divides both products of a mix. It has to gather the outputs.
    pub mixes: product::Staged,
}

impl Default for Options {
    fn default() -> Self {
        Self { width: 2048, group: 4, products: product::Selection::ByMatrix, experts: ExpertForm::COPIED, rooms: 3, ahead_from: 512, borrow: true, window: 2048, prime: 0, hand_over: true, apart: false, forms: Forms::BEST, checks: false, mixes: product::Staged::BEST }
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

    /// A text can stop for a copy at each multiple of these tokens. What goes on from the
    /// copy then has the bits of a text that did not stop.
    pub fn copy_step(&self) -> usize {
        let blocks = self.forms.has(Forms::STATE_BLOCKS) || self.forms.has(Forms::STATE_ROUNDED);
        if blocks { state::FRESH } else { crate::prefix::BLOCK }
    }

    /// Why the options cannot run, if they cannot.
    pub fn problem(&self) -> Option<&'static str> {
        if self.width == 0 || !self.width.is_multiple_of(64) || self.width > MOST_WIDTH {
            return Some("A chunk has a multiple of 64 rows, up to 8,192");
        }
        if self.group == 0 || self.rooms < 2 || self.window == 0 {
            return Some("A prompt needs a group, two rooms and a window");
        }
        if !self.mixes.gather {
            return Some("The products of a mix gather their outputs");
        }
        self.products.problem().or_else(|| product::Form::Staged(self.mixes).problem()).or_else(|| self.experts.problem())
    }
}

/// Routes of the rows whose experts run at once are numbered in 16 bits.
const MOST_WIDTH: usize = 8192;
