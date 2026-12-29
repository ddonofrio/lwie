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
pub mod attention;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod experts;
mod form;
mod forms;
mod plan;
pub mod product;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod recurrent;
pub mod state;

pub use form::{Cut, ExpertForm};
pub use forms::Forms;
pub use plan::{chunks, places, Part, ATTENTION_BATCH, NOT_NOW, ROOM};

/// The kernels, in the order in which `engine` compiles them.
pub const ROWS_SOURCE: &str = concat!(include_str!("waiting.metal"), include_str!("rows.metal"));
/// They go after `dense_product::SOURCE`.
pub const MIX_NORM_SOURCE: &str = concat!(
    include_str!("waiting.metal"),
    include_str!("mix_norm.metal")
);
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
    /// Rooms of experts on their way from the SSD.
    pub rooms: usize,
    /// Experts of a room, up to 32. The experts of a room run once the last of them is there.
    pub room: usize,
    /// Groups of fewer rows wait for their routes and read only the experts that
    /// they use. Larger ones read every absent expert ahead. A prompt of one group that may
    /// guess stops that if `probe` says so after its first blocks.
    pub ahead_from: usize,
    /// Whether smaller ones may read ahead too, by the experts that their first blocks lacked.
    pub probe: Probe,
    /// Whether a group that waits for its routes reads likely experts before them.
    pub guess: Guess,
    /// Blocks after the first that the first half of a prompt's first group runs alone,
    /// while the n-gram rows of the other half come from the SSD. A prompt of one chunk
    /// stays whole. 0 makes the whole group wait for all of them. It changes no bit.
    pub lead: usize,
    /// The experts of the blocks after the first are read only once the n-gram rows are
    /// there that those blocks wait for. So the rows have the SSD almost for themselves.
    pub rows_first: bool,
    /// Starts to read the n-gram rows before the pass takes its working memory.
    pub rows_early: bool,
    /// Threads that read the n-gram rows of a prompt from `READERS_FROM` tokens on. 0 takes
    /// the number of a decode step.
    pub row_readers: usize,
    /// Takes the working memory from the expert store, and gives it back.
    pub borrow: bool,
    /// The store lends slots for it as far as it can, so that memory neither goes to the
    /// system nor comes from it. Without this the store gets smaller and grows again.
    pub inside: bool,
    /// Another thread gives it back while the first pass after the prompt runs. That pass
    /// has fewer slots.
    pub grow_later: bool,
    /// Tokens at the end of the prompt whose captured rows `Prompt::window` has.
    pub window: usize,
    /// Tokens at the end of the prompt whose experts enter the store. They replace
    /// those used longest ago. 0 leaves the store alone.
    pub prime: usize,
    /// Takes them from the memory where the pass reads them, if experts of earlier
    /// blocks can leave. The others, or all without this, are read after the prompt.
    pub hand_over: bool,
    /// The pass also gives the best tokens after the last one, in place of a step for it.
    /// Its row then rounds as the others of the prompt do. `Engine::answers` tells when.
    pub answer: bool,
    /// Ends a command after each stage, so that `Prompt::stages` tells their times.
    /// For measurements.
    pub apart: bool,
    /// The newer forms of the kernels that the pass takes.
    pub forms: Forms,
    /// Counts for `Prompt::strays`. For measurements.
    pub checks: bool,
    /// How `Forms::MIXES` divides both products of a mix. It has to gather the outputs.
    pub mixes: product::Staged,
    /// What a prompt of few tokens takes instead.
    pub few: Few,
}

/// The part of `Options` that depends on the tokens of a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Few {
    /// The most tokens of such a prompt.
    pub tokens: usize,
    /// Its `Options::room`. Its experts run after fewer arrivals, and less memory
    /// leaves the store.
    pub room: usize,
    /// The `parts` of its `Options::mixes`, which keep more GPU cores busy.
    pub parts: usize,
}

impl Few {
    pub const BEST: Self = Self {
        tokens: 511,
        room: 8,
        parts: 2,
    };
    /// Prompts of every length take the same form.
    pub const NONE: Self = Self {
        tokens: 0,
        room: ROOM,
        parts: 1,
    };
}

/// How a group of fewer rows than `Options::ahead_from` finds out whether to read the
/// absent experts of its later blocks ahead, and a larger one whether to stop that. The
/// times are nanoseconds on the M5 Pro, fitted to those of QWEN4-102, and the pair has a
/// constant and a part for each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probe {
    /// Blocks that wait for their routes first. 0 leaves all of them to their routes.
    pub blocks: usize,
    /// What the device takes for a block.
    pub block: [usize; 2],
    /// An expert read while its block waits, and the part of a block's reads that its work hides.
    pub waited: usize,
    pub beside: usize,
    /// An expert read ahead.
    pub ahead: usize,
    /// What a group loses that began to read ahead and stops.
    pub turn: usize,
}

impl Probe {
    pub const BEST: Self = Self {
        blocks: 2,
        block: [400_000, 8_800],
        waited: 285_000,
        beside: 400_000,
        ahead: 278_000,
        turn: 25_000_000,
    };
    pub const NONE: Self = Self {
        blocks: 0,
        ..Self::BEST
    };

    /// How many nanoseconds the `left` blocks of a group of `rows` rows gain if their `absent`
    /// experts are read ahead. The blocks before used `lacked` absent experts, and a block
    /// that waits has up to `guesses` of its own read before.
    pub fn gain(
        &self,
        rows: usize,
        left: usize,
        absent: usize,
        lacked: usize,
        guesses: usize,
    ) -> isize {
        let device = left * (self.block[0] + self.block[1] * rows);
        let waits = left
            * (lacked * self.waited / self.blocks)
                .saturating_sub(guesses * self.waited + self.beside);
        (device + waits) as isize - device.max(absent * self.ahead) as isize
    }
}

/// How a group that waits for its routes uses the time in which the SSD would rest. The
/// router of the next block also runs on the rows that the experts of a block read. It names
/// most of the experts that it will choose for its own rows, and the absent ones are read
/// one after another until those are known. They go into the next of `Options::rooms`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Guess {
    /// The most experts for a block, up to a room of them. 0 reads none.
    pub most: usize,
    /// The absent experts that the blocks before must have used, for each ten of them.
    pub lacked: usize,
    /// The most tokens of a prompt that does so. It reads the experts of a block in parts of
    /// `Few::room`. From `Options::ahead_from` rows on it begins as one that reads ahead.
    pub tokens: usize,
}

impl Guess {
    pub const BEST: Self = Self {
        most: 8,
        lacked: 2,
        tokens: 959,
    };
    pub const NONE: Self = Self {
        most: 0,
        ..Self::BEST
    };

    /// Whether to guess for the next block after `blocks` that used `lacked` absent experts.
    pub fn pays(&self, blocks: usize, lacked: usize) -> bool {
        self.most > 0 && lacked * 10 >= self.lacked * blocks
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: 2048,
            group: 4,
            products: product::Selection::ByMatrix,
            experts: ExpertForm::COPIED,
            rooms: 3,
            room: ROOM,
            ahead_from: 608,
            probe: Probe::BEST,
            guess: Guess::BEST,
            lead: 6,
            rows_first: true,
            rows_early: true,
            row_readers: 96,
            borrow: true,
            inside: true,
            grow_later: true,
            window: 2048,
            prime: 0,
            hand_over: true,
            answer: true,
            apart: false,
            forms: Forms::BEST,
            checks: false,
            mixes: product::Staged::BEST,
            few: Few::BEST,
        }
    }
}

impl Options {
    /// What a prompt of so many tokens takes.
    pub fn at(self, tokens: usize) -> Self {
        let few = tokens <= self.few.tokens;
        let guess = if tokens <= self.guess.tokens {
            self.guess
        } else {
            Guess::NONE
        };
        let room = if few || guess.most > 0 && tokens < self.ahead_from {
            self.few.room
        } else {
            self.room
        };
        let parts = if few {
            self.few.parts
        } else {
            self.mixes.parts
        };
        Self {
            room,
            guess,
            mixes: product::Staged {
                parts,
                ..self.mixes
            },
            ..self
        }
    }

    /// The most tokens of a prompt whose rows have the bits of `few`, and not those of a
    /// longer prompt.
    pub fn own_bits(&self) -> usize {
        if self.few.parts == self.mixes.parts {
            0
        } else {
            self.few.tokens
        }
    }

    /// The options for the last `rest` tokens of a prompt of `tokens` tokens, which give
    /// them the bits that they have when it is read whole. The kernels are the same.
    pub fn as_whole(self, tokens: usize, rest: usize) -> Self {
        let Self { room, .. } = self.at(rest);
        let few = Few {
            tokens: if tokens > self.few.tokens {
                0
            } else {
                usize::MAX
            },
            room,
            ..self.few
        };
        Self { room, few, ..self }
    }

    /// The form of the routed experts: `experts`, or in place of the first one the newer
    /// one of `Forms::EXPERTS`.
    pub fn expert_form(&self) -> ExpertForm {
        if self.experts == ExpertForm::COPIED && self.forms.has(Forms::EXPERTS) {
            ExpertForm::BEST
        } else {
            self.experts
        }
    }

    /// Whether the experts run over the rows of a whole group. Larger groups run them
    /// for each chunk.
    pub fn grouped(&self) -> bool {
        self.forms.has(Forms::GROUPED) && self.width * self.group <= MOST_WIDTH
    }

    /// A text can stop for a copy at each multiple of these tokens. What goes on from the
    /// copy then has the bits of a text that did not stop.
    pub fn copy_step(&self) -> usize {
        let blocks = [
            Forms::STATE_BLOCKS,
            Forms::STATE_ROUNDED,
            Forms::STATE_JOINED,
        ]
        .into_iter()
        .any(|form| self.forms.has(form));
        if blocks {
            state::FRESH
        } else {
            crate::prefix::BLOCK
        }
    }

    /// Why the options cannot run, if they cannot.
    pub fn problem(&self) -> Option<&'static str> {
        if self.width == 0 || !self.width.is_multiple_of(64) || self.width > MOST_WIDTH {
            return Some("A chunk has a multiple of 64 rows, up to 8,192");
        }
        if self.group == 0 || self.rooms < 2 || self.window == 0 {
            return Some("A prompt needs a group, two rooms and a window");
        }
        if [self.room, self.few.room]
            .iter()
            .any(|&room| room == 0 || room > ROOM)
        {
            return Some("A room has 1 to 32 experts");
        }
        if !self.mixes.gather {
            return Some("The products of a mix gather their outputs");
        }
        let mixes = [self.mixes, self.at(0).mixes].map(product::Form::Staged);
        self.products
            .problem()
            .or_else(|| mixes.iter().find_map(product::Form::problem))
            .or_else(|| self.experts.problem())
    }
}

/// Shorter prompts read their n-gram rows with the threads of a decode step.
pub const READERS_FROM: usize = 512;

/// Routes of the rows whose experts run at once are numbered in 16 bits.
const MOST_WIDTH: usize = 8192;
