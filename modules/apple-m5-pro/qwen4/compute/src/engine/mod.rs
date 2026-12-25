//! One pass through the whole model: a token, or a tree of up to 16.
//!
//! `Engine` holds the kernels, the weights and the experts, and `Session` what one
//! text has left behind. `../../plain-step.md` explains the chain of a step.

mod pass;
mod room;
pub use pass::Tree;
pub use room::{Aside, Room, Share};

/// Bytes of the state and the tape of a recurrent block.
const RECURRENT_BYTES: u64 = 3_940_352;
/// The other buffers of an engine and of one session: the histories, the captured
/// rows and the rows between dispatches, for passes of up to 16 rows.
const ROW_BYTES: u64 = 6_881_056;

/// Bytes of the buffers of an engine and of one session, beside the dense weights,
/// the expert store, the output head, and the extents of keys and values.
pub const fn state_bytes(recurrent_blocks: u64) -> u64 {
    recurrent_blocks * RECURRENT_BYTES + ROW_BYTES + crate::attention::PAGED_BYTES
}

/// What a group of dispatches computes, to time a step by its parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Part {
    Embedding,
    Ngram,
    Mixes,
    /// The products before and after the recurrent step.
    RecurrentProducts,
    Recurrent,
    /// The products before and after the attention.
    AttentionProducts,
    Attention,
    /// The scores and the choice of blocks in a long context.
    Choice,
    Experts,
    Head,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{
    Ahead, Beside, Clock, Copy, Encoded, Engine, Form, Plain, Prompt, Replay, Rounded, Session, Settings, Stage, Stepped, Waiting,
};
