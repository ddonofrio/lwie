//! One pass through the whole model: a token, or a tree of up to 16.
//!
//! `Engine` holds the kernels, the weights and the experts, and `Session` what one
//! text has left behind. `../../plain-step.md` explains the chain of a step.

mod pass;
pub use pass::Tree;

/// Bytes of the state and the tape of a recurrent block.
const RECURRENT_BYTES: u64 = 3_940_352;
/// The other buffers of an engine and of one session: the histories, the captured
/// rows and the rows between dispatches, for passes of up to 16 rows.
const ROW_BYTES: u64 = 6_356_768;

/// Bytes of the buffers of an engine and of one session, beside the dense weights,
/// the expert store, the output head, and the keys and values.
pub const fn state_bytes(recurrent_blocks: u64) -> u64 {
    recurrent_blocks * RECURRENT_BYTES + ROW_BYTES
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
    Experts,
    Head,
}

/// A wait of a step for the end of every dispatch before it, by what ends there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Wait {
    MixDown,
    /// A mix before the products of a mixer, or before the head.
    MixUp,
    /// A mix before the route of the experts.
    ExpertMix,
    /// The products of a mixer's input.
    Inputs,
    /// The recurrent step.
    Recurrent,
    /// The store of keys and values.
    Store,
    Attention,
    /// The product of a mixer's output.
    Output,
    Route,
    /// All the products of the experts. The wait inside them stays.
    Experts,
    /// The embedding and the n-gram stage.
    Ngram,
}

impl Wait {
    pub const ALL: [Self; 11] = [
        Self::MixDown, Self::MixUp, Self::ExpertMix, Self::Inputs, Self::Recurrent, Self::Store, Self::Attention, Self::Output,
        Self::Route, Self::Experts, Self::Ngram,
    ];
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Engine, Form, Held, Replay, Rounded, Session, Settings, Stepped};
