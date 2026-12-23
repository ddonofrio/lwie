//! Interfaces implemented by Little Whale Inference Engine.
pub mod attention;
pub mod attention_dispatch;
pub mod attention_inputs;
pub mod bpe;
pub mod conv;
pub mod delta;
pub mod delta_inputs;
pub mod delta_output;
pub mod gguf;
pub mod int8_operands;
pub mod metal;
pub mod q8;
pub mod qwen35;
pub mod weights;

pub mod recurrent_dispatch;

pub mod decode_workspace;
pub mod embedding;
pub mod ffn;
pub mod forward;
pub mod model_bindings;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod native_encoder;
pub mod output;
pub mod residual_rms;

#[cfg(feature = "vocab-prune")]
mod vocab_prune;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod native_model;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod text;

#[cfg(all(
    test,
    feature = "batch-verify",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod batch;

#[cfg(all(
    feature = "prefill-blocked",
    target_os = "macos",
    target_arch = "aarch64"
))]
mod prefill;

// Pure Rust: the acceptance rule and the proposers of the speculative step.
// The batch verifier's tests use the same acceptance rule.
#[cfg(any(feature = "speculative", all(test, feature = "batch-verify")))]
pub mod agreement;

#[cfg(feature = "speculative")]
pub mod propose;

#[cfg(feature = "speculative")]
pub mod simulate;

#[cfg(all(feature = "speculative", feature = "batch-verify"))]
compile_error!(
    "speculative reads the vocab-prune and ffn-down-tile layouts, which batch-verify disables"
);

#[cfg(feature = "speculative")]
#[cfg_attr(not(test), allow(dead_code))]
mod spec_q8;

#[cfg(all(feature = "speculative", target_os = "macos", target_arch = "aarch64"))]
pub mod speculate;

#[cfg(all(feature = "speculative", target_os = "macos", target_arch = "aarch64"))]
mod first_projection;

// The MTP head: tensor reader, resident plan and acceptance statistic. Its
// GPU half is `native_model::mtp`.
#[cfg(feature = "mtp")]
pub mod mtp;

// The sampler and the chat format (pure Rust); the GPU half of the exact
// top candidates is in `vocab_prune` and `select_top.metal`.
#[cfg(feature = "sampling")]
pub mod sample;

#[cfg(feature = "sampling")]
pub mod chat;
