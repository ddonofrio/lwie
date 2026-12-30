//! Interfaces implemented by Little Whale Inference Engine.
// Unit tests share fixtures with the integration tests, which name the crate.
#[cfg(test)]
extern crate self as lwie;
#[cfg(all(test, feature = "speculative", target_os = "macos", target_arch = "aarch64"))]
#[path = "../tests/fixtures/qwen35.rs"]
mod test_directory;

pub mod gguf;
pub mod bpe;
pub mod qwen35;
pub mod q8;
pub mod int8_operands;
pub mod metal;
pub mod delta;
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
mod pipelines;
pub mod attention;
pub mod weights;
pub mod conv;
pub mod delta_inputs;
pub mod delta_output;
pub mod attention_inputs;
pub mod attention_dispatch;

pub mod recurrent_dispatch;
#[cfg(feature = "prefill-fp16")]
pub mod prompt_forms;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod native_encoder;
pub mod decode_workspace;
pub mod model_bindings;
pub mod residual_rms;
pub mod ffn;
pub mod forward;
pub mod embedding;
pub mod embedding_table;
pub mod output;

#[cfg(feature = "vocab-prune")]
mod vocab_prune;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod native_model;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod text;

#[cfg(all(test, feature = "batch-verify", target_os = "macos", target_arch = "aarch64"))]
mod batch;

#[cfg(all(feature = "prefill-blocked", target_os = "macos", target_arch = "aarch64"))]
mod prefill;
#[cfg(all(feature = "prefill-blocked", target_os = "macos", target_arch = "aarch64"))]
mod prompt_space;

// Pure Rust: the acceptance rule and the proposers of the speculative step.
// The batch verifier's tests use the same acceptance rule.
#[cfg(any(feature = "speculative", all(test, feature = "batch-verify")))]
pub mod agreement;

// Which copies of the recurrent state a request takes and resumes from.
#[cfg(all(feature = "prefill-fp16", feature = "speculative"))]
pub mod prefix;

#[cfg(feature = "speculative")]
pub mod propose;

#[cfg(feature = "speculative")]
pub mod simulate;

#[cfg(all(feature = "speculative", feature = "batch-verify"))]
compile_error!("speculative reads the vocab-prune and ffn-down-tile layouts, which batch-verify disables");

#[cfg(feature = "speculative")]
#[cfg_attr(not(test), allow(dead_code))]
mod spec_q8;

#[cfg(feature = "sequences")]
#[cfg_attr(not(test), allow(dead_code))]
mod spec_matrix;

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
