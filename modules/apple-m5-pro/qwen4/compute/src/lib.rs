//! Qwen4-35B-A3B on Apple M5 Pro.
//!
//! Every machine builds the file reader, the binder, the scalar decoders and
//! reference, the memory plan, the tokenizer, and the offline studies of routing and of the
//! output head. The device layer and what runs on it build on Apple silicon only.

pub mod attention;
pub mod check;
pub mod decode;
pub mod dense;
pub mod dense_product;
pub mod draft;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod embedding;
pub mod engine;
pub mod expert;
pub mod expert_step;
pub mod expert_store;
pub mod files;
pub mod gguf;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod handoff;
pub mod head;
pub mod memory;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod model;
pub mod ngram;
pub mod order;
pub mod output;
pub mod prefix;
pub mod prompt;
pub mod qwen4;
pub mod recurrent;
pub mod reference;
pub mod routing;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod signals;
pub mod speculation;
pub mod stream_mix;
pub mod tokenizer;
