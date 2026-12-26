//! The n-gram embedding, which enters the streams before block 1.
//!
//! A token has 16 rows of a table of 11 GiB that stays on the SSD: eight chosen
//! by the token and the one before, and eight by those and the one before them.
//! The rows depend on nothing else, so `store` brings them before a pass starts.
//! `history` says where each row of a pass finds the rows before it, and
//! `kernels` runs the stage. ../../ngram.md explains the choices.

pub mod history;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod kernels;
pub mod store;
