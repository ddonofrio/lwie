//! Times a stand-in for the model's own prediction block beside the draft (issue 144).
//!
//!     cargo run --release --example block_beside -- MODEL DRAFT SEQUENCES [--line 0] [--from 800] [--passes 60]
//!
//! MODEL is the first file of the model, DRAFT the folder of the draft, and SEQUENCES
//! has a line of token IDs for each text. The stand-in is an attention block of the
//! trunk with one more product and mix. Each pass runs every arm once: the draft alone,
//! the block alone, and both in one command, one after the other and in shared groups.
//! The figure that counts is the command with the block less the draft alone.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "../verify_pass/trees.rs"]
#[allow(dead_code)]
mod trees;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The engine needs a Mac with Apple silicon".into())
}
