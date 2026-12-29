//! Times passes of the real model as its context grows, and what the expert store
//! gives up for the keys and values.
//!
//!     cargo run --release --example long_context -- MODEL SEQUENCES [--line 0] [--at 1000,32000,100000] [--passes 64] [--rows 1,2,4,8]
//!     cargo run --release --example long_context -- MODEL SEQUENCES --scorings [--line 0] [--at 8000,32000,97000,129000] [--rows 1,2,4,8] [--passes 24]
//!
//! MODEL is the first file of the model, and SEQUENCES has a line of token IDs for
//! each text. `--rows` times passes of those numbers of rows, each twice over the
//! same tokens, and nothing else. `--scorings` times the ways to
//! choose the blocks. `../../DEVELOPMENT.md` explains what it prints.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod scorings;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod time;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    time::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The engine needs a Mac with Apple silicon".into())
}
