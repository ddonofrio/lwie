//! Times the dense part of the 40 blocks as one chain, cut in several ways.
//!
//!     cargo run --release --example block_chain -- <first model file> <mode> [rounds]
//!
//! `mixes` compares the choices for each half of a mix, and `chain` the ways to
//! cut a block. `../../DEVELOPMENT.md` explains both.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod chain;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The timing needs a Mac with Apple silicon".into())
}
