//! Holds all the memory that the plan names, and records what the system says about it.
//!
//!     cargo run --release --example hold_memory -- <first model file> [options]
//!
//! Options: `--context N`, the tokens whose keys and values are held (0);
//! `--slots N`, the expert slots (those of the plan at that context); `--seconds N` (600);
//! `--step N`, the buffers of 32 slots that are filled before the device reads
//! them and the next are allocated (all at once).
//!
//! The store takes expert bytes of the file, and the device reads all of it once
//! a second. The table goes to the standard output, one line a second. The
//! command stops with an error when swap grows or the footprint passes the plan.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod hold;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    hold::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("This measurement needs a Mac with Apple silicon".into())
}
