//! Compares one kernel on the device with the scalar reference, on rows of the real model.
//!
//!     cargo run --release --example stage_check -- <first model file> <check> [sequences.txt]
//!
//! The sequences are lines of token IDs. Without a file it takes a short chat
//! prompt. The command fails when an output passes its limit.
//!
//! To add a check, write a module here that implements `Check`, and list it in `CHECKS`.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod checks;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    checks::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The stage check needs a Mac with Apple silicon".into())
}
