//! Times the dense products of a pass on the weights of the real model.
//!
//!     cargo run --release --example dense_time -- <first model file> <mode> [rounds]
//!
//! `screen` runs many choices for each shape of matrix, `time` the choices of the
//! module against reading the bytes. `../../DEVELOPMENT.md` explains both.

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
