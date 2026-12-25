//! Times a product with the whole head of the real model, the selection and the sampler.
//!
//!     cargo run --release --example head_time -- <first model file> [screen]
//!
//! `../../DEVELOPMENT.md` explains the output.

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
