//! Times the engine's head, which skips tokens, beside a product with the whole matrix,
//! on recorded rows.
//!
//!     cargo run --release --example skip_time -- <first model file> <record>... [windows=N]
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
