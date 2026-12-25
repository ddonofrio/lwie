//! Asks whether weights that the device has just read come faster the second time, and
//! whether a product gains when its weights are read beside the small kernel before it.
//! It needs no model.
//!
//!     cargo run --release --example weights_ahead -- [rounds]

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
