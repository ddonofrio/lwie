//! Times the recurrent step of the 30 blocks on synthetic rows and weights.
//!
//!     cargo run --release --locked --example recurrent_step -- [rounds] [arm ...]
//!
//! Without names it runs every arm. Run nothing else on the machine.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod timing;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    timing::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The recurrent step needs a Mac with Apple silicon".into())
}
