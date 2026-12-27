//! Gives the memory and the time that the engine's two sets of kernels take, for rows
//! stored in f32 and in BF16. It reads the header of the model and none of its weights.
//!
//!     cargo run --release --example kernel_sets -- MODEL

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The kernels need a Mac with Apple silicon".into())
}
