//! Times the expert step of the 40 blocks as a chain, on recorded routes. Needs
//! the Mac mini, idle, with Splash and `lwied` stopped.
//!
//!     cargo run --release --example expert_step_time -- <first model file> <record folder>... [options]
//!
//! Options: `--prompts 125,90`, the prompt tokens of each sequence.
//! `--rows 1,2,4,8`, `--arms 0,11,12,4`, by place, (all if left out) and `--rounds 12` for the passes with every expert in
//! memory, whose store has `--resident-slots 3200`, twice. `--slots 6614,8866`, `--miss-rows 1,4` and `--tokens 240` for those
//! that miss experts, with `--keep 0,100` for one page read each so many microseconds; the first sequences fill the store and the last one is timed.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The expert step needs a Mac with Apple silicon".into())
}
