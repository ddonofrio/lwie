//! Runs the DFlash2 draft on the device over recorded rows of the target.
//!
//!     cargo run --release --example draft -- record <first model file> <draft folder> <texts> <captures> <output> [arm]
//!     cargo run --release --example draft -- time <first model file> <draft folder> <texts> <captures>
//!
//! `texts` and `captures` are the folders of `benchmarks/fidelity.py`. `record`
//! writes the guesses of every start in the files of `benchmarks/dflash.py`, and
//! checks the odds of the device. An arm of `time` can take the place of the
//! default. `time` gives the time of a run for each choice
//! of the kernels, of each dispatch alone, and the memory that the draft holds.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The draft runs on a Mac with Apple silicon".into())
}
