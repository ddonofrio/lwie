//! Times passes of 1 to 16 rows on the real model.
//!
//!     cargo run --release --example verify_pass -- MODEL rows SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL forms SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL bf16 SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL parts SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL tails SEQUENCES [--line 0] [--from 800] [--passes 64]
//!         [--rows 1,2,4,8] [--arms NAMES]
//!     cargo run --release --example verify_pass -- MODEL experts SEQUENCES [--line 0] [--from 800] [--passes 64] [--rows 1,2,4,8]
//!
//! MODEL is the first file of the model, and SEQUENCES has a line of token IDs for
//! each text. `rows` times every size upward and then downward, and fits a line.
//! `forms` times the ways to run a pass, `parts` each part of it at some sizes,
//! `bf16` the rows of the dense products in both forms, and `tails` the dispatches
//! that overlap. `--arms` picks some forms of `../plain_step/forms.rs`, with commas between.
//! `experts` times the forms of the expert products in the same way.
//! `../../DEVELOPMENT.md` explains them.

#[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
mod trees;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod bf16;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "../plain_step/forms.rs"]
mod forms;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod tails;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod time;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    time::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The engine needs a Mac with Apple silicon".into())
}
