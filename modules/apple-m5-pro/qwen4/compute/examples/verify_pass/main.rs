//! Times passes of 1 to 16 rows on the real model.
//!
//!     cargo run --release --example verify_pass -- MODEL rows SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL forms SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL bf16 SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL ahead SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL parts SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL mixes SEQUENCES [--line 0] [--from 800] [--passes 64] [--rounds 4]
//!     cargo run --release --example verify_pass -- MODEL kernels SEQUENCES [--line 0] [--from 800] [--passes 64]
//!
//! MODEL is the first file of the model, and SEQUENCES has a line of token IDs for
//! each text. `rows` times every size upward and then downward, and fits a line.
//! `forms` times the ways to run a pass, `parts` each part of it at some sizes, and
//! `bf16` the rows of the dense products in both forms. `ahead` reads weights beside the
//! small kernels, at one place of the pass after another. `kernels` runs finished passes
//! again in other orders, and with other kernels, to tell what a change of kernel costs.
//! `../../DEVELOPMENT.md` explains them.

#[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
mod trees;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod ahead;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod bf16;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod kernels;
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
