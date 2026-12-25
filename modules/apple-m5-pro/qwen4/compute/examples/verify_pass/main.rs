//! Times passes of 1 to 16 rows on the real model.
//!
//!     cargo run --release --example verify_pass -- MODEL rows SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL forms SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL bf16 SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL parts SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL mixes SEQUENCES [--line 0] [--from 800] [--passes 64] [--rounds 4] [--least 1]
//!     cargo run --release --example verify_pass -- MODEL between SEQUENCES [--line 0] [--from 800] [--passes 64]
//!     cargo run --release --example verify_pass -- MODEL early-route SEQUENCES [--line 0] [--from 800] [--passes 64] [--rows 3,4] [--repeat 50]
//!     cargo run --release --example verify_pass -- MODEL short-mixes SEQUENCES [--line 0] [--from 800] [--passes 64] [--rows 1,2,4,8,16]
//!     cargo run --release --example verify_pass -- MODEL short SEQUENCES [--line 0] [--from 800] [--passes 64] [--rows 1,2,4,8,16]
//!     cargo run --release --example verify_pass -- MODEL experts SEQUENCES [--line 0] [--from 800] [--passes 64] [--rows 1,2,4,8,16]
//!     cargo run --release --example verify_pass -- MODEL kernels SEQUENCES [--line 0] [--from 800] [--passes 64]
//!
//! MODEL is the first file of the model, and SEQUENCES has a line of token IDs for
//! each text. `rows` times every size upward and then downward, and fits a line.
//! `forms` times the ways to run a pass, `parts` each part of it at some sizes, and
//! `bf16` the rows of the dense products in both forms. `between` compares the kernels
//! with and without the sizes between the powers of two.
//! `experts` runs each pass once with every form of the expert products, `short-mixes`
//! with the mixes in short code and in the longer code before it, and `short` with the
//! recurrent step in short code. `mixes` times other mixes, and `kernels` runs finished
//! passes again in other orders, to tell what a change of kernel costs.
//! `early-route` compares the bits of the early route with the usual one over many passes.
//! `../../DEVELOPMENT.md` explains them.

#[cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]
mod trees;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod bf16;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod compare;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod early_route;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod experts;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod short_mixes;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod kernels;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod short;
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
