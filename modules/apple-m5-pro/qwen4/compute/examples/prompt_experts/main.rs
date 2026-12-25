//! Times the routed experts of prompt chunks: the kernels of a block in the order of
//! the pass, over real experts and recorded routes. Needs the Mac mini, idle, with
//! Splash and `lwied` stopped.
//!
//!     cargo run --release --example prompt_experts -- <first model file> <record folder>... [options]
//!
//! | Option | Meaning | Default |
//! | --- | --- | --- |
//! | `--forms copied,pair-4` | Forms by name (`ExpertForm`), and the matrix units alone: `peak-16` and `peak-32` over BF16 rows, `peak8-16` and `peak8-32` over 8 bits, `few-32` in products of 8 rows and not of 16. `@wide` or `@broad` after the name of a form gives it a store in that `expert::Layout`. The first is the control | `copied,pair,peak-16` |
//! | `--splash` | The path of splash.metallib, for the form `splash`: its two products of the same routes, every expert resident, without sort, list and sum | none |
//! | `--rows 2048` | Rows of a chunk | 2048 |
//! | `--chunks 4` | Chunks of a group | 4 |
//! | `--blocks 3,20` | Blocks whose experts and routes run, one after another | `3,20` |
//! | `--absent 0,128` | Experts of a block that run from rooms, one case each | `0,128` |
//! | `--rounds 6` | Rounds. The order of the forms turns around each time | 6 |
//! | `--stages` | Also times each stage in commands of its own | off |

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The products of a prompt need a Mac with Apple silicon".into())
}
