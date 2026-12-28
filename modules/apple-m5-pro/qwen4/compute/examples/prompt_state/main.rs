//! Times the recurrent state of a prompt chunk: the inputs, the blocks, the scan and the
//! outputs of every recurrent block in turn, over made rows. With the library of
//! Splash's build it runs Splash's kernels over the same rows. Needs the Mac mini, idle,
//! with Splash and `lwied` stopped.
//!
//!     cargo run --release --example prompt_state -- [--splash SPLASH/src/build/splash.metallib] [options]
//!
//! | Option | Meaning | Default |
//! | --- | --- | --- |
//! | `--forms sums,blocks` | `rows`, `sums`, `pairs`, `blocks`, `rounded`, `joined`, and `splash` with its library | `sums,blocks,rounded`, and `splash` with its library |
//! | `--rows 2048` | Rows of the chunk, a multiple of 16 | 2048 |
//! | `--blocks 30` | Recurrent blocks, each with a state of its own | 30 |
//! | `--rounds 8` | Rounds. The order of the forms turns around each time | 8 |
//!
//! `rounded` takes choices behind its name, as in `rounded-fast-first`: `-fast` for fast math,
//! `-first` for a first product that writes, `-1` to `-8` for the SIMD groups of a
//! threadgroup that scans, and `-stale` for a scan that never sets its scales anew.
//!
//! `joined-values`, `joined-lines` and `joined-held` are `joined` with the values, what the
//! rows read, or both in threadgroup memory. They have to give the bits of `joined`.
//!
//! The first table has the whole chain in one command, and the second one each stage in
//! commands of its own. The columns are the median, least and most milliseconds of the
//! device, and the median for two chunks of 30 blocks, as in a prompt of 4,096 tokens.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod splash;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The recurrent state of a prompt needs a Mac with Apple silicon".into())
}
