//! Holds all the memory that the plan names, and records what the system says about it.
//!
//!     cargo run --release --example hold_memory -- <first model file> [options]
//!
//! | Option | Meaning | Default |
//! | --- | --- | --- |
//! | `--context N` | Tokens whose keys and values are held | 0 |
//! | `--slots N` | Expert slots | Those of the plan at that context |
//! | `--image-reserve N` | Bytes left for the image model | Those of the plan |
//! | `--seconds N` | Length of the hold | 600 |
//! | `--engine 0` | Write the slots from the processor, in place of the engine's own store | The engine's store |
//! | `--pages 1` | Read whole pages, which leave no copy in the file cache | Off |
//! | `--step N` | Buffers of 32 slots that the device reads before the next are allocated | All at once |
//! | `--free N` | Megabytes that have to be free, at normal pressure, for the fill to go on | No pause |
//! | `--forget 1` | Take the model out of the file cache first | Off |
//! | `--warm N` | Megabytes of the first file put into the file cache first, after `--forget` | 0 |
//!
//! `--pages`, `--step` and `--free` need `--engine 0`. During the
//! fill, ten lines a second say where the memory of the process and of the
//! system is. The hold prints the same beside the times of each read.
//!
//! The store takes expert bytes of the file, and the device reads all of it once
//! a second. The table goes to the standard output, one line a second. The
//! command stops with an error when swap grows or the footprint passes the plan.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod hold;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod cache;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    hold::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("This measurement needs a Mac with Apple silicon".into())
}
