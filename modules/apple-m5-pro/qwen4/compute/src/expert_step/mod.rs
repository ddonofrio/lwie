//! The expert step of a block: routing on the device, the wait for a missing
//! expert, and the two passes. `../expert_step.metal` explains the dispatches.

pub mod ahead;
pub mod shared;

pub use ahead::{Planner, ReadAhead, Source, Trace};
pub use shared::{Guess, Guesses};

/// The kernels. They follow the sources of the expert store and of the expert pass.
pub const SOURCE: &str = include_str!("../expert_step.metal");

/// How a pass gets an expert that is not in the store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mechanism {
    /// The kernel waits on a memory cell while the host reads the expert. A
    /// block that misses nothing never waits for the host.
    Spin,
    /// The device tells the host after each route, computes the resident experts
    /// meanwhile, and runs the missing ones in a command that the host commits.
    HostStep,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod probe;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use device::pairs;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Chain, Chaining, Conversion, ExpertStep, Finished, Form, Matrices, Operands, Options, Output, Pass, Sharing};
