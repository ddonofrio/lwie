//! The slots that hold routed experts, which expert each one has, and the reads
//! that bring a missing one from the SSD.
//!
//! [`Residency`] keeps the account and [`ExpertFiles`] reads. Both run on any
//! machine. `Slots` joins them with device memory on Apple silicon.
//!
//! An expert's key is `block * EXPERTS + expert`, as in [`crate::routing`].

mod ahead;
mod awake;
mod files;
mod replacement;
mod residency;
mod uses;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod slots;

/// Slots that share a buffer. The last chunk can have fewer.
pub const CHUNK: usize = 32;

pub use ahead::{Ahead, AheadCounters, Answer};
pub use awake::{Held, KeepAwake};
pub use files::{Arrived, Closed, Ended, ExpertFiles, Gate, Guessed, Place, Reading, PAGE, STAGE_BYTES};
pub use replacement::{Recent, Replacement};
pub use residency::{first_fill, Admission, Counters, Move, Placed, Release, Residency, ABSENT};
pub use uses::{model_mark, ReplyUses, SavedUses, UsesAtStart, UsesFile};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use slots::{Filled, Growth, Served, Slots, GUESS_ROOMS, GUESS_SLOTS, SLOTS_SOURCE, STAGED};
