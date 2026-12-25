//! Counts that let the route of the experts start beside the mix that writes its rows.
//!
//! `../../tails.md` explains why only this dispatch does. [The source](signals.metal)
//! has the functions of the kernels.

use crate::metal::{Buffer, Device, View};
use std::io;
use std::sync::atomic::Ordering;

/// The functions that kernels which count or wait start with.
pub const SOURCE: &str = include_str!("signals.metal");
/// Columns that share a count.
pub const COUNTED: usize = 128;

/// `Counts` of the source.
#[derive(Debug)]
pub struct Signals {
    words: Buffer,
}

impl Signals {
    pub fn new(device: &Device) -> io::Result<Self> {
        Ok(Self { words: device.buffer(17 * size_of::<u32>())? })
    }

    pub fn view(&self) -> View {
        self.words.whole()
    }

    /// What each count reaches once `mixes` mixes of a pass have ended.
    pub fn wanted(mixes: usize) -> u32 {
        (mixes * COUNTED) as u32
    }

    /// Starts the counts of a pass. No command may use them.
    pub fn reset(&self) {
        self.view().words().iter().for_each(|word| word.store(0, Ordering::Relaxed));
    }

    /// Whether a dispatch gave up its wait. The rows of the pass are then wrong.
    pub fn lost(&self) -> bool {
        self.view().words()[0].load(Ordering::Acquire) != 0
    }
}
