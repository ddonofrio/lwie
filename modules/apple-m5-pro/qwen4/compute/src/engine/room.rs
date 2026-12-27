//! What the expert store and the keys and values take from each other.
//!
//! The plan gives both one amount of memory. The texts of an engine count the
//! extents that they hold, and the store gets what is left. This part runs on
//! every machine.

use super::pass::unsupported;
use crate::expert_store::CHUNK;
use crate::memory::{Plan, EXTENT_TOKENS};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// The account of all the texts of an engine.
#[derive(Debug)]
pub struct Room {
    plan: Plan,
    /// Extents that the texts hold.
    held: Arc<AtomicU64>,
}

/// The extents of one text. They go back when it is dropped.
#[derive(Debug)]
pub struct Share {
    held: Arc<AtomicU64>,
    extents: u64,
}

impl Room {
    pub fn new(plan: Plan) -> Self {
        Self { plan, held: Arc::default() }
    }

    pub fn share(&self) -> Share {
        Share { held: self.held.clone(), extents: 0 }
    }

    /// The slots that a store of `slots` should have before the text of `share`
    /// grows to `tokens` tokens. A text keeps the extents that it has.
    ///
    /// The store shrinks by whole chunks, so it can have up to a chunk less than
    /// the plan allows. It grows only by a chunk or more, or a store that has just
    /// shrunk would take a part of a chunk back.
    pub fn slots(&self, share: &Share, tokens: u64, slots: usize) -> io::Result<usize> {
        let held = self.held.load(Ordering::Relaxed) + share.more(tokens);
        let context = self.plan.limits.context;
        if held > context.div_ceil(EXTENT_TOKENS) {
            return Err(unsupported(format!("The texts in memory have room for {context} tokens together")));
        }
        let planned = self.plan.slots(held * EXTENT_TOKENS) as usize;
        Ok(if planned < slots || planned >= slots + CHUNK { planned } else { slots })
    }
}

impl Share {
    fn more(&self, tokens: u64) -> u64 {
        tokens.div_ceil(EXTENT_TOKENS).saturating_sub(self.extents)
    }

    /// Counts the extents of `tokens` tokens as held.
    pub fn take(&mut self, tokens: u64) {
        let more = self.more(tokens);
        self.held.fetch_add(more, Ordering::Relaxed);
        self.extents += more;
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        self.held.fetch_sub(self.extents, Ordering::Relaxed);
    }
}
