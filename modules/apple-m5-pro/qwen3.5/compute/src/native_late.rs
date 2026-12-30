//! The session's half of feeding the prediction head during a reply
//! ([`crate::mtp::LateTrigger`]). A prompt that runs without the head stops its
//! last layer at the K/V, so the hidden states that the head's cache needs do
//! not exist. Such a prompt keeps the residual that enters the last layer, a
//! copy of each block's rows, and the rest of the work waits until the head
//! needs it: the last layer from those rows over its cached K/V, then the
//! head's own catch-up. The trunk's state and caches are only read by it.
use std::{ffi::c_void, io, mem::size_of, ops::Range};

use super::{hybrid, lwie_metal_max_buffer, lwie_metal_shared_buffer, lwie_metal_working_set, mtp::MtpHead, object, NativeModel, OwnedMetal};
use crate::{prefill::HALF_FULL_WIDTH, qwen35::WIDTH};

/// The longest prompt that keeps its rows: 16 KiB a position, 256 MiB here.
/// Longer prompts run as if the head were never fed.
pub const LATE_FEED_MAX: usize = 16_384;
/// Working set that stays free beside the rows, for the prompt's own memory.
const FREE_BYTES: u64 = 1 << 30;

#[derive(Default)]
pub(super) struct Kept {
    on: bool,
    /// One FP32 row for each position, and the positions it has room for. It
    /// stays between requests: a new buffer costs the prompt that first writes it.
    buffer: Option<OwnedMetal>,
    room: usize,
    /// The prompt behind the rows; empty while they are not whole.
    ids: Vec<u32>,
    /// The end of the prompt's blocks. Later rows are final hidden states.
    pub(super) blocks_end: usize,
    /// The prompt that runs now keeps its rows.
    pub(super) keeping: bool,
}

impl Kept {
    pub(super) fn handle(&self) -> Option<*const c_void> { self.buffer.as_ref().map(|buffer| buffer.0) }

    /// Whether the rows are those of `prompt`.
    pub(super) fn holds(&self, prompt: &[u32]) -> bool { self.on && self.blocks_end != 0 && self.ids == prompt }
}

impl NativeModel {
    /// Let prompts keep what a head needs to be fed during the reply. Off in a
    /// new session. The memory of the rows stays until the session ends.
    pub fn set_late_feed(&mut self, on: bool) { self.late.on = on; }

    /// Before a prompt runs, `skip` of its IDs held already. It keeps its rows
    /// on the FP16 route from position zero in a session of one sequence, if
    /// they fit. A prompt in stretches keeps none: it has no room for a piece
    /// later. A prompt that keeps none leaves those of an earlier one alone.
    pub(super) fn start_keeping(&mut self, tokens: &[u32], skip: usize, fed: bool) {
        let len = tokens.len();
        self.late.keeping = false;
        if !self.late.on || fed || self.position != skip || self.bindings.workspace.sequences() != 1
            || !(self.prefill_enabled && self.hybrid_enabled && self.half_prefill)
            || !(hybrid::min_prompt(false)..=LATE_FEED_MAX).contains(&len)
            // The rows before `skip` have to be this prompt's.
            || skip > self.late.blocks_end || self.late.ids.get(..skip) != Some(&tokens[..skip])
        {
            return;
        }
        if self.late.room < len {
            // Room for the next turns of a conversation, which resume.
            let room = (len + len / 2).next_multiple_of(HALF_FULL_WIDTH).min(LATE_FEED_MAX);
            let bytes = room * WIDTH as usize * size_of::<f32>();
            // The rows of the positions before `skip` are in the old buffer.
            if skip != 0 { return; }
            (self.late.buffer, self.late.room, self.late.blocks_end) = (None, 0, 0);
            self.late.ids.clear();
            let recommended = unsafe { lwie_metal_working_set(self.device.0) };
            if bytes > unsafe { lwie_metal_max_buffer(self.device.0) }
                || (recommended != 0 && self.metal_allocated_bytes() + bytes as u64 + FREE_BYTES > recommended)
            {
                return;
            }
            // Without memory for the rows the prompt still runs.
            let Ok(buffer) = object(unsafe { lwie_metal_shared_buffer(self.device.0, bytes) }, "Couldn't allocate the rows of a prompt")
                else { return };
            (self.late.buffer, self.late.room) = (Some(buffer), room);
        }
        self.late.ids.clear();
        self.late.blocks_end = 0;
        self.late.keeping = true;
    }

    /// After that prompt ran, whole or not.
    pub(super) fn stop_keeping(&mut self, tokens: &[u32], whole: bool) {
        if !std::mem::take(&mut self.late.keeping) { return; }
        if whole { self.late.ids.extend_from_slice(tokens); } else { self.late.blocks_end = 0; }
    }

    /// Feed `head`, whose cache starts at position zero, the next piece of the
    /// prompt behind the rows, from its position `from`: one full block, or the
    /// shorter ones after the last of them. Returns the end of the piece.
    pub(super) fn feed_piece(&mut self, head: &MtpHead, from: usize) -> io::Result<usize> {
        if self.poisoned { return Err(io::Error::other("Reset the session after a failed Metal submission")); }
        let ids = std::mem::take(&mut self.late.ids);
        let result = self.run_piece(head, &ids, from);
        self.late.ids = ids;
        result
    }

    fn run_piece(&mut self, head: &MtpHead, ids: &[u32], from: usize) -> io::Result<usize> {
        let wide = self.blocked_wide_width(ids.len())?;
        self.plan_blocked_prefill(wide, false)?;
        let blocked = self.blocked_prefill.as_mut().ok_or_else(|| io::Error::other("No blocked prefill plan"))?;
        blocked.plan.one_tail = false;
        let piece = piece(from, blocked.plan.hybrid_width(ids.len()), self.late.blocks_end, ids.len());
        // The work space goes after the positions of the reply so far.
        let (places, ends) = self.seat_prompt(ids.len(), self.position, true)?;
        let mut dense = std::mem::take(&mut self.hybrid_dense);
        self.poisoned = true;
        let result = hybrid::execute(self, ids, ids.len(), &mut dense, Some(head), false, hybrid::Work::Late(piece.clone()),
            hybrid::Seats { places, ends });
        self.hybrid_dense = dense;
        result?;
        self.poisoned = false;
        Ok(piece.end)
    }
}

/// The full block at `from`, or everything to the end of the prompt after the
/// last of them.
fn piece(from: usize, width: usize, blocks_end: usize, prompt: usize) -> Range<usize> {
    from..if from + width <= blocks_end { from + width } else { prompt }
}
