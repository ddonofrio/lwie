//! Where a prompt's work space lives. The K/V caches are wired whole for the
//! full context, and the slots after the prompt's end hold nothing that any
//! step reads before writing it. A prompt works there, so it adds no memory.
//!
//! The layouts keep their own buffers and offsets. Each range that a kernel
//! addresses as one is a piece, and the encoder turns a slice of a piece into
//! its place.

use crate::{decode_workspace::Persistent, metal::Slice};

/// Free slots left after a prompt: more than a padded block reaches.
const MARGIN: usize = 128;
/// The page size of Apple silicon. Pieces start on one.
const ALIGNMENT: usize = 16_384;

/// Unused bytes at the end of a cache.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct End {
    pub at: Slice,
    pub len: usize,
}

/// `len` bytes that the layouts call `from` and the GPU finds at `to`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Piece {
    from: Slice,
    len: usize,
    to: Slice,
}

/// The places of a prompt's pieces.
#[derive(Clone, Debug, Default)]
pub(crate) struct Places(Vec<Piece>);

impl Places {
    /// The place of `slice`, or `slice` itself when it is in no piece.
    pub fn resolve(&self, slice: Slice) -> Slice {
        self.0.iter().find(|p| p.from.buffer == slice.buffer
            && (p.from.byte_offset..p.from.byte_offset + p.len).contains(&slice.byte_offset))
            .map_or(slice, |p| Slice { byte_offset: p.to.byte_offset + slice.byte_offset - p.from.byte_offset, ..p.to })
    }

    /// Give each piece of `lengths`, which follow each other from `from`, the
    /// first end with room, the longest first. The rest go one after another
    /// into the buffer `spill`. Returns the bytes that buffer needs.
    pub fn seat(&mut self, ends: &mut [End], from: Slice, lengths: &[usize], spill: usize) -> usize {
        let mut at = from.byte_offset;
        let mut pieces: Vec<_> = lengths.iter().map(|&len| {
            let from = Slice { byte_offset: at, ..from };
            at += len;
            (from, len)
        }).collect();
        pieces.sort_by_key(|&(_, len)| std::cmp::Reverse(len));
        let mut spilled = 0;
        for (from, len) in pieces {
            let to = ends.iter_mut().find_map(|end| {
                let start = end.at.byte_offset.next_multiple_of(ALIGNMENT);
                let used = start - end.at.byte_offset + len;
                if used > end.len { return None; }
                *end = End { at: Slice { byte_offset: start + len, ..end.at }, len: end.len - used };
                Some(Slice { byte_offset: start, ..end.at })
            }).unwrap_or_else(|| {
                let at = spilled;
                spilled += len.next_multiple_of(ALIGNMENT);
                Slice { buffer: spill, byte_offset: at }
            });
            self.0.push(Piece { from, len, to });
        }
        spilled
    }
}

/// The ends of one sequence's caches of `capacity` slots after a prompt that
/// ends at position `end`.
pub(crate) fn ends(layers: &[Persistent], capacity: usize, end: usize) -> Vec<End> {
    let first = (end + MARGIN).min(capacity);
    layers.iter().filter_map(|layer| match *layer {
        Persistent::Attention { key, value } => Some([key, value]),
        Persistent::Recurrent { .. } => None,
    }).flatten().map(|range| {
        let used = range.byte_len / capacity * first;
        End { at: Slice { byte_offset: range.start.byte_offset + used, ..range.start }, len: range.byte_len - used }
    }).collect()
}

#[cfg(all(test, feature = "prefill-fp16", feature = "prefill-hybrid"))]
mod tests {
    use super::*;
    use crate::{decode_workspace::DecodeWorkspace, attention_inputs::KV_SLOT_BYTES, prefill::{auto_shared_blocks, auto_width, Plan}};

    const MIB: usize = 1 << 20;

    /// The pieces of a prompt as the engine seats them, and what it spills.
    fn prompt(workspace: &DecodeWorkspace, prompt: usize, count: usize) -> (Places, [usize; 3]) {
        let mut ends = ends(workspace.persistent(), workspace.capacity(), prompt);
        let mut plan = Plan::new(90, true);
        if prompt >= crate::prefill::MIN_WIDE_HYBRID_PROMPT { plan = plan.with_wide_hybrid(auto_width(prompt, true)); }
        let mut places = Places::default();
        let arena = places.seat(&mut ends, Slice { buffer: 90, byte_offset: 0 }, &plan.pieces(prompt, true), 90);
        let staging = places.seat(&mut ends, Slice { buffer: 91, byte_offset: 0 }, &[96 * MIB], 91);
        let shared = plan.shared_layout(0, prompt, count, false).map_or(0, |layout|
            places.seat(&mut ends, Slice { buffer: 93, byte_offset: 0 }, &plan.shared_pieces(prompt, &layout), 93));
        (places, [arena, staging, shared])
    }

    #[test]
    fn pieces_share_no_byte_with_each_other_or_with_the_prompt() {
        for capacity in [4_096, 12_288, 32_768, 131_072] {
            let workspace = DecodeWorkspace::new(capacity, 8 << 30).unwrap();
            for tokens in [300, 1_100, 3_000, 10_000, 50_000, 81_900, 110_000, 131_072] {
                if tokens > capacity { continue; }
                for count in [1, 3, 4, 8] {
                    let (places, _) = prompt(&workspace, tokens, count);
                    let mut ranges: Vec<_> = places.0.iter().map(|p| (p.to.buffer, p.to.byte_offset, p.len)).collect();
                    ranges.extend(workspace.persistent().iter().filter_map(|l| match *l {
                        Persistent::Attention { key, value } => Some([key, value]),
                        _ => None,
                    }).flatten().map(|r| (r.start.buffer, r.start.byte_offset, tokens * KV_SLOT_BYTES)));
                    ranges.sort_unstable();
                    assert!(ranges.windows(2).all(|w| w[0].0 != w[1].0 || w[0].1 + w[0].2 <= w[1].1), "{capacity} {tokens}");
                    // Every place that isn't a spill lies in a cache.
                    for p in places.0.iter().filter(|p| p.to.buffer < 90) {
                        assert!(workspace.persistent().iter().any(|l| matches!(*l, Persistent::Attention { key, value }
                            if [key, value].iter().any(|r| r.start.buffer == p.to.buffer
                                && r.start.byte_offset <= p.to.byte_offset
                                && p.to.byte_offset + p.len <= r.start.byte_offset + r.byte_len))));
                    }
                }
            }
        }
    }

    #[test]
    fn long_contexts_hold_the_whole_work_space() {
        let workspace = DecodeWorkspace::new(131_072, 8 << 30).unwrap();
        for tokens in [300, 10_000, 50_000, 81_000] {
            assert_eq!(prompt(&workspace, tokens, auto_shared_blocks(tokens, false)).1, [0; 3], "{tokens}");
            assert_eq!(prompt(&workspace, tokens, 8).1, [0; 3], "{tokens}");
        }
        // Past 81,920 tokens the pieces of 96 MiB leave the caches.
        assert_eq!(prompt(&workspace, 90_000, 8).1, [192 * MIB, 96 * MIB, 192 * MIB]);
        // In a shorter context only the large ones leave.
        let workspace = DecodeWorkspace::new(32_768, 8 << 30).unwrap();
        let (places, spilled) = prompt(&workspace, 10_000, 4);
        assert!(places.0.iter().any(|p| p.to.buffer < 90));
        assert!(spilled.iter().all(|&n| n > 0) && spilled[0] < 339 * MIB);
        // Without room everything is where it was: one buffer of the same size.
        let workspace = DecodeWorkspace::new(12_288, 8 << 30).unwrap();
        let (places, spilled) = prompt(&workspace, 10_000, 4);
        assert_eq!(spilled[0], 339 * MIB);
        assert!(places.0.iter().all(|p| p.to.buffer >= 90));
    }

    #[test]
    fn a_slice_keeps_its_distance_to_the_start_of_its_piece() {
        let mut places = Places::default();
        let mut ends = [End { at: Slice { buffer: 1, byte_offset: 100 }, len: 60_000 }];
        let spilled = places.seat(&mut ends, Slice { buffer: 7, byte_offset: 0 }, &[1_000, 40_000, 30_000], 7);
        assert_eq!(spilled, 49_152);
        assert_eq!(places.resolve(Slice { buffer: 7, byte_offset: 1_010 }), Slice { buffer: 1, byte_offset: 16_394 });
        assert_eq!(places.resolve(Slice { buffer: 7, byte_offset: 41_005 }), Slice { buffer: 7, byte_offset: 5 });
        let other = Slice { buffer: 2, byte_offset: 1_010 };
        assert_eq!(places.resolve(other), other);
    }
}
