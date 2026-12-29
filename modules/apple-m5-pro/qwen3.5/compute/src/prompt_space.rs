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
        self.0
            .iter()
            .find(|p| {
                p.from.buffer == slice.buffer
                    && (p.from.byte_offset..p.from.byte_offset + p.len).contains(&slice.byte_offset)
            })
            .map_or(slice, |p| Slice {
                byte_offset: p.to.byte_offset + slice.byte_offset - p.from.byte_offset,
                ..p.to
            })
    }

    /// Give each piece of `lengths`, which follow each other from `from`, the
    /// first end with room, the longest first. The rest go one after another
    /// into the buffer `spill`. Returns the bytes that buffer needs.
    pub fn seat(
        &mut self,
        ends: &mut [End],
        from: Slice,
        lengths: &[usize],
        spill: usize,
    ) -> usize {
        let mut at = from.byte_offset;
        let mut pieces: Vec<_> = lengths
            .iter()
            .map(|&len| {
                let from = Slice {
                    byte_offset: at,
                    ..from
                };
                at += len;
                (from, len)
            })
            .collect();
        pieces.sort_by_key(|&(_, len)| std::cmp::Reverse(len));
        let mut spilled = 0;
        for (from, len) in pieces {
            let to = ends
                .iter_mut()
                .find_map(|end| {
                    let start = end.at.byte_offset.next_multiple_of(ALIGNMENT);
                    let used = start - end.at.byte_offset + len;
                    if used > end.len {
                        return None;
                    }
                    *end = End {
                        at: Slice {
                            byte_offset: start + len,
                            ..end.at
                        },
                        len: end.len - used,
                    };
                    Some(Slice {
                        byte_offset: start,
                        ..end.at
                    })
                })
                .unwrap_or_else(|| {
                    let at = spilled;
                    spilled += len.next_multiple_of(ALIGNMENT);
                    Slice {
                        buffer: spill,
                        byte_offset: at,
                    }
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
    layers
        .iter()
        .filter_map(|layer| match *layer {
            Persistent::Attention { key, value } => Some([key, value]),
            Persistent::Recurrent { .. } => None,
        })
        .flatten()
        .map(|range| {
            let used = range.byte_len / capacity * first;
            End {
                at: Slice {
                    byte_offset: range.start.byte_offset + used,
                    ..range.start
                },
                len: range.byte_len - used,
            }
        })
        .collect()
}

/// Bytes outside the caches that a stretch of a long prompt may take.
#[cfg(feature = "prefill-fp16")]
const SPILL_BYTES: usize = 64 << 20;

/// How a prompt runs whose work space no longer fits after its end: as
/// stretches, each with the work space after its own last position, where the
/// caches still have room. The first one has the blocks of any other prompt.
/// The later ones have narrower blocks and tensors in parts, and each is as
/// long as one expansion of the weights and the room allow. Nothing for a
/// prompt that runs whole: one that fits, or a context whose room ends before
/// half of the prompt.
///
/// `plan` is the prompt's, `origin` its first position and `most` the blocks
/// of full width that share an expansion.
#[cfg(feature = "prefill-fp16")]
pub(crate) fn stretches(
    layers: &[Persistent],
    capacity: usize,
    origin: usize,
    prompt: usize,
    most: usize,
    plan: &crate::prefill::Plan,
) -> Vec<crate::prefill::Stretch> {
    use crate::prefill::{Stretch, HALF_FULL_WIDTH};
    if prompt <= HALF_FULL_WIDTH || most == 0 {
        return Vec::new();
    }
    let mut trial = plan.trial();
    let mut fits = |from: usize, stretch: Stretch| {
        trial.set_stretch(Some(stretch), stretch.width);
        spilled(layers, capacity, origin + stretch.end, from, prompt, &trial) <= SPILL_BYTES
    };
    let whole = |end| Stretch {
        end,
        width: HALF_FULL_WIDTH,
        count: most,
        cut: false,
    };
    if fits(0, whole(prompt)) {
        return Vec::new();
    }
    let first = (1..=(prompt - 1) / HALF_FULL_WIDTH)
        .rev()
        .map(|blocks| whole(blocks * HALF_FULL_WIDTH))
        .find(|&stretch| fits(0, stretch));
    let Some(first) = first.filter(|first| first.end >= prompt / 2) else {
        return Vec::new();
    };
    let mut list = vec![first];
    let mut from = first.end;
    while from < prompt {
        // Blocks start on a multiple of their width.
        let widths = [HALF_FULL_WIDTH / 2, HALF_FULL_WIDTH / 4]
            .into_iter()
            .filter(|width| from % width == 0);
        let next = widths
            .filter_map(|width| {
                (1..=most * HALF_FULL_WIDTH / width)
                    .rev()
                    .map(|count| Stretch {
                        end: (from + width * count).min(prompt),
                        width,
                        count,
                        cut: true,
                    })
                    .find(|&stretch| fits(from, stretch))
            })
            .max_by_key(|stretch| (stretch.end, stretch.width));
        // The last slots of a context have no room. One narrow block at a time takes least.
        let next = next.unwrap_or(Stretch {
            end: prompt,
            width: HALF_FULL_WIDTH / 4,
            count: 1,
            cut: true,
        });
        from = next.end;
        list.push(next);
    }
    list
}

/// Bytes outside the caches of a prompt that runs as `plan` says from its
/// position `from`, with the work space after position `end`.
#[cfg(feature = "prefill-fp16")]
fn spilled(
    layers: &[Persistent],
    capacity: usize,
    end: usize,
    from: usize,
    prompt: usize,
    plan: &crate::prefill::Plan,
) -> usize {
    let mut ends = ends(layers, capacity, end);
    let mut places = Places::default();
    let mut seat = |pieces: &[usize]| {
        places.seat(
            &mut ends,
            Slice {
                buffer: 0,
                byte_offset: 0,
            },
            pieces,
            0,
        )
    };
    let mut bytes = seat(&plan.pieces(prompt, true));
    for pieces in crate::native_model::staging_pieces(Some(plan)) {
        bytes += seat(&pieces);
    }
    let count = plan.stretch.map_or(1, |stretch| stretch.count);
    let layout = if count > 1 {
        plan.shared_layout(from, prompt, count, false)
    } else {
        None
    };
    if let Some(layout) = layout {
        bytes += seat(&plan.shared_pieces(prompt, &layout));
    }
    bytes
}

#[cfg(all(test, feature = "prefill-fp16", feature = "prefill-hybrid"))]
mod tests {
    use super::*;
    use crate::{
        attention_inputs::KV_SLOT_BYTES,
        decode_workspace::DecodeWorkspace,
        prefill::{auto_shared_blocks, auto_width, Plan, Stretch},
    };

    const MIB: usize = 1 << 20;

    /// The pieces of a prompt as the engine seats them, and what it spills.
    fn prompt(workspace: &DecodeWorkspace, prompt: usize, count: usize) -> (Places, [usize; 3]) {
        let mut ends = ends(workspace.persistent(), workspace.capacity(), prompt);
        let mut plan = Plan::new(90, true);
        if prompt >= crate::prefill::MIN_WIDE_HYBRID_PROMPT {
            plan = plan.with_wide_hybrid(auto_width(prompt, true));
        }
        let mut places = Places::default();
        let arena = places.seat(
            &mut ends,
            Slice {
                buffer: 90,
                byte_offset: 0,
            },
            &plan.pieces(prompt, true),
            90,
        );
        let staging = places.seat(
            &mut ends,
            Slice {
                buffer: 91,
                byte_offset: 0,
            },
            &[96 * MIB],
            91,
        );
        let shared = plan
            .shared_layout(0, prompt, count, false)
            .map_or(0, |layout| {
                places.seat(
                    &mut ends,
                    Slice {
                        buffer: 93,
                        byte_offset: 0,
                    },
                    &plan.shared_pieces(prompt, &layout),
                    93,
                )
            });
        (places, [arena, staging, shared])
    }

    #[test]
    fn pieces_share_no_byte_with_each_other_or_with_the_prompt() {
        for capacity in [4_096, 12_288, 32_768, 131_072] {
            let workspace = DecodeWorkspace::new(capacity, 8 << 30).unwrap();
            for tokens in [300, 1_100, 3_000, 10_000, 50_000, 81_900, 110_000, 131_072] {
                if tokens > capacity {
                    continue;
                }
                for count in [1, 3, 4, 8] {
                    let (places, _) = prompt(&workspace, tokens, count);
                    let mut ranges: Vec<_> = places
                        .0
                        .iter()
                        .map(|p| (p.to.buffer, p.to.byte_offset, p.len))
                        .collect();
                    ranges.extend(
                        workspace
                            .persistent()
                            .iter()
                            .filter_map(|l| match *l {
                                Persistent::Attention { key, value } => Some([key, value]),
                                _ => None,
                            })
                            .flatten()
                            .map(|r| (r.start.buffer, r.start.byte_offset, tokens * KV_SLOT_BYTES)),
                    );
                    ranges.sort_unstable();
                    assert!(
                        ranges
                            .windows(2)
                            .all(|w| w[0].0 != w[1].0 || w[0].1 + w[0].2 <= w[1].1),
                        "{capacity} {tokens}"
                    );
                    // Every place that isn't a spill lies in a cache.
                    for p in places.0.iter().filter(|p| p.to.buffer < 90) {
                        assert!(workspace.persistent().iter().any(
                            |l| matches!(*l, Persistent::Attention { key, value }
                            if [key, value].iter().any(|r| r.start.buffer == p.to.buffer
                                && r.start.byte_offset <= p.to.byte_offset
                                && p.to.byte_offset + p.len <= r.start.byte_offset + r.byte_len))
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn long_contexts_hold_the_whole_work_space() {
        let workspace = DecodeWorkspace::new(131_072, 8 << 30).unwrap();
        for tokens in [300, 10_000, 50_000, 81_000] {
            assert_eq!(
                prompt(&workspace, tokens, auto_shared_blocks(tokens, false)).1,
                [0; 3],
                "{tokens}"
            );
            assert_eq!(prompt(&workspace, tokens, 8).1, [0; 3], "{tokens}");
        }
        // Past 81,920 tokens the pieces of 96 MiB leave the caches.
        assert_eq!(
            prompt(&workspace, 90_000, 8).1,
            [192 * MIB, 96 * MIB, 192 * MIB]
        );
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

    /// The stretches of a prompt with the workspace's own room, and what each spills.
    fn in_stretches(
        workspace: &DecodeWorkspace,
        prompt: usize,
        most: usize,
    ) -> Vec<(Stretch, usize)> {
        let mut plan = Plan::new(90, true).with_wide_hybrid(auto_width(prompt, true));
        let (layers, capacity) = (workspace.persistent(), workspace.capacity());
        let mut from = 0;
        stretches(layers, capacity, 0, prompt, most, &plan)
            .into_iter()
            .map(|stretch| {
                plan.set_stretch(Some(stretch), stretch.width);
                let bytes = spilled(layers, capacity, stretch.end, from, prompt, &plan);
                from = stretch.end;
                (stretch, bytes)
            })
            .collect()
    }

    #[test]
    fn long_prompts_run_in_stretches_with_little_beside_the_caches() {
        let workspace = DecodeWorkspace::new(131_072, 8 << 30).unwrap();
        for tokens in [2_049, 10_000, 50_000, 81_000] {
            assert!(
                in_stretches(&workspace, tokens, auto_shared_blocks(tokens, false)).is_empty(),
                "{tokens}"
            );
        }
        for tokens in [
            82_000, 90_001, 97_452, 110_000, 120_000, 124_000, 131_000, 131_072,
        ] {
            for most in [1, 6, 8] {
                let list = in_stretches(&workspace, tokens, most);
                // The first blocks are those of a prompt that runs whole.
                assert!(list[0].0.end >= 79_872 && list[0].0.width == 2_048 && !list[0].0.cut);
                assert_eq!(list.last().unwrap().0.end, tokens);
                for pair in list.windows(2) {
                    assert!(pair[0].0.end < pair[1].0.end && pair[0].0.end % pair[1].0.width == 0);
                }
                assert!(list.iter().all(
                    |&(s, bytes)| bytes <= SPILL_BYTES || (s.count == 1 && bytes <= 192 * MIB)
                ));
                assert!(tokens > 110_000 || list.iter().all(|&(_, bytes)| bytes <= SPILL_BYTES));
            }
        }
        let mut off_grid = 0;
        for capacity in [65_536, 100_000, 131_072, 262_144] {
            let workspace = DecodeWorkspace::new(capacity, 16 << 30).unwrap();
            for tokens in (capacity / 8..=capacity)
                .step_by(capacity / 64 + 7)
                .chain([capacity])
            {
                for most in 1..=8 {
                    let list = in_stretches(&workspace, tokens, most);
                    assert!(list.last().is_none_or(|last| last.0.end == tokens));
                    for pair in list.windows(2) {
                        let (from, next) = (pair[0].0.end, pair[1].0);
                        assert!(
                            from < next.end && from % next.width == 0,
                            "{capacity} {tokens} {most} {list:?}"
                        );
                        off_grid += usize::from(from % 1_024 != 0);
                    }
                }
            }
        }
        // Some stretches do start where a block of 1,024 may not.
        assert!(off_grid > 0);
        // Half of the prompt has no room, so it runs whole.
        let workspace = DecodeWorkspace::new(65_536, 8 << 30).unwrap();
        assert!(in_stretches(&workspace, 60_000, 4).is_empty());
        let workspace = DecodeWorkspace::new(32_768, 8 << 30).unwrap();
        assert!(in_stretches(&workspace, 10_000, 4).is_empty());
    }

    #[test]
    fn a_slice_keeps_its_distance_to_the_start_of_its_piece() {
        let mut places = Places::default();
        let mut ends = [End {
            at: Slice {
                buffer: 1,
                byte_offset: 100,
            },
            len: 60_000,
        }];
        let spilled = places.seat(
            &mut ends,
            Slice {
                buffer: 7,
                byte_offset: 0,
            },
            &[1_000, 40_000, 30_000],
            7,
        );
        assert_eq!(spilled, 49_152);
        assert_eq!(
            places.resolve(Slice {
                buffer: 7,
                byte_offset: 1_010
            }),
            Slice {
                buffer: 1,
                byte_offset: 16_394
            }
        );
        assert_eq!(
            places.resolve(Slice {
                buffer: 7,
                byte_offset: 41_005
            }),
            Slice {
                buffer: 7,
                byte_offset: 5
            }
        );
        let other = Slice {
            buffer: 2,
            byte_offset: 1_010,
        };
        assert_eq!(places.resolve(other), other);
    }
}
