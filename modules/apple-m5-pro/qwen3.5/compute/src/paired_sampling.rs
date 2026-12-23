//! Optional fifth-bit screen for the ordinary, penalty-free paired sampler.
//! Original vocabulary planes supply every score that can reach the sampler.
use std::{
    arch::{aarch64::*, asm},
    io, slice,
};

use super::{
    lwie_metal_buffer_range, lwie_metal_is_m5_pro, lwie_metal_max_buffer,
    lwie_metal_prepare_weights, lwie_metal_shared_buffer, lwie_metal_working_set, NativeModel,
};
use crate::{
    metal::{Encoder, Kernel, Slice},
    model_bindings::Bindings,
    native_encoder::{OwnedMetal, Pipelines},
    qwen35::{VOCABULARY, WIDTH},
    sample::Params,
    speculate::{Scratch, PAIR_HIGH_THREADS},
    vocab_prune::{TILES, TILE_CANDIDATE_BYTES},
};

const ROWS: usize = VOCABULARY as usize;
const BLOCKS: usize = WIDTH as usize / 32;
const HIGH_BYTES: usize = ROWS * BLOCKS * 18;
const HEAD_BYTES: usize = ROWS * BLOCKS * 34;
const FIFTH_BYTES: usize = ROWS * BLOCKS * 4;
const SIDE_BYTES: usize = FIFTH_BYTES + ROWS * 4;
const SEEDS: u32 = 20;
const _: () = assert!(ROWS == 248_320 && BLOCKS == 128);

pub(crate) const ENTRIES: [(Kernel, &str, u32); 4] = [
    (
        Kernel::PairSampleHigh,
        "lwie_pair_sample_high",
        PAIR_HIGH_THREADS,
    ),
    (Kernel::PairSampleSeeds, "lwie_pair_sample_seeds", 128),
    (Kernel::PairSampleCutoff, "lwie_pair_sample_cutoff", 32),
    (Kernel::PairSampleExact, "lwie_pair_sample_exact", 128),
];

pub(super) struct Side {
    // Drop the queue's residency lease before the allocation itself.
    _residency: OwnedMetal,
    _buffer: OwnedMetal,
    pub(super) binding: Slice,
}

pub(super) fn eligible(params: Option<Params>) -> bool {
    params.is_some_and(|p| p == Params::recommended(p.seed))
}

impl NativeModel {
    /// Prepare an optional exact vocabulary screen for the recommended paired
    /// sampler on Apple M5 Pro. Call after setting sampling and enabling the
    /// paired arena, before reporting ready or creating prompt plans.
    ///
    /// Returns true only if the optional preparation is available. If false,
    /// the pair continues with ordinary full vocabulary scoring. Other
    /// sampling policies and single or speculative steps always use their
    /// established selection paths.
    pub fn prepare_paired_sampling(&mut self) -> bool {
        if !self.pair_options.five_bit_vocabulary
            || !eligible(self.sampling())
            || self.sequences() != 2
            || self.speculation.is_none()
            || self.bindings.vocab_prune.is_none()
            || self.poisoned
        {
            return false;
        }
        if self.paired_sampling.is_some() {
            return true;
        }
        if self.blocked_prefill.is_some()
            || (0..2).any(|s| self.position_of(s) != Some(0))
            || !unsafe { lwie_metal_is_m5_pro(self.device.0) }
        {
            return false;
        }

        let limit = unsafe { lwie_metal_max_buffer(self.device.0) };
        let recommendation = unsafe { lwie_metal_working_set(self.device.0) };
        let planned = self
            .metal_allocated_bytes()
            .saturating_add(SIDE_BYTES as u64);
        if SIDE_BYTES > limit || (recommendation != 0 && planned > recommendation) {
            return false;
        }
        let Some(resident_bytes) = self.resident_bytes.checked_add(SIDE_BYTES as u64) else {
            return false;
        };
        let Ok(kernels) = (unsafe { Pipelines::compile_paired_sampling(self.device.0) }) else {
            return false;
        };
        let raw = unsafe { lwie_metal_shared_buffer(self.device.0, SIDE_BYTES) };
        if raw.is_null() {
            return false;
        }
        let buffer = OwnedMetal(raw);
        if recommendation != 0 && self.metal_allocated_bytes() > recommendation {
            return false;
        }
        let head = self.bindings.output;
        let original = unsafe {
            lwie_metal_buffer_range(self.handles[head.buffer], head.byte_offset, HEAD_BYTES)
        };
        let dest = unsafe { lwie_metal_buffer_range(buffer.0, 0, SIDE_BYTES) };
        if original.is_null() || dest.is_null() {
            return false;
        }
        // The freshly allocated side holds no model data and cannot alias the
        // original projection. Both owners outlive the transient slices.
        if !pack(
            unsafe { slice::from_raw_parts(original, HEAD_BYTES) },
            unsafe { slice::from_raw_parts_mut(dest, SIDE_BYTES) },
        ) {
            return false;
        }
        let lease =
            unsafe { lwie_metal_prepare_weights(self.device.0, self.queue.0, &buffer.0, 1) };
        if lease.is_null() {
            return false;
        }
        let binding = Slice {
            buffer: self.handles.len(),
            byte_offset: 0,
        };
        self.handles.push(buffer.0);
        self.resident_bytes = resident_bytes;
        self.pipelines.paired_sampling = Some(kernels);
        self.paired_sampling = Some(Side {
            _residency: OwnedMetal(lease),
            _buffer: buffer,
            binding,
        });
        true
    }
}

fn fifth_block(low: &[u8]) -> (u32, i32) {
    let (mut mask, mut squared) = (0, 0);
    for (i, &v) in low.iter().enumerate() {
        let even = i32::from(v & 7) * 2 - 7;
        let odd = i32::from((v >> 4) & 7) * 2 - 7;
        squared += even * even + odd * odd;
        mask |= u32::from((v >> 3) & 1) << (i * 2);
        mask |= u32::from(v >> 7) << (i * 2 + 1);
    }
    (mask, squared)
}

fn pack(original: &[u8], side: &mut [u8]) -> bool {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // The feature check covers the UDOT used to combine the mask bits.
        unsafe { pack_table::<ROWS, BLOCKS>(original, side) }
    } else {
        pack_rows::<ROWS, BLOCKS>(original, side, fifth_block)
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn pack_table<const R: usize, const B: usize>(original: &[u8], side: &mut [u8]) -> bool {
    pack_rows::<R, B>(original, side, |block| unsafe { table_block(block) })
}

#[inline(always)]
fn pack_rows<const R: usize, const B: usize>(
    original: &[u8],
    side: &mut [u8],
    block_bits: impl Fn(&[u8]) -> (u32, i32),
) -> bool {
    if original.len() != R * B * 34 || side.len() != R * (B + 1) * 4 {
        return false;
    }
    let (high, low) = original.split_at(R * B * 18);
    let (fifth, residual) = side.split_at_mut(R * B * 4);
    for (row, norm) in residual.chunks_exact_mut(4).enumerate() {
        let mut squared = 0.0;
        for block in row * B..(row + 1) * B {
            let at = block * 18;
            let scale = u16::from_le_bytes(high[at..at + 2].try_into().unwrap());
            if scale & 0x7c00 == 0x7c00 {
                return false;
            }
            // Half converts exactly to FP32, including subnormals.
            let d = f64::from(crate::q8::half_to_f32(scale));
            let (mask, squared_codes) = block_bits(&low[block * 16..][..16]);
            squared += f64::from(squared_codes) * 0.25 * (d * d);
            fifth[block * 4..][..4].copy_from_slice(&mask.to_le_bytes());
        }
        // Enclose the FP64 sum and conversion independently.
        let upper = ((squared * 1.000000000001).sqrt() as f32).next_up();
        norm.copy_from_slice(&upper.to_le_bytes());
    }
    true
}

const DEPOSIT: [u8; 16] = [1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64];
const ENERGIES: [u8; 16] = [49, 25, 9, 1, 1, 9, 25, 49, 49, 25, 9, 1, 1, 9, 25, 49];

// The caller has checked dot-product support once, before the block loop.
#[inline(always)]
unsafe fn deposit(v: uint8x16_t) -> u32 {
    let weights = unsafe { vld1q_u8(DEPOSIT.as_ptr()) };
    let flags = vorrq_u8(
        vandq_u8(vshrq_n_u8::<3>(v), vdupq_n_u8(1)),
        vandq_u8(vshrq_n_u8::<6>(v), vdupq_n_u8(2)),
    );
    let mut quartet = vdupq_n_u32(0);
    // One group contains four numbers from 0 to 3, giving a byte from 0 to 255.
    unsafe {
        asm!("udot {out:v}.4s, {flags:v}.16b, {weights:v}.16b",
        out=inout(vreg) quartet, flags=in(vreg) flags, weights=in(vreg) weights,
        options(pure, nomem, nostack));
    }
    let bytes = vmovn_u16(vcombine_u16(vmovn_u32(quartet), vdup_n_u16(0)));
    // The four narrowed quartet bytes are in source order. The side
    // renderer writes the resulting word in little endian.
    u32::from_le(vget_lane_u32::<0>(vreinterpret_u32_u8(bytes)))
}

#[inline(always)]
unsafe fn table_block(low: &[u8]) -> (u32, i32) {
    debug_assert_eq!(low.len(), 16);
    // pack_rows supplies exactly one complete 16-byte low-nibble block.
    let v = unsafe { vld1q_u8(low.as_ptr()) };
    let table = unsafe { vld1q_u8(ENERGIES.as_ptr()) };
    let seven = vdupq_n_u8(7);
    let even = vqtbl1q_u8(table, vandq_u8(v, seven));
    let odd = vqtbl1q_u8(table, vandq_u8(vshrq_n_u8::<4>(v), seven));
    let s = i32::from(vaddlvq_u8(vaddq_u8(even, odd)));
    (unsafe { deposit(v) }, s)
}

fn at(mut slice: Slice, bytes: usize) -> Slice {
    slice.byte_offset += bytes;
    slice
}

pub(crate) fn encode(
    e: &mut impl Encoder,
    model: &Bindings,
    scratch: &Scratch,
    side: Slice,
) -> io::Result<()> {
    let norms = model
        .vocab_prune
        .ok_or_else(|| io::Error::other("Paired sampler requires packed vocabulary rows"))?;
    let x = scratch.final_row(0);
    let y = scratch.logits(0);
    // Columns 2/3 are upper bounds. The four words at column 4 hold
    // input norms and then lower bounds, independently of the logits.
    let limits = scratch.logits(4);
    for lane in 0..2 {
        e.dispatch(
            Kernel::VocabNorm,
            1,
            128,
            &[scratch.final_row(lane), at(limits, lane * 4)],
            None,
        )?;
    }
    e.buffer_barrier()?;
    e.dispatch(
        Kernel::PairSampleHigh,
        ROWS as u32 / (PAIR_HIGH_THREADS / 32 * 2),
        PAIR_HIGH_THREADS,
        &[model.output, x, norms, y, limits, side],
        None,
    )?;
    e.buffer_barrier()?;
    let areas = [scratch.top_area(0), scratch.top_area(1)];
    for (lane, area) in areas.into_iter().enumerate() {
        let tiles = Slice {
            byte_offset: area.byte_offset - TILE_CANDIDATE_BYTES,
            ..area
        };
        let ids = at(tiles, TILES * 16);
        e.dispatch(
            Kernel::VocabSeedTile,
            TILES as u32,
            128,
            &[scratch.logits(lane), tiles, ids],
            None,
        )?;
        e.buffer_barrier()?;
        e.dispatch(
            Kernel::TopRank,
            1,
            1024,
            &[tiles, ids, area],
            Some((3, &SEEDS.to_le_bytes())),
        )?;
        e.buffer_barrier()?;
    }
    let low = at(model.output, HIGH_BYTES);
    e.dispatch(
        Kernel::PairSampleSeeds,
        SEEDS / 4,
        128,
        &[model.output, low, x, areas[0], areas[1]],
        None,
    )?;
    e.buffer_barrier()?;
    let cutoff = at(limits, 8);
    e.dispatch(
        Kernel::PairSampleCutoff,
        2,
        32,
        &[areas[0], areas[1], norms, limits, cutoff],
        None,
    )?;
    e.buffer_barrier()?;
    let params = [ROWS as u32, BLOCKS as u32, WIDTH as u32, ROWS as u32];
    let mut inline = [0; 16];
    for (dst, word) in inline.chunks_exact_mut(4).zip(params) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    e.dispatch(
        Kernel::PairSampleExact,
        (ROWS / 8) as u32,
        128,
        &[model.output, low, x, scratch.logits(2), cutoff, y],
        Some((6, &inline)),
    )?;
    e.buffer_barrier()?;
    for (lane, area) in areas.into_iter().enumerate() {
        e.dispatch(
            Kernel::TopCompact,
            ROWS.div_ceil(256) as u32,
            256,
            &[scratch.logits(lane), area],
            None,
        )?;
        e.buffer_barrier()?;
    }
    #[cfg(test)]
    TEST_STEPS.set(TEST_STEPS.get() + 1);
    Ok(())
}

#[cfg(test)]
std::thread_local! {
    static TEST_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_recommended_pair_sampling_is_eligible() {
        for seed in [0, u64::MAX] {
            let recommended = Params::recommended(seed);
            assert!(eligible(Some(recommended)));
            for different in [
                Params {
                    presence_penalty: 0.1,
                    ..recommended
                },
                Params {
                    top_k: 4,
                    ..recommended
                },
                Params {
                    temperature: 0.0,
                    ..recommended
                },
                Params {
                    top_p: 1.0,
                    ..recommended
                },
                Params {
                    min_p: 0.05,
                    ..recommended
                },
            ] {
                assert!(!eligible(Some(different)));
            }
        }
        assert!(!eligible(None));
    }

    #[test]
    fn every_q8_code_has_the_exact_centered_fifth_residual() {
        for first in (0..256).step_by(32) {
            let low: [u8; 16] = std::array::from_fn(|i| {
                let b = (first + 2 * i) as u8;
                (b & 15) | (((b + 1) & 15) << 4)
            });
            let (mask, squared) = fifth_block(&low);
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                assert_eq!(unsafe { table_block(&low) }, (mask, squared));
            }
            let expected: i32 = (0..32)
                .map(|i| {
                    let code = first + i;
                    let high = (code >> 4 << 1) | ((mask >> i) & 1) as usize;
                    assert_eq!(high, code >> 3);
                    let proxy_twice = 16 * high as i32 - 249;
                    let original_twice = 2 * (code as i32 - 128);
                    assert_eq!(original_twice - proxy_twice, 2 * (code as i32 & 7) - 7);
                    (original_twice - proxy_twice).pow(2)
                })
                .sum();
            assert_eq!(squared, expected);
        }
    }
    #[test]
    fn both_packers_preserve_side_bytes_and_reject_bad_inputs() {
        let cases: [fn(&[u8], &mut [u8]) -> bool; 2] = [
            |source, dest| pack_rows::<2, 2>(source, dest, fifth_block),
            |source, dest| {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    unsafe { pack_table::<2, 2>(source, dest) }
                } else {
                    pack_rows::<2, 2>(source, dest, fifth_block)
                }
            },
        ];
        let mut source: [u8; 2 * 2 * 34] = std::array::from_fn(|i| (i * 73 + 19) as u8);
        for (i, scale) in [0x8001_u16, 0x03ff, 0x7bff, 0x8000].into_iter().enumerate() {
            source[i * 18..][..2].copy_from_slice(&scale.to_le_bytes());
        }
        let mut sides = [[0; 2 * (2 + 1) * 4]; 2];
        for (emit, dest) in cases.into_iter().zip(&mut sides) {
            assert!(emit(&source, dest));
            assert!(!emit(&source[..source.len() - 1], dest));
            assert!(!emit(&[0; 2 * 2 * 34 + 1], dest));
            let short = dest.len() - 1;
            assert!(!emit(&source, &mut dest[..short]));
            assert!(!emit(&source, &mut [0; 2 * (2 + 1) * 4 + 1]));
        }
        assert_eq!(sides[0], sides[1]);
        for invalid in [0x7c00_u16, 0xfc00, 0x7e00] {
            source[..2].copy_from_slice(&invalid.to_le_bytes());
            for emit in cases {
                assert!(!emit(&source, &mut sides[0]));
            }
        }
    }
}

#[cfg(test)]
#[path = "paired_sampling_check.rs"]
mod check;
