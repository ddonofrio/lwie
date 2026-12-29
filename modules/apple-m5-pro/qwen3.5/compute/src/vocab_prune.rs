//! Experimental exact-candidate vocabulary projection for the supported Q8_0 head.
use std::io::{self, Read};

use crate::{
    metal::{Encoder, Kernel, Slice},
    output::Workspace,
    qwen35::{VOCABULARY, WIDTH},
};

pub(crate) const ENABLED: bool = !cfg!(feature = "batch-verify");
const ROWS: usize = VOCABULARY as usize;
const BLOCKS: usize = WIDTH as usize / 32;
const ROW_BYTES: usize = BLOCKS * 34;
const HIGH_BYTES: usize = ROWS * BLOCKS * 18;
pub(crate) const TILES: usize = ROWS.div_ceil(1024);
const BASE_BYTES: usize = ROWS * 16 + TILES * 32 + 48;
#[cfg(not(feature = "sampling"))]
pub(crate) const BYTES: usize = BASE_BYTES;
/// With `sampling`, the arena ends with one top area for the decode step.
#[cfg(feature = "sampling")]
pub(crate) const BYTES: usize = TOP_OFFSET + TOP_BYTES;
#[cfg(feature = "sampling")]
pub(crate) const TOP_OFFSET: usize = BASE_BYTES.div_ceil(256) * 256;

/// A top area of `select_top.metal`: header, 128 seed IDs, their exact
/// scores, then `TOP_CAP` (ID, score) pairs.
#[cfg(feature = "sampling")]
pub(crate) const TOP_BYTES: usize = TOP_LIST + TOP_CAP * 8;
#[cfg(feature = "sampling")]
const TOP_LIST: usize = 1040;
#[cfg(feature = "sampling")]
pub(crate) const TOP_CAP: usize = 1024;
/// Bytes of the per-tile candidates `lwie_vocab_seed_tile` writes: scores, then IDs.
#[cfg(feature = "sampling")]
pub(crate) const TILE_CANDIDATE_BYTES: usize = TILES * 32;


#[cfg(target_arch = "aarch64")]
#[path = "vocab_prune_neon.rs"]
mod neon;

pub(crate) fn load(mut source: impl Read, destination: &mut [u8], norms: &mut [u8]) -> io::Result<()> {
    debug_assert_eq!(destination.len(), ROWS * ROW_BYTES);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // Select the whole transform once; the block loop uses one emitter.
        return unsafe { neon::pack(&mut source, destination, norms, ROWS, BLOCKS) };
    }
    pack(&mut source, destination, norms, ROWS, BLOCKS)
}

fn pack(source: &mut impl Read, dest: &mut [u8], norms: &mut [u8], rows: usize, blocks: usize) -> io::Result<()> {
    pack_rows(source, dest, norms, rows, blocks, pack_codes)
}

#[inline(always)]
fn pack_rows(
    source: &mut impl Read, dest: &mut [u8], norms: &mut [u8], rows: usize, blocks: usize,
    mut emit: impl FnMut(&[u8; 32], &mut [u8; 16], &mut [u8; 16]) -> (i32, i32),
) -> io::Result<()> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "Invalid vocabulary Q8_0 projection");
    if dest.len() != rows * blocks * 34 || norms.len() != rows * 8 {
        return Err(bad());
    }
    let (high, low) = dest.split_at_mut(rows * blocks * 18);
    let mut pad = vec![0; 256 * blocks * 34];
    for start in (0..rows).step_by(256) {
        let count = (rows - start).min(256);
        let slab = &mut pad[..count * blocks * 34];
        source.read_exact(slab)?;
        for (i, row) in slab.chunks_exact(blocks * 34).enumerate() {
            let r = start + i;
            let (mut residual, mut original) = (0.0, 0.0);
            for (b, block) in row.chunks_exact(34).enumerate() {
                let v = r * blocks + b;
                let scale_bits = u16::from_le_bytes([block[0], block[1]]);
                if scale_bits & 0x7c00 == 0x7c00 {
                    return Err(bad());
                }
                let scale = f64::from(crate::q8::half_to_f32(scale_bits));
                let ss = scale * scale;
                high[v * 18..v * 18 + 2].copy_from_slice(&block[..2]);
                let raw: &[u8; 32] = block[2..].try_into().unwrap();
                let upper: &mut [u8; 16] = (&mut high[v * 18 + 2..v * 18 + 18]).try_into().unwrap();
                let lower: &mut [u8; 16] = (&mut low[v * 16..v * 16 + 16]).try_into().unwrap();
                let (err2, orig2) = emit(raw, upper, lower);
                residual += f64::from(err2) * 0.25 * ss;
                original += f64::from(orig2) * ss;
            }
            // Inflating the FP64 sum covers the rounding of the 128 addends.
            for (j, squared) in [residual, original].into_iter().enumerate() {
                let upper = ((squared * 1.000000000001).sqrt() as f32).next_up();
                let offset = r * 8 + j * 4;
                norms[offset..offset + 4].copy_from_slice(&upper.to_le_bytes());
            }
        }
    }
    Ok(())
}

fn pack_codes(raw: &[u8; 32], upper: &mut [u8; 16], lower: &mut [u8; 16]) -> (i32, i32) {
    let (mut err2, mut orig2) = (0, 0);
    for (j, pair) in raw.chunks_exact(2).enumerate() {
        let a = pair[0] ^ 128;
        let b = pair[1] ^ 128;
        upper[j] = (a >> 4) | (b & 240);
        lower[j] = (a & 15) | ((b & 15) << 4);
        let e = i32::from(a & 15) * 2 - 15;
        let f = i32::from(b & 15) * 2 - 15;
        err2 += e * e + f * f;
        let x = i32::from(pair[0] as i8);
        let y = i32::from(pair[1] as i8);
        orig2 += x * x + y * y;
    }
    (err2, orig2)
}

pub(crate) fn encode(
    encoder: &mut impl Encoder, weights: Slice, work: &Workspace, arena: Slice,
) -> io::Result<()> {
    let at = |byte_offset| Slice { byte_offset, ..arena };
    let other = Slice { byte_offset: weights.byte_offset + HIGH_BYTES, ..weights };
    let bounds = at(ROWS * 8);
    let partial = at(ROWS * 12);
    let scores = at(ROWS * 16);
    let indices = at(ROWS * 16 + TILES * 16);
    let seed = at(ROWS * 16 + TILES * 32);
    let exact = at(seed.byte_offset + 16);
    let norm = at(exact.byte_offset + 16);
    let mut launch = |kernel, count, buffers: &[Slice]| {
        encoder.dispatch(kernel, count, 128, buffers, None)?;
        encoder.buffer_barrier()
    };
    launch(Kernel::VocabNorm, 1, &[work.normalized, norm])?;
    launch(Kernel::VocabHigh, (ROWS / 4) as u32, &[weights, work.normalized, arena, partial, bounds, norm])?;
    launch(Kernel::VocabSeedTile, TILES as u32, &[partial, scores, indices])?;
    launch(Kernel::VocabSeedAll, 1, &[scores, indices, seed])?;
    launch(Kernel::VocabExactSeed, 1, &[weights, other, work.normalized, seed, exact])?;
    launch(Kernel::VocabExactKept, (ROWS / 4) as u32, &[weights, other, work.normalized, bounds, exact, work.logits])
}

/// The exact top `k` candidates of the decode step for the sampler: the
/// pruned projection of `encode`, seeded with the `k` best tile candidates
/// by high-plane score instead of four, so that every row that can be among
/// the `k` highest exact scores is computed exactly, and each kept row at or
/// above the smallest exact seed score (the area's cutoff) is appended to
/// the top area.
#[cfg(feature = "sampling")]
pub(crate) fn encode_top(
    encoder: &mut impl Encoder, weights: Slice, work: &Workspace, arena: Slice, k: usize,
) -> io::Result<()> {
    let at = |byte_offset| Slice { byte_offset, ..arena };
    let partial = at(ROWS * 12);
    let norm = at(ROWS * 16 + TILES * 32 + 32);
    encoder.dispatch(Kernel::VocabNorm, 1, 128, &[work.normalized, norm], None)?;
    encoder.buffer_barrier()?;
    encoder.dispatch(Kernel::VocabHigh, (ROWS / 4) as u32, 128,
        &[weights, work.normalized, arena, partial, at(ROWS * 8), norm], None)?;
    encoder.buffer_barrier()?;
    encoder.dispatch(Kernel::VocabSeedTile, TILES as u32, 128, &[partial, at(ROWS * 16), at(ROWS * 16 + TILES * 16)], None)?;
    encoder.buffer_barrier()?;
    encode_top_refine(encoder, weights, work, arena, k)
}

/// The second half of `encode_top` alone, with `k` seeds: after a completed
/// `encode_top` over the same vector, whose high-plane scores, bounds and
/// tile candidates are still in the arena, select again with more seeds.
#[cfg(feature = "sampling")]
pub(crate) fn encode_top_refine(
    encoder: &mut impl Encoder, weights: Slice, work: &Workspace, arena: Slice, k: usize,
) -> io::Result<()> {
    let at = |byte_offset| Slice { byte_offset, ..arena };
    let other = Slice { byte_offset: weights.byte_offset + HIGH_BYTES, ..weights };
    let (scores, indices, top) = (at(ROWS * 16), at(ROWS * 16 + TILES * 16), at(TOP_OFFSET));
    let k = check_k(k)?;
    let kb = (k as u32).to_le_bytes();
    encoder.dispatch(Kernel::TopRank, 1, 1024, &[scores, indices, top], Some((3, &kb)))?;
    encoder.buffer_barrier()?;
    encoder.dispatch(Kernel::TopExactSeed, k.div_ceil(4) as u32, 128, &[weights, other, work.normalized, top], None)?;
    encoder.buffer_barrier()?;
    encoder.dispatch(Kernel::TopCutoff, 1, 128, &[top], Some((1, &kb)))?;
    encoder.buffer_barrier()?;
    encode_top_all(encoder, weights, work, arena)
}

/// The last step of `encode_top_refine` alone: the exact score of every row whose bound
/// reaches the cutoff that the top area holds. The host can lower that one, and so has all.
#[cfg(feature = "sampling")]
pub(crate) fn encode_top_all(encoder: &mut impl Encoder, weights: Slice, work: &Workspace, arena: Slice) -> io::Result<()> {
    let at = |byte_offset| Slice { byte_offset, ..arena };
    let other = Slice { byte_offset: weights.byte_offset + HIGH_BYTES, ..weights };
    encoder.dispatch(Kernel::TopExactKept, (ROWS / 4) as u32, 128,
        &[weights, other, work.normalized, at(ROWS * 8), at(TOP_OFFSET), work.logits], None)?;
    encoder.buffer_barrier()
}

/// The exact top `k` candidates of a full score vector into the top area
/// `top`, with `tiles` (`TILE_CANDIDATE_BYTES`) as scratch: each tile's four
/// best, the `k`-th best of those as the cutoff, then every score at or above it.
#[cfg(feature = "sampling")]
pub(crate) fn encode_top_full(encoder: &mut impl Encoder, logits: Slice, tiles: Slice, top: Slice, k: usize)
    -> io::Result<()>
{
    let k = check_k(k)?;
    let indices = Slice { byte_offset: tiles.byte_offset + TILES * 16, ..tiles };
    encoder.dispatch(Kernel::VocabSeedTile, TILES as u32, 128, &[logits, tiles, indices], None)?;
    encoder.buffer_barrier()?;
    encoder.dispatch(Kernel::TopRank, 1, 1024, &[tiles, indices, top], Some((3, &(k as u32).to_le_bytes())))?;
    encoder.buffer_barrier()?;
    encoder.dispatch(Kernel::TopCompact, ROWS.div_ceil(256) as u32, 256, &[logits, top], None)?;
    encoder.buffer_barrier()
}

#[cfg(feature = "sampling")]
fn check_k(k: usize) -> io::Result<usize> {
    if k == 0 || k > crate::sample::MAX_CANDIDATES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Unsupported number of candidates"));
    }
    Ok(k)
}

/// The candidates of a completed top area, in the sampler's order, the
/// best `k`, with the area's cutoff (every score not listed is below it);
/// `None` when more scores reached the cutoff than the list holds.
#[cfg(feature = "sampling")]
pub(crate) fn read_top(area: &[u8], k: usize) -> Option<(Vec<crate::sample::Candidate>, f32)> {
    let word = |at: usize| u32::from_le_bytes(area[at..at + 4].try_into().unwrap());
    let count = word(4) as usize;
    if count > TOP_CAP { return None; }
    let list = (0..count).map(|i| (word(TOP_LIST + i * 8), f32::from_bits(word(TOP_LIST + i * 8 + 4)))).collect();
    Some((crate::sample::top(list, k), f32::from_bits(word(0))))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_signed_byte_values_survive_the_plane_roundtrip() {
        let mut packed = Vec::new();
        for b in 0..8 {
            packed.extend([0, 60]); // binary16: 1.0
            packed.extend((b * 32..(b + 1) * 32).map(|w| w as u8));
        }
        let mut dest = vec![0; packed.len()];
        let mut norms = [0; 16];
        pack(&mut &packed[..], &mut dest, &mut norms, 2, 4).unwrap();
        for b in 0..8 {
            assert_eq!(dest[b * 18..][..2], [0, 60]);
            for i in 0..32 {
                let shift = (i % 2) * 4;
                let hi = (dest[b * 18 + 2 + i / 2] >> shift) & 15;
                let lo = (dest[8 * 18 + b * 16 + i / 2] >> shift) & 15;
                assert_eq!((hi << 4 | lo) ^ 128, packed[b * 34 + 2 + i]);
            }
        }
        for r in 0..2 {
            let mut err = 0.0;
            let mut sum = 0.0;
            for b in 0..4 {
                for &w in &packed[(r * 4 + b) * 34 + 2..][..32] {
                    let v = f64::from(w as i8);
                    let d = f64::from((w ^ 128) & 15) - 7.5;
                    err += d * d;
                    sum += v * v;
                }
            }
            for (j, target) in [err, sum].into_iter().enumerate() {
                let stored = f32::from_le_bytes(norms[r*8+j*4..][..4].try_into().unwrap());
                assert!(f64::from(stored) >= target.sqrt());
            }
        }
    }
    #[test]
    fn packed_norms_keep_every_finite_scale_exact() {
        let finite: Vec<u16> = (0..=u16::MAX).filter(|bits| bits & 0x7c00 != 0x7c00).collect();
        let rows = finite.len();
        let mut raw = vec![255; rows * 34];
        for (block, bits) in raw.chunks_exact_mut(34).zip(&finite) {
            block[..2].copy_from_slice(&bits.to_le_bytes());
        }
        let mut packed = vec![0; rows * 34];
        let mut norms = vec![0; rows * 8];
        pack(&mut &raw[..], &mut packed, &mut norms, rows, 1).unwrap();
        for (row, bits) in finite.into_iter().enumerate() {
            assert_eq!(packed[row * 18..][..2], bits.to_le_bytes());
            let exponent = i32::from((bits >> 10) & 31);
            let significand = u32::from(bits & 1023) + if exponent == 0 { 0 } else { 1024 };
            let squared_exponent = (1023 + 2 * (exponent.max(1) - 25)) as u64;
            let squared = f64::from(significand * significand) * f64::from_bits(squared_exponent << 52);
            // Thirty-two codes of -1 give energies 32 and 32 * 7.5².
            let expected = [1800.0, 32.0].map(|energy| {
                let rounded = (energy * squared * 1.000000000001).sqrt() as f32;
                rounded.next_up().to_le_bytes()
            });
            assert_eq!(norms[row * 8..][..4], expected[0], "scale {bits:#06x}");
            assert_eq!(norms[row * 8 + 4..][..4], expected[1], "scale {bits:#06x}");
        }
    }

    #[test]
    fn a_nonfinite_scale_is_refused() {
        let mut block = [0; 34];
        for bits in (0..=u16::MAX).filter(|bits| bits & 0x7c00 == 0x7c00) {
            block[..2].copy_from_slice(&bits.to_le_bytes());
            let rejection = pack(&mut &block[..], &mut [0;34], &mut [0;8], 1, 1).unwrap_err();
            assert_eq!(rejection.kind(), io::ErrorKind::InvalidData, "scale {bits:#06x}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn vector_pack_matches_scalar_codes_energies_and_errors() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut raw = [0; 32];
        for i in 0..raw.len() {
            for byte in 0..=u8::MAX {
                for (j, code) in raw.iter_mut().enumerate() {
                    *code = (j * 73 + usize::from(byte) * 29) as u8;
                }
                raw[i] = byte;
                let (mut a_hi, mut a_lo) = ([0; 16], [0; 16]);
                let (mut b_hi, mut b_lo) = ([0; 16], [0; 16]);
                let a = pack_codes(&raw, &mut a_hi, &mut a_lo);
                let b = unsafe { neon::emit_dot(&raw, &mut b_hi, &mut b_lo) };
                assert_eq!((b_hi, b_lo, b), (a_hi, a_lo, a), "byte {byte:#04x} at {i}");
            }
        }

        let scales = [0x0000u16, 0x8000, 0x0001, 0x83ff, 0x0400, 0x7bff, 0xfbff];
        let mut blocks = Vec::new();
        for bits in scales {
            blocks.extend(bits.to_le_bytes());
            blocks.extend(raw);
        }
        let rows = scales.len();
        let mut a = vec![0; rows * 34];
        let mut b = a.clone();
        let mut a_norms = vec![0; rows * 8];
        let mut b_norms = a_norms.clone();
        pack(&mut &blocks[..], &mut a, &mut a_norms, rows, 1).unwrap();
        unsafe { neon::pack(&mut &blocks[..], &mut b, &mut b_norms, rows, 1) }.unwrap();
        assert_eq!((b.as_slice(), b_norms.as_slice()), (a.as_slice(), a_norms.as_slice()));

        for (input, output_bytes, expected) in [
            (&blocks[..33], 34, io::ErrorKind::UnexpectedEof),
            (&blocks[..34], 33, io::ErrorKind::InvalidData),
        ] {
            let actual = unsafe { neon::pack(&mut &input[..], &mut b[..output_bytes], &mut b_norms[..8], 1, 1) };
            assert_eq!(actual.unwrap_err().kind(), expected);
        }
        blocks[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        let rejection = unsafe { neon::pack(&mut &blocks[..34], &mut b[..34], &mut b_norms[..8], 1, 1) }.unwrap_err();
        assert_eq!(rejection.kind(), io::ErrorKind::InvalidData);
    }

    /// A part of one buffer, and the alignment that its kernels need.
    #[derive(Clone, Copy, Debug)]
    struct Region { name: &'static str, buffer: usize, start: usize, bytes: usize, align: usize }

    const WEIGHTS: usize = 0;
    const ARENA: usize = 1;
    const INPUT: usize = 2;
    const LOGITS: usize = 3;
    #[cfg(feature = "sampling")]
    const CANDIDATES: usize = 4;
    #[cfg(feature = "sampling")]
    const TOP: usize = 5;
    const SIZES: &[usize] = &[
        ROWS * ROW_BYTES, BYTES, WIDTH as usize * 4, ROWS * 4,
        #[cfg(feature = "sampling")]
        TILE_CANDIDATE_BYTES,
        #[cfg(feature = "sampling")]
        TOP_BYTES,
    ];

    /// Every region, stated here apart from the offsets of the encoders. No
    /// region of the arena takes the place of another during a step: `bounds`
    /// lives until the kept rows are scored, and `scores` and `indices` until
    /// a later `encode_top_refine`. So all of them have to be disjoint.
    fn regions() -> Vec<Region> {
        let at = |name, buffer, start, bytes, align| Region { name, buffer, start, bytes, align };
        let (r, t) = (ROWS, TILES);
        vec![
            at("high", WEIGHTS, 0, r * 128 * 18, 1),
            at("low", WEIGHTS, r * 128 * 18, r * 128 * 16, 1),
            at("input", INPUT, 0, 4096 * 4, 4),
            at("logits", LOGITS, 0, r * 4, 4),
            at("norms", ARENA, 0, r * 8, 8),
            at("bounds", ARENA, r * 8, r * 4, 4),
            at("partial", ARENA, r * 12, r * 4, 4),
            at("scores", ARENA, r * 16, t * 16, 16),
            at("indices", ARENA, r * 16 + t * 16, t * 16, 16),
            at("seed", ARENA, r * 16 + t * 32, 16, 16),
            at("exact", ARENA, r * 16 + t * 32 + 16, 16, 16),
            at("norm", ARENA, r * 16 + t * 32 + 32, 4, 4),
            #[cfg(feature = "sampling")]
            at("top", ARENA, TOP_OFFSET, 1040 + 1024 * 8, 256),
        ]
    }

    /// The arguments of a kernel in the order of its shader. `*` marks one that it writes.
    type Step = (Kernel, &'static [&'static str]);
    const FIRST: [Step; 3] = [
        (Kernel::VocabNorm, &["input", "*norm"]),
        (Kernel::VocabHigh, &["high", "input", "norms", "*partial", "*bounds", "norm"]),
        (Kernel::VocabSeedTile, &["partial", "*scores", "*indices"]),
    ];
    const FOUR: [Step; 3] = [
        (Kernel::VocabSeedAll, &["scores", "indices", "*seed"]),
        (Kernel::VocabExactSeed, &["high", "low", "input", "seed", "*exact"]),
        (Kernel::VocabExactKept, &["high", "low", "input", "bounds", "exact", "*logits"]),
    ];
    #[cfg(feature = "sampling")]
    const REFINE: [Step; 4] = [
        (Kernel::TopRank, &["scores", "indices", "*top"]),
        (Kernel::TopExactSeed, &["high", "low", "input", "*top"]),
        (Kernel::TopCutoff, &["*top"]),
        (Kernel::TopExactKept, &["high", "low", "input", "bounds", "*top", "*logits"]),
    ];

    #[derive(Default)]
    struct Record(Vec<(Kernel, Vec<Slice>)>);
    impl Encoder for Record {
        fn dispatch(&mut self, kernel: Kernel, _: u32, _: u32, bindings: &[Slice], _: Option<(usize, &[u8])>) -> io::Result<()> {
            self.0.push((kernel, bindings.to_vec()));
            Ok(())
        }
        fn buffer_barrier(&mut self) -> io::Result<()> { Ok(()) }
    }

    fn record(encode: impl Fn(&mut Record, Slice, &Workspace, Slice) -> io::Result<()>) -> Record {
        let whole = |buffer| Slice { buffer, byte_offset: 0 };
        let work = Workspace { normalized: whole(INPUT), logits: whole(LOGITS), tiles: whole(6), token: whole(7) };
        let mut record = Record::default();
        encode(&mut record, whole(WEIGHTS), &work, whole(ARENA)).unwrap();
        record
    }

    fn check(regions: &[Region], steps: &[Step], record: &Record) -> Result<(), String> {
        let overlap = |a: &Region, b: &Region| {
            a.buffer == b.buffer && a.start < b.start + b.bytes && b.start < a.start + a.bytes
        };
        for (i, a) in regions.iter().enumerate() {
            if a.start % a.align != 0 { return Err(format!("{} is misaligned", a.name)); }
            if a.start + a.bytes > SIZES[a.buffer] { return Err(format!("{} leaves its buffer", a.name)); }
            if let Some(b) = regions[..i].iter().find(|b| overlap(a, b)) {
                return Err(format!("{} overlaps {}", b.name, a.name));
            }
        }
        let kernels: Vec<_> = record.0.iter().map(|(kernel, _)| *kernel).collect();
        let expected: Vec<_> = steps.iter().map(|(kernel, _)| *kernel).collect();
        if kernels != expected { return Err(format!("{kernels:?} instead of {expected:?}")); }
        for ((kernel, bindings), (_, names)) in record.0.iter().zip(steps) {
            if bindings.len() != names.len() { return Err(format!("{kernel:?} binds {}", bindings.len())); }
            let mut bound = Vec::new();
            for (slice, name) in bindings.iter().zip(*names) {
                let own = regions.iter().find(|r| r.name == name.trim_start_matches('*')).unwrap();
                bound.push((Region { buffer: slice.buffer, start: slice.byte_offset, ..*own }, name.starts_with('*')));
            }
            // Only two reads may share bytes.
            for (i, (a, writes)) in bound.iter().enumerate() {
                if let Some((b, _)) = bound[..i].iter().find(|(b, other)| (*writes || *other) && overlap(a, b)) {
                    return Err(format!("{kernel:?}: {} overlaps {}", b.name, a.name));
                }
            }
            for (found, _) in &bound {
                let own = regions.iter().find(|r| r.name == found.name).unwrap();
                if (found.buffer, found.start) != (own.buffer, own.start) {
                    return Err(format!("{kernel:?}: {} is not in its place", own.name));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn the_dispatches_of_the_four_seeds_share_no_written_bytes() {
        let steps = [FIRST, FOUR].concat();
        assert_eq!(check(&regions(), &steps, &record(encode)), Ok(()));
    }

    #[cfg(feature = "sampling")]
    #[test]
    fn the_dispatches_of_the_top_candidates_share_no_written_bytes() {
        let steps = [&FIRST[..], &REFINE].concat();
        let top = record(|e, weights, work, arena| encode_top(e, weights, work, arena, 40));
        assert_eq!(check(&regions(), &steps, &top), Ok(()));
        let refine = record(|e, weights, work, arena| encode_top_refine(e, weights, work, arena, 40));
        assert_eq!(check(&regions(), &REFINE, &refine), Ok(()));
    }

    /// The candidates of a full score vector have two buffers of their own.
    #[cfg(feature = "sampling")]
    #[test]
    fn the_dispatches_over_a_full_vector_share_no_written_bytes() {
        let at = |name, buffer, start, bytes, align| Region { name, buffer, start, bytes, align };
        let regions = [
            at("logits", LOGITS, 0, ROWS * 4, 4),
            at("scores", CANDIDATES, 0, TILES * 16, 16),
            at("indices", CANDIDATES, TILES * 16, TILES * 16, 16),
            at("top", TOP, 0, 1040 + 1024 * 8, 16),
        ];
        let steps: [Step; 3] = [
            (Kernel::VocabSeedTile, &["logits", "*scores", "*indices"]),
            (Kernel::TopRank, &["scores", "indices", "*top"]),
            (Kernel::TopCompact, &["logits", "*top"]),
        ];
        let whole = |buffer| Slice { buffer, byte_offset: 0 };
        let full = record(|e, _, work, _| encode_top_full(e, work.logits, whole(CANDIDATES), whole(TOP), 40));
        assert_eq!(check(&regions, &steps, &full), Ok(()));
    }

    #[test]
    fn a_collision_in_the_arena_is_found() {
        let steps = [FIRST, FOUR].concat();
        let moved = |name: &str, start: usize, table: bool, bindings: bool| {
            let (mut regions, mut record) = (regions(), record(encode));
            let own = regions.iter_mut().find(|r| r.name == name).unwrap();
            let old = Slice { buffer: own.buffer, byte_offset: own.start };
            if table { own.start = start; }
            if bindings {
                for slice in record.0.iter_mut().flat_map(|(_, slices)| slices).filter(|s| **s == old) {
                    slice.byte_offset = start;
                }
            }
            check(&regions, &steps, &record).unwrap_err()
        };
        // An encoder that puts `partial` on `bounds`, and a layout that states it.
        assert_eq!(moved("partial", ROWS * 8, false, true), "VocabHigh: partial overlaps bounds");
        assert_eq!(moved("partial", ROWS * 8, true, true), "bounds overlaps partial");
        // The last bytes count too.
        assert_eq!(moved("partial", ROWS * 12 - 4, false, true), "VocabHigh: partial overlaps bounds");
        // A place that harms no single dispatch but is not the stated one.
        assert_eq!(moved("exact", ROWS * 16, false, true), "VocabExactSeed: exact is not in its place");
        assert_eq!(moved("exact", BYTES, true, true), "exact leaves its buffer");
        assert_eq!(moved("seed", ROWS * 16 + TILES * 32 + 4, true, true), "seed is misaligned");
    }

    #[test]
    fn the_two_planes_fill_the_packed_weights() {
        assert_eq!(HIGH_BYTES + ROWS * BLOCKS * 16, ROWS * ROW_BYTES);
    }
}
