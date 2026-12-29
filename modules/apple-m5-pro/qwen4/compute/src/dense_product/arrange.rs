//! The order in which the dense products read a matrix.
//!
//! The rows of the file are the outputs of a product. A tile holds 32 of them
//! side by side, and the last one the rest, so the lanes of a SIMD group read
//! consecutive bytes. In a tile, every 256 inputs follow the ones before:
//!
//! 1. The codes of each run of 64 inputs, by run and row. In Q5_K and Q6_K a
//!    byte has the low four bits of inputs `i` and `i + 32`, the first in the
//!    low half. The other formats keep the values of the file.
//! 2. The other bits, by run and row. In Q5_K the four bytes of a group of 32
//!    have the bit of input `i` in byte `i % 4`, at bit `i / 4`. In Q6_K the
//!    four bytes of a group of 16 have two bits there, from bit `i / 4 * 2` on.
//! 3. The header of each row: the eight scales of Q8_0, the 16 bytes before the
//!    codes of Q5_K, or the 16 multipliers of Q6_K.
//! 4. In Q6_K, the scale of each row.
//!
//! A tile takes the bytes that its rows take in the file.

use crate::decode::{q6_k_codes, Format};
use std::io;

/// Outputs side by side in a tile.
pub const LANES: usize = 32;
/// Inputs that share a header.
const BLOCK: usize = 256;
/// Inputs of a run.
const RUN: usize = 64;
const RUNS: usize = BLOCK / RUN;
/// Bytes of the header of a row, without the scale of Q6_K.
const HEADER: usize = 16;

/// Whether `arrange` takes the format.
pub const fn supported(format: Format) -> bool {
    matches!(
        format,
        Format::F32 | Format::BF16 | Format::Q8_0 | Format::Q5_K | Format::Q6_K
    )
}

/// Bytes of 256 inputs of a row.
pub(super) const fn block_bytes(format: Format) -> usize {
    BLOCK / format.block_values() * format.block_bytes()
}

/// Bytes of a run in the first two sections.
const fn run_bytes(format: Format) -> (usize, usize) {
    match format {
        Format::Q8_0 => (RUN, 0),
        Format::Q5_K => (RUN / 2, 8),
        Format::Q6_K => (RUN / 2, 16),
        _ => (RUN * format.block_bytes(), 0),
    }
}

/// Rewrites a whole matrix from the order of the file, over `threads` threads.
pub fn arrange(format: Format, inputs: usize, matrix: &mut [u8], threads: usize) -> io::Result<()> {
    let row = inputs / BLOCK * block_bytes(format);
    if !supported(format)
        || inputs == 0
        || !inputs.is_multiple_of(BLOCK)
        || !matrix.len().is_multiple_of(row)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "A {format:?} matrix of {} bytes and {inputs} inputs has no arranged order",
                matrix.len()
            ),
        ));
    }
    let tiles = matrix.len().div_ceil(LANES * row);
    std::thread::scope(|scope| {
        for tiles in matrix.chunks_mut(tiles.div_ceil(threads.max(1)).max(1) * LANES * row) {
            scope.spawn(move || {
                let mut source = Vec::with_capacity(LANES * row);
                for tile in tiles.chunks_mut(LANES * row) {
                    source.clear();
                    source.extend_from_slice(tile);
                    arrange_tile(format, row, &source, tile);
                }
            });
        }
    });
    Ok(())
}

fn arrange_tile(format: Format, row: usize, source: &[u8], tile: &mut [u8]) {
    let (lanes, bytes) = (source.len() / row, block_bytes(format));
    let (codes, extra) = run_bytes(format);
    for (index, output) in tile.chunks_exact_mut(lanes * bytes).enumerate() {
        let (all_codes, rest) = output.split_at_mut(RUNS * lanes * codes);
        let (all_extra, rest) = rest.split_at_mut(RUNS * lanes * extra);
        for lane in 0..lanes {
            let block = &source[lane * row + index * bytes..][..bytes];
            let values = match format {
                Format::Q8_0 => {
                    for (group, stored) in block.as_chunks::<34>().0.iter().enumerate() {
                        rest[lane * HEADER + group * 2..][..2].copy_from_slice(&stored[..2]);
                        let start = (group / 2 * lanes + lane) * RUN + group % 2 * 32;
                        all_codes[start..][..32].copy_from_slice(&stored[2..]);
                    }
                    continue;
                }
                Format::Q5_K => {
                    rest[lane * HEADER..][..HEADER].copy_from_slice(&block[..HEADER]);
                    q5_k_codes(block)
                }
                Format::Q6_K => {
                    let (multipliers, scales) = rest.split_at_mut(lanes * HEADER);
                    multipliers[lane * HEADER..][..HEADER].copy_from_slice(&block[192..208]);
                    scales[lane * 2..][..2].copy_from_slice(&block[208..]);
                    q6_k_codes(block)
                }
                _ => {
                    for (run, stored) in block.chunks_exact(codes).enumerate() {
                        all_codes[(run * lanes + lane) * codes..][..codes].copy_from_slice(stored);
                    }
                    continue;
                }
            };
            // Codes of five or six bits. A group shares its four bytes of high bits.
            let (group, width) = (RUN * 4 / extra, extra / 8);
            for (run, values) in values.as_chunks::<RUN>().0.iter().enumerate() {
                let at = run * lanes + lane;
                let (first, second) = values.split_at(RUN / 2);
                for ((out, first), second) in all_codes[at * codes..][..codes]
                    .iter_mut()
                    .zip(first)
                    .zip(second)
                {
                    *out = first & 15 | second << 4;
                }
                let high = &mut all_extra[at * extra..][..extra];
                high.fill(0);
                for (input, value) in values.iter().enumerate() {
                    high[input / group * 4 + input % 4] |=
                        value >> 4 << (input % group / 4 * width);
                }
            }
        }
    }
}

/// The 256 codes of a Q5_K block, from 0 to 31.
fn q5_k_codes(block: &[u8]) -> [u8; BLOCK] {
    std::array::from_fn(|i| {
        let (group, l) = (i / 32, i % 32);
        let low = block[48 + group / 2 * 32 + l] >> (group % 2 * 4) & 15;
        low | (block[16 + l] >> group & 1) << 4
    })
}
