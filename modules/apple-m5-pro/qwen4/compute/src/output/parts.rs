//! The order in which the engine keeps the Q6_K head: first the four high bits of
//! every code with the scales, then the two low bits. Both take the bytes that the
//! matrix takes in the file.
//!
//! 1. The high bits have the order of `dense_product::arrange` without its section of
//!    other bits. A byte has the four high bits of inputs `i` and `i + 32`.
//! 2. The low bits stand token by token, 16 bytes for each 64 inputs, so that a kernel
//!    can read those of one token alone. The four bytes of a group of 16 inputs have
//!    two bits of input `i` in byte `i % 4`, from bit `i / 4 * 2` on.

use crate::decode::{q6_k_codes, scale, Format};
use std::io;

/// Bytes of 256 inputs of a token in the two parts.
pub const HIGH_BYTES: usize = 146;
pub const LOW_BYTES: usize = 64;
/// Norms of a token, whatever its inputs.
pub const NORMS: usize = 8;
/// The most inputs of a head.
pub const MOST_INPUTS: usize = BLOCK * NORMS;

/// Inputs that share a stored norm.
const BLOCK: usize = 256;
const BLOCK_BYTES: usize = Format::Q6_K.block_bytes();
const LANES: usize = 32;
const HIGH_CODES: usize = BLOCK / 2;
/// Tiles that a thread splits at a time.
const SHARE: usize = 32;

fn check(matrix: &[u8], inputs: usize) -> io::Result<usize> {
    let row = inputs / BLOCK * BLOCK_BYTES;
    if inputs == 0
        || !inputs.is_multiple_of(BLOCK)
        || inputs > MOST_INPUTS
        || matrix.is_empty()
        || !matrix.len().is_multiple_of(row)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "A matrix of {} bytes and {inputs} inputs has no parts",
                matrix.len()
            ),
        ));
    }
    Ok(inputs / BLOCK)
}

/// Bytes that `split_through` needs beside a matrix.
pub fn scratch_bytes(matrix: &[u8], inputs: usize, threads: usize) -> io::Result<usize> {
    let blocks = check(matrix, inputs)?;
    let tokens = matrix.len() / (blocks * BLOCK_BYTES);
    Ok((tokens * LOW_BYTES + (SHARE * LANES * threads.max(1)).min(tokens) * HIGH_BYTES) * blocks)
}

/// Rewrites a matrix from the order of the file, over `threads` threads.
pub fn split(matrix: &mut [u8], inputs: usize, threads: usize) -> io::Result<()> {
    let mut scratch = vec![0; scratch_bytes(matrix, inputs, threads)?];
    split_through(matrix, inputs, threads, &mut scratch)
}

/// The same with the caller's memory, where the low bits wait until the high ones have
/// moved.
pub fn split_through(
    matrix: &mut [u8],
    inputs: usize,
    threads: usize,
    scratch: &mut [u8],
) -> io::Result<()> {
    let blocks = check(matrix, inputs)?;
    if scratch.len() != scratch_bytes(matrix, inputs, threads)? {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "The memory beside the matrix has another size",
        ));
    }
    let [row, high_row, low_row] = [BLOCK_BYTES, HIGH_BYTES, LOW_BYTES].map(|bytes| bytes * blocks);
    let tokens = matrix.len() / row;
    let (share, group) = (SHARE * LANES, SHARE * LANES * threads.max(1));
    let (low, high) = scratch.split_at_mut(tokens * low_row);
    low.fill(0);
    for (index, low) in low.chunks_mut(group * low_row).enumerate() {
        let (first, own) = (index * group, low.len() / low_row);
        let (source, high) = (
            &matrix[first * row..][..own * row],
            &mut high[..own * high_row],
        );
        high.fill(0);
        std::thread::scope(|scope| {
            for ((source, high), low) in source
                .chunks(share * row)
                .zip(high.chunks_mut(share * high_row))
                .zip(low.chunks_mut(share * low_row))
            {
                scope.spawn(move || {
                    for ((source, high), low) in source
                        .chunks(LANES * row)
                        .zip(high.chunks_mut(LANES * high_row))
                        .zip(low.chunks_mut(LANES * low_row))
                    {
                        split_tile(source, blocks, high, low);
                    }
                });
            }
        });
        // The high bits end before the first token that is still in the order of the file.
        matrix[first * high_row..][..own * high_row].copy_from_slice(high);
    }
    matrix[tokens * high_row..].copy_from_slice(low);
    Ok(())
}

/// Splits up to 32 tokens. Both targets are zero.
fn split_tile(source: &[u8], blocks: usize, high: &mut [u8], low: &mut [u8]) {
    let lanes = source.len() / (blocks * BLOCK_BYTES);
    for (index, high) in high.chunks_exact_mut(lanes * HIGH_BYTES).enumerate() {
        let (codes, rest) = high.split_at_mut(lanes * HIGH_CODES);
        let (factors, scales) = rest.split_at_mut(lanes * 16);
        for lane in 0..lanes {
            let block = &source[(lane * blocks + index) * BLOCK_BYTES..][..BLOCK_BYTES];
            factors[lane * 16..][..16].copy_from_slice(&block[192..208]);
            scales[lane * 2..][..2].copy_from_slice(&block[208..]);
            let low = &mut low[(lane * blocks + index) * LOW_BYTES..][..LOW_BYTES];
            for (input, code) in q6_k_codes(block).into_iter().enumerate() {
                let (run, at) = (input / 64, input % 64);
                codes[(run * lanes + lane) * 32 + at % 32] |= code >> 2 << (at / 32 * 4);
                low[run * 16 + at / 16 * 4 + at % 4] |= (code & 3) << (at % 16 / 4 * 2);
            }
        }
    }
}

/// How much the low bits can weigh, for each 256 inputs: FP16 numbers, rounded up.
#[derive(Debug, Clone, PartialEq)]
pub struct Norms {
    /// Of what the low bits of a token differ from their middle.
    pub tokens: Vec<u16>,
    /// The largest of each 32 tokens.
    pub blocks: Vec<u16>,
}

impl Norms {
    /// From a matrix that `split` has rewritten.
    pub fn new(matrix: &[u8], inputs: usize, threads: usize) -> io::Result<Self> {
        let blocks = check(matrix, inputs)?;
        let tokens = matrix.len() / (blocks * BLOCK_BYTES);
        let (high_row, low_row) = (blocks * HIGH_BYTES, blocks * LOW_BYTES);
        let (high, low) = matrix.split_at(tokens * high_row);
        let mut norms = Self {
            tokens: vec![0; tokens * NORMS],
            blocks: vec![0; tokens.div_ceil(LANES) * NORMS],
        };
        // The sum of the squares of the four differences in a byte.
        let squares: [f64; 256] = std::array::from_fn(|byte| {
            (0..4)
                .map(|at| ((byte >> (2 * at) & 3) as f64 - 1.5).powi(2))
                .sum()
        });
        let tiles = tokens.div_ceil(LANES).div_ceil(threads.max(1));
        let share = tiles * LANES;
        std::thread::scope(|scope| {
            let work: Vec<_> = high
                .chunks(share * high_row)
                .zip(low.chunks(share * low_row))
                .zip(
                    norms
                        .tokens
                        .chunks_mut(share * NORMS)
                        .zip(norms.blocks.chunks_mut(tiles * NORMS)),
                )
                .map(|((high, low), (tokens, largest))| (high, low, tokens, largest))
                .map(|(high, low, tokens, largest)| {
                    scope.spawn(move || {
                        let tiles = high
                            .chunks(LANES * high_row)
                            .zip(low.chunks(LANES * low_row))
                            .zip(
                                tokens
                                    .chunks_mut(LANES * NORMS)
                                    .zip(largest.chunks_mut(NORMS)),
                            );
                        for ((high, low), (tokens, largest)) in tiles {
                            norms_of_tile(high, low, blocks, &squares, tokens, largest)?;
                        }
                        io::Result::Ok(())
                    })
                })
                .collect();
            work.into_iter()
                .try_for_each(|one| one.join().expect("the norms do not panic"))
        })?;
        Ok(norms)
    }
}

fn norms_of_tile(
    high: &[u8],
    low: &[u8],
    blocks: usize,
    squares: &[f64; 256],
    tokens: &mut [u16],
    largest: &mut [u16],
) -> io::Result<()> {
    let lanes = low.len() / (blocks * LOW_BYTES);
    for (index, high) in high.chunks_exact(lanes * HIGH_BYTES).enumerate() {
        let (factors, scales) = high[lanes * HIGH_CODES..].split_at(lanes * 16);
        for lane in 0..lanes {
            let groups = low[(lane * blocks + index) * LOW_BYTES..][..LOW_BYTES]
                .as_chunks::<4>()
                .0;
            let square: f64 = groups
                .iter()
                .zip(&factors[lane * 16..])
                .map(|(bytes, &factor)| {
                    f64::from(factor as i8).powi(2)
                        * bytes
                            .iter()
                            .map(|&byte| squares[usize::from(byte)])
                            .sum::<f64>()
                })
                .sum();
            let norm = half_above(f64::from(scale(scales, lane * 2)?).abs() * square.sqrt());
            tokens[lane * NORMS + index] = norm;
            // FP16 numbers without a sign have the order of their bits.
            largest[index] = largest[index].max(norm);
        }
    }
    Ok(())
}

/// The least normal FP16 number that is not below `value`, or infinity.
fn half_above(value: f64) -> u16 {
    // 2^-14 and the largest finite number.
    let (least, most) = (6.103_515_625e-5, 65_504.0);
    if value <= least {
        return 0x0400;
    }
    if value > most {
        return 0x7C00;
    }
    let exponent = value.log2().floor() as i32;
    // `log2` can be one step off beside a power of two.
    let exponent = if 2_f64.powi(exponent) > value {
        exponent - 1
    } else {
        exponent
    };
    let steps = (value * 2_f64.powi(10 - exponent)).ceil() as u16;
    // 2,048 steps carry into the exponent, which is right.
    ((exponent + 14) as u16) * 1024 + steps
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::prepare;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use crate::metal::{ByteOrder, Device, View};
    use std::io;

    /// Splits the head, in the order of the file, and marks it. One that has the mark
    /// stays as it is. The memory for it is a buffer of the device: the allocator of the
    /// process would keep 150 MB after the call, and they would count as its footprint.
    ///
    /// # Safety
    /// No command and no other thread uses the matrix during the call.
    pub unsafe fn prepare(device: &Device, matrix: &View, inputs: usize) -> io::Result<()> {
        match matrix.order() {
            Some(ByteOrder::Parts) => return Ok(()),
            Some(ByteOrder::Tiles) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "The head has the order of the dense products",
                ))
            }
            _ => {}
        }
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        // SAFETY: the caller leaves the matrix to this call, and nothing else has the buffer.
        unsafe {
            let bytes = matrix.bytes_mut();
            let scratch = device
                .buffer(super::scratch_bytes(bytes, inputs, threads)?)?
                .whole();
            super::split_through(bytes, inputs, threads, scratch.bytes_mut())?;
        }
        matrix.mark(ByteOrder::Parts);
        Ok(())
    }
}
