//! The conversion of a missing expert on a thread of the host, the arm beside
//! that of the kernel.

use lwie_qwen4_metal::expert::{arrange, Layout, MATRICES};
use lwie_qwen4_metal::expert_store::Place;

const LANES: usize = 32;
/// 256 values of IQ4_XS, and their header and codes.
const BLOCK: usize = 136;
const BLOCKS: usize = 8;
/// 32 rows of down in Q4_K: 512 values each, in two stored blocks.
const DOWN_TILE: usize = 9216;
const DOWN_CODES: usize = 8192;

/// Writes gate or up as `Layout::Columns` has it.
fn columns(stored: &[u8], output: &mut [u8]) {
    let (codes, headers) = output.split_at_mut(stored.len() / BLOCK * 128);
    let tiles = stored.as_chunks::<{ LANES * BLOCKS * BLOCK }>().0.iter();
    for ((stored, codes), headers) in tiles.zip(codes.as_chunks_mut::<{ LANES * BLOCKS * 128 }>().0).zip(headers.as_chunks_mut::<{ LANES * BLOCKS * 8 }>().0) {
        for (at, stored) in stored.as_chunks::<BLOCK>().0.iter().enumerate() {
            let (row, block) = (at / BLOCKS, at % BLOCKS);
            headers[(block * LANES + row) * 8..][..8].copy_from_slice(&stored[..8]);
            for (run, stored) in stored[8..].as_chunks::<32>().0.iter().enumerate() {
                codes[((block * 4 + run) * LANES + row) * 32..][..32].copy_from_slice(stored);
            }
        }
    }
}

/// Writes 32 rows of down as `Layout::Nibbles` has them.
fn nibbles(stored: &[u8; DOWN_TILE], output: &mut [u8; DOWN_TILE]) {
    let (codes, headers) = output.split_at_mut(DOWN_CODES);
    for (at, stored) in stored.as_chunks::<144>().0.iter().enumerate() {
        let (row, block) = (at / 2, at % 2);
        headers[(block * LANES + row) * 16..][..16].copy_from_slice(&stored[..16]);
        for (pair, stored) in stored[16..].as_chunks::<32>().0.iter().enumerate() {
            let group = (block * 8 + pair * 2) * LANES + row;
            for (index, two) in stored.as_chunks::<2>().0.iter().enumerate() {
                codes[group * 16 + index] = two[0] & 15 | two[1] << 4;
                codes[(group + LANES) * 16 + index] = two[0] >> 4 | two[1] & 0xF0;
            }
        }
    }
}

pub fn on_the_host(room: &[u8], place: Place, slot: &mut [u8]) {
    let mut rest = slot;
    for (matrix, (layout, start)) in MATRICES.iter().zip(place).enumerate() {
        let (output, after) = rest.split_at_mut(layout.bytes());
        let stored = &room[start..][..output.len()];
        if matrix < 2 {
            columns(stored, output);
        } else {
            for (stored, output) in stored.as_chunks().0.iter().zip(output.as_chunks_mut().0) {
                nibbles(stored, output);
            }
        }
        rest = after;
    }
}

/// Leaves the slot as it is. The outputs are wrong then, and the time is the
/// least that any other way to convert can reach.
pub fn never(_: &[u8], _: Place, _: &mut [u8]) {}

/// Whether `on_the_host` writes what the reference of the layout does.
pub fn is_right() -> bool {
    let expert: Vec<u8> = (0..MATRICES.iter().map(|matrix| matrix.bytes()).sum::<usize>() as u32)
        .map(|at| (at.wrapping_mul(2_654_435_761) >> 21) as u8).collect();
    let (gate, up) = (MATRICES[0].bytes(), MATRICES[1].bytes());
    let mut slot = vec![0; expert.len()];
    on_the_host(&expert, [0, gate, gate + up], &mut slot);
    arrange(Layout::Tiles, &expert).is_ok_and(|expected| expected == slot)
}
