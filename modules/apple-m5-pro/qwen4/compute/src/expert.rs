//! The bytes of one routed expert and the orders in memory that the expert pass is measured with.
//!
//! An expert is three matrices, one after another: gate and up, 512 rows of
//! 2,048 inputs in IQ4_XS, and down, 2,048 rows of 512 inputs in Q4_K. Both
//! formats store 256 inputs as a header and 128 bytes of codes. Every order here
//! holds the same bytes, so none changes how many experts fit in memory.

use crate::decode::Format;
use crate::qwen4::{EXPERT_WIDTH, WIDTH};
use std::io;

/// Bytes of codes in a block of IQ4_XS or Q4_K.
const CODES: usize = 128;
/// Bytes of codes that hold 64 consecutive inputs, in both formats.
const RUN: usize = 32;
/// Rows that `Layout::Columns` interleaves, one for each lane of a SIMD group.
const LANES: usize = 32;

/// One matrix of an expert.
#[derive(Debug, Clone, Copy)]
pub struct Matrix {
    pub format: Format,
    pub inputs: usize,
    pub rows: usize,
}

impl Matrix {
    const fn blocks(self) -> usize {
        self.inputs / self.format.block_values()
    }

    pub const fn bytes(self) -> usize {
        self.rows * self.blocks() * self.format.block_bytes()
    }
}

/// Gate, up and down, in stored order.
pub const MATRICES: [Matrix; 3] = [
    Matrix { format: Format::IQ4_XS, inputs: WIDTH as usize, rows: EXPERT_WIDTH as usize },
    Matrix { format: Format::IQ4_XS, inputs: WIDTH as usize, rows: EXPERT_WIDTH as usize },
    Matrix { format: Format::Q4_K, inputs: EXPERT_WIDTH as usize, rows: WIDTH as usize },
];

pub const BYTES: usize = MATRICES[0].bytes() + MATRICES[1].bytes() + MATRICES[2].bytes();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// The file's own order: each row's blocks, a header before its codes.
    File,
    /// All codes of a matrix, then all its headers, both in the file's order.
    Planes,
    /// 32 rows side by side. Codes are ordered by row tile, block, run of 64
    /// inputs and row. The headers follow, by row tile, block and row.
    Columns,
    /// The file's order for gate and up. In down, 32 rows side by side with the
    /// 32 codes of a group in 16 consecutive bytes, the even input in the low
    /// half: by group and row. The headers of those rows follow, by block and
    /// row, so each 32 rows fill the bytes that they have in the file.
    Nibbles,
    /// `Columns` for gate and up, `Nibbles` for down.
    Tiles,
}

impl Layout {
    pub const ALL: [Self; 5] = [Self::File, Self::Planes, Self::Columns, Self::Nibbles, Self::Tiles];

    pub const fn name(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Planes => "planes",
            Self::Columns => "columns",
            Self::Nibbles => "nibbles",
            Self::Tiles => "tiles",
        }
    }
}

/// Writes an expert in `layout` from its bytes in the file's order.
pub fn arrange(layout: Layout, expert: &[u8]) -> io::Result<Vec<u8>> {
    if expert.len() != BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Expert has another size"));
    }
    let mut output = vec![0; BYTES];
    let mut base = 0;
    for matrix in MATRICES {
        let range = base..base + matrix.bytes();
        arrange_matrix(layout, matrix, &expert[range.clone()], &mut output[range.clone()]);
        base = range.end;
    }
    Ok(output)
}

fn arrange_matrix(layout: Layout, matrix: Matrix, source: &[u8], output: &mut [u8]) {
    let layout = match layout {
        Layout::Nibbles if matrix.format != Format::Q4_K => Layout::File,
        Layout::Tiles if matrix.format != Format::Q4_K => Layout::Columns,
        Layout::Tiles => Layout::Nibbles,
        _ => layout,
    };
    if layout == Layout::File {
        output.copy_from_slice(source);
        return;
    }
    let (blocks, block_bytes) = (matrix.blocks(), matrix.format.block_bytes());
    let header = block_bytes - CODES;
    if layout == Layout::Nibbles {
        let tile_bytes = LANES * blocks * block_bytes;
        for (source, output) in source.chunks_exact(tile_bytes).zip(output.chunks_exact_mut(tile_bytes)) {
            arrange_nibbles(blocks, header, source, output);
        }
        return;
    }
    let (codes, headers) = output.split_at_mut(matrix.rows * blocks * CODES);
    for (index, stored) in source.chunks_exact(block_bytes).enumerate() {
        let (stored_header, stored_codes) = stored.split_at(header);
        let (row, block) = (index / blocks, index % blocks);
        let header_index = match layout {
            Layout::Columns => (row / LANES * blocks + block) * LANES + row % LANES,
            _ => index,
        };
        headers[header_index * header..][..header].copy_from_slice(stored_header);
        for (run, bytes) in stored_codes.as_chunks::<RUN>().0.iter().enumerate() {
            let run_index = match layout {
                Layout::Columns => ((row / LANES * blocks + block) * 4 + run) * LANES + row % LANES,
                _ => index * 4 + run,
            };
            codes[run_index * RUN..][..RUN].copy_from_slice(bytes);
        }
    }
}

/// Writes 32 rows of Q4_K, which keeps two groups in 32 bytes: one in the low
/// halves and one in the high ones.
fn arrange_nibbles(blocks: usize, header: usize, source: &[u8], output: &mut [u8]) {
    let (codes, headers) = output.split_at_mut(LANES * blocks * CODES);
    for (index, stored) in source.chunks_exact(header + CODES).enumerate() {
        let (stored_header, stored_codes) = stored.split_at(header);
        let (row, block) = (index / blocks, index % blocks);
        headers[(block * LANES + row) * header..][..header].copy_from_slice(stored_header);
        for group in 0..8 {
            let start = ((block * 8 + group) * LANES + row) * RUN / 2;
            for (pair, out) in codes[start..][..RUN / 2].iter_mut().enumerate() {
                let code = |input: usize| stored_codes[group / 2 * RUN + input] >> (4 * (group % 2)) & 15;
                *out = code(2 * pair) | code(2 * pair + 1) << 4;
            }
        }
    }
}

/// Writes a matrix of the shared expert, in Q8_0, with 32 rows side by side. Codes
/// are ordered by row tile, group of 32 inputs and row, and in a group inputs
/// 4 c to 4 c + 3 stand before 16 + 4 c to 19 + 4 c, as the matrix units take them.
/// The scales follow all codes in the same order. The size stays that of the file.
pub fn arrange_shared(matrix: Matrix, source: &[u8]) -> io::Result<Vec<u8>> {
    if matrix.format != Format::Q8_0 || !matrix.rows.is_multiple_of(LANES) || source.len() != matrix.bytes() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Not a matrix of the shared expert"));
    }
    let (groups, block_bytes) = (matrix.blocks(), matrix.format.block_bytes());
    let mut output = vec![0; source.len()];
    let (codes, scales) = output.split_at_mut(matrix.rows * groups * LANES);
    for (index, stored) in source.chunks_exact(block_bytes).enumerate() {
        let (row, group) = (index / groups, index % groups);
        let at = (row / LANES * groups + group) * LANES + row % LANES;
        let (scale, values) = stored.split_at(2);
        scales[at * 2..][..2].copy_from_slice(scale);
        for (word, bytes) in codes[at * LANES..][..LANES].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            bytes.copy_from_slice(&values[word % 2 * 16 + word / 2 * 4..][..4]);
        }
    }
    Ok(output)
}
