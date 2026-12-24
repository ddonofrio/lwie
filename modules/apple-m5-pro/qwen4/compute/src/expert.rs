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
}

impl Layout {
    pub const ALL: [Self; 3] = [Self::File, Self::Planes, Self::Columns];

    pub const fn name(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Planes => "planes",
            Self::Columns => "columns",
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
    if layout == Layout::File {
        output.copy_from_slice(source);
        return;
    }
    let (blocks, block_bytes) = (matrix.blocks(), matrix.format.block_bytes());
    let header = block_bytes - CODES;
    let (codes, headers) = output.split_at_mut(matrix.rows * blocks * CODES);
    for (index, stored) in source.chunks_exact(block_bytes).enumerate() {
        let (stored_header, stored_codes) = stored.split_at(header);
        let (row, block) = (index / blocks, index % blocks);
        let header_index = match layout {
            Layout::Columns => (row / LANES * blocks + block) * LANES + row % LANES,
            _ => index,
        };
        headers[header_index * header..][..header].copy_from_slice(stored_header);
        for (run, bytes) in stored_codes.chunks_exact(RUN).enumerate() {
            let run_index = match layout {
                Layout::Columns => ((row / LANES * blocks + block) * 4 + run) * LANES + row % LANES,
                _ => index * 4 + run,
            };
            codes[run_index * RUN..][..RUN].copy_from_slice(bytes);
        }
    }
}
