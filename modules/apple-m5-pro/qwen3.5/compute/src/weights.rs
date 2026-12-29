//! Placement of unmodified GGUF bytes in resident Metal buffers.

use crate::gguf::Tensor;
use std::{collections::HashMap, io};

/// Keep tensor bindings aligned independently of the Q8_0 row stride.
const ALIGNMENT: u64 = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Placement {
    pub buffer: usize,
    pub offset: u64,
    pub source: u64,
    pub len: u64,
}

pub struct WeightPlan<'a> {
    buffers: Vec<u64>,
    placements: HashMap<&'a str, Placement>,
}

impl<'a> WeightPlan<'a> {
    /// Pack in the caller's execution order. Each tensor remains contiguous,
    /// so the shader only needs one weight binding per projection.
    /// Use the selected Metal device's maximum buffer length for the cap.
    pub fn new(
        tensors: impl IntoIterator<Item = &'a Tensor>,
        max_buffer_len: u64,
    ) -> io::Result<Self> {
        fn invalid(message: String) -> io::Error {
            io::Error::new(io::ErrorKind::InvalidInput, message)
        }
        let mut buffers: Vec<u64> = Vec::new();
        let mut placements = HashMap::new();
        for tensor in tensors {
            if tensor.bytes == 0 || tensor.bytes > max_buffer_len {
                return Err(invalid(format!(
                    "Tensor {} does not fit in a Metal buffer",
                    tensor.name
                )));
            }
            if tensor.offset.checked_add(tensor.bytes).is_none() {
                return Err(invalid(format!(
                    "Tensor {} exceeds the source address range",
                    tensor.name
                )));
            }
            let fits = buffers.last().and_then(|&used| {
                let start = used.checked_add(ALIGNMENT - 1)? & !(ALIGNMENT - 1);
                let end = start.checked_add(tensor.bytes)?;
                (end <= max_buffer_len).then_some((start, end))
            });
            let offset = if let Some((offset, end)) = fits {
                let last = buffers.len() - 1;
                buffers[last] = end;
                offset
            } else {
                buffers.push(tensor.bytes);
                0
            };
            let placement = Placement {
                buffer: buffers.len() - 1,
                offset,
                source: tensor.offset,
                len: tensor.bytes,
            };
            if placements.insert(tensor.name.as_str(), placement).is_some() {
                return Err(invalid(format!(
                    "Duplicate resident tensor {}",
                    tensor.name
                )));
            }
        }
        Ok(Self {
            buffers,
            placements,
        })
    }

    pub fn buffer_lengths(&self) -> &[u64] {
        &self.buffers
    }

    pub fn placement(&self, name: &str) -> Option<Placement> {
        self.placements.get(name).copied()
    }
}

/// Copy the exact Q8_0 bytes to contiguous signed-value and scale planes.
pub(crate) fn split_q8_planes(src: &[u8], dst: &mut [u8]) -> io::Result<()> {
    use crate::q8::{Q8_BYTES, Q8_VALUES};
    if src.len() != dst.len() || src.len() % Q8_BYTES != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Q8_0 plane length",
        ));
    }
    let blocks = src.len() / Q8_BYTES;
    let (values, scales) = dst.split_at_mut(blocks * Q8_VALUES);
    copy_q8_planes_grouped(src, values, scales);
    Ok(())
}

fn copy_q8_planes_grouped(src: &[u8], values: &mut [u8], scales: &mut [u8]) {
    use crate::q8::{Q8_BYTES, Q8_VALUES};
    const GROUP: usize = 8;
    const SOURCE_GROUP: usize = Q8_BYTES * GROUP;
    const VALUES_GROUP: usize = Q8_VALUES * GROUP;
    const SCALES_GROUP: usize = 2 * GROUP;
    let whole = src.len() / SOURCE_GROUP;
    for ((input, values_out), scales_out) in src
        .chunks_exact(SOURCE_GROUP)
        .zip(values.chunks_exact_mut(VALUES_GROUP))
        .zip(scales.chunks_exact_mut(SCALES_GROUP))
    {
        let input: &[u8; SOURCE_GROUP] = input.try_into().unwrap();
        let values_out: &mut [u8; VALUES_GROUP] = values_out.try_into().unwrap();
        let mut group = [[0; 2]; GROUP];
        for i in 0..GROUP {
            let at = i * Q8_BYTES;
            let to = i * Q8_VALUES;
            group[i] = [input[at], input[at + 1]];
            values_out[to..to + Q8_VALUES].copy_from_slice(&input[at + 2..at + Q8_BYTES]);
        }
        scales_out.copy_from_slice(group.as_flattened());
    }
    for ((block, value), scale) in src[whole * SOURCE_GROUP..]
        .chunks_exact(Q8_BYTES)
        .zip(values[whole * VALUES_GROUP..].chunks_exact_mut(Q8_VALUES))
        .zip(scales[whole * SCALES_GROUP..].chunks_exact_mut(2))
    {
        scale.copy_from_slice(&block[..2]);
        value.copy_from_slice(&block[2..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_q8_split_preserves_complete_and_partial_groups() {
        use crate::q8::{Q8_BYTES, Q8_VALUES};
        for blocks in [0, 1, 7, 8, 9, 15, 16, 17, 33] {
            let input: Vec<_> = (0..blocks * Q8_BYTES).map(|i| (193 * i) as u8).collect();
            let mut original = vec![0xa7; input.len() + 2];
            let mut grouped = original.clone();
            let split = 1 + blocks * Q8_VALUES;
            let (values, scales) = grouped[1..1 + input.len()].split_at_mut(blocks * Q8_VALUES);
            copy_q8_planes_grouped(&input, values, scales);
            split_q8_planes(&input, &mut original[1..1 + input.len()]).unwrap();
            assert_eq!(grouped, original);
            for (i, q8) in input.chunks_exact(Q8_BYTES).enumerate() {
                let start = 1 + i * Q8_VALUES;
                assert_eq!(&grouped[start..start + Q8_VALUES], &q8[2..]);
                assert_eq!(&grouped[split + 2 * i..split + 2 * i + 2], &q8[..2]);
            }
            assert_eq!(grouped[0], 0xa7);
            assert_eq!(grouped[input.len() + 1], 0xa7);
        }
    }

    #[test]
    fn splits_q8_blocks_without_changing_or_padding_any_bytes() {
        let source: Vec<u8> = (0..68).map(|i| (i * 193) as u8).collect();
        let mut dest = [0; 68];
        split_q8_planes(&source, &mut dest).unwrap();
        assert_eq!(&dest[..32], &source[2..34]);
        assert_eq!(&dest[32..64], &source[36..68]);
        assert_eq!(&dest[64..66], &source[..2]);
        assert_eq!(&dest[66..], &source[34..36]);
        assert!(split_q8_planes(&source[..67], &mut dest).is_err());
        assert!(split_q8_planes(&source[..67], &mut dest[..67]).is_err());
    }
}

#[cfg(feature = "ffn-down-tile")]
pub(crate) fn load_tiled_down(reader: &mut impl io::Read, dest: &mut [u8]) -> io::Result<()> {
    tile_down(
        reader,
        dest,
        crate::qwen35::WIDTH as usize,
        crate::qwen35::FFN as usize / 32,
    )
}

#[cfg(feature = "ffn-down-tile")]
fn tile_down(
    reader: &mut impl io::Read,
    dest: &mut [u8],
    rows: usize,
    blocks: usize,
) -> io::Result<()> {
    use crate::q8::{Q8_BYTES, Q8_VALUES};
    if rows % 4 != 0 || dest.len() != rows * blocks * Q8_BYTES || blocks == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid Q8_0 down projection shape",
        ));
    }
    let (values, scales) = dest.split_at_mut(rows * blocks * Q8_VALUES);
    let mut tile = vec![0; 4 * blocks * Q8_BYTES];
    for g in 0..rows / 4 {
        reader.read_exact(&mut tile)?;
        for row in 0..4 {
            for b in 0..blocks {
                let src = (row * blocks + b) * Q8_BYTES;
                let dst = (g * blocks + b) * 4 + row;
                values[dst * Q8_VALUES..][..Q8_VALUES]
                    .copy_from_slice(&tile[src + 2..][..Q8_VALUES]);
                scales[dst * 2..][..2].copy_from_slice(&tile[src..][..2]);
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "ffn-down-tile"))]
#[test]
fn tiling_preserves_the_signed_bytes_and_scales_of_each_q8_row() {
    let source: Vec<u8> = (0..8 * 3 * 34).map(|i| (i * 193) as u8).collect();
    let mut dest = vec![0; source.len()];
    tile_down(&mut &source[..], &mut dest, 8, 3).unwrap();
    for row in 0..8 {
        for b in 0..3 {
            let at = (row * 3 + b) * 34;
            let block = (row / 4 * 3 + b) * 4 + row % 4;
            assert_eq!(dest[block * 32..][..32], source[at + 2..][..32]);
            assert_eq!(dest[8 * 3 * 32 + block * 2..][..2], source[at..][..2]);
        }
    }
    assert!(tile_down(&mut &source[..source.len() - 1], &mut dest, 8, 3).is_err());
    assert!(tile_down(&mut &source[..], &mut dest, 7, 3).is_err());
}
