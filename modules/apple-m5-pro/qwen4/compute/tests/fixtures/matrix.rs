//! A dense matrix of random weights.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::Shape;

/// Valid blocks of random bits, in the order of the file.
pub fn matrix(shape: Shape) -> Vec<u8> {
    let mut state = 7_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut bytes = Vec::with_capacity(shape.bytes());
    while bytes.len() < shape.bytes() {
        let mut block: Vec<u8> = (0..shape.format.block_bytes())
            .map(|_| (next() >> 20) as u8)
            .collect();
        // Normal F16 scales between 2^-11 and 2^-10.
        let scale = (0x1000 | next() as u16 & 0x03ff).to_le_bytes();
        let value = (next() as i32 as f32 / 2e10).to_le_bytes();
        match shape.format {
            Format::F32 => block.copy_from_slice(&value),
            Format::BF16 => block.copy_from_slice(&value[2..]),
            Format::Q6_K => block[208..].copy_from_slice(&scale),
            Format::Q5_K => {
                block[..2].copy_from_slice(&scale);
                block[2..4].copy_from_slice(&scale);
            }
            _ => block[..2].copy_from_slice(&scale),
        }
        bytes.append(&mut block);
    }
    bytes
}

pub fn decode(shape: Shape, bytes: &[u8]) -> Vec<f32> {
    let mut values = vec![0.0; shape.inputs * shape.outputs];
    shape.format.decode(bytes, &mut values).unwrap();
    values
}
