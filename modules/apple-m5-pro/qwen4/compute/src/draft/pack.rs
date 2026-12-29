//! The draft's matrices in 4 bits, as Splash rounds them when it loads one.

/// Consecutive inputs of an output that share a factor and an offset.
pub const GROUP: usize = 64;
/// Outputs that the kernels read together.
pub const TILE: usize = 32;
const CODES: usize = TILE * GROUP / 2;
/// A tile's bytes for one group: the codes of each output, then their factors
/// and offsets.
pub const GROUP_BYTES: usize = CODES + TILE * 4;

/// The bytes of a matrix of whole tiles and groups.
pub const fn packed_bytes(outputs: usize, inputs: usize) -> usize {
    outputs / TILE * (inputs / GROUP) * GROUP_BYTES
}

pub fn widen(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

/// To the nearest BF16, ties to even.
pub fn round_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7FFF + (bits >> 16 & 1)) >> 16) as u16
}

/// 64 weights as `factor * code + offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rounded {
    pub codes: [u8; GROUP],
    /// Both in BF16.
    pub factor: u16,
    pub offset: u16,
}

impl Rounded {
    /// The rule of MLX, as Splash repeats it (4250b866,
    /// `runtime/model/GgufPreparation.cpp`, `quantizeGroup`).
    pub fn new(weights: &[f32; GROUP]) -> Self {
        let low = weights.iter().copied().fold(f32::INFINITY, f32::min);
        let high = weights.iter().copied().fold(0.0, f32::max);
        let below = low.abs() > high.abs();
        let step = ((high - low) / 15.0).max(1e-7);
        let (step, edge) = if below { (step, low) } else { (-step, high) };
        // `round` takes halves away from zero.
        let code = (edge / step).round();
        let (step, offset) = if code == 0.0 {
            (step, 0.0)
        } else {
            (edge / code, edge)
        };
        let codes = weights.map(|weight| ((weight - offset) / step).round().clamp(0.0, 15.0) as u8);
        Self {
            codes,
            factor: round_bf16(step),
            offset: round_bf16(offset),
        }
    }

    pub fn value(&self, index: usize) -> f32 {
        f32::from(self.codes[index]) * widen(self.factor) + widen(self.offset)
    }
}

/// Writes one tile. `rows` are its outputs in BF16 bytes, `inputs` values each.
pub fn pack_tile(rows: &[&[u8]; TILE], inputs: usize, output: &mut [u8]) {
    assert!(inputs.is_multiple_of(GROUP) && output.len() == packed_bytes(TILE, inputs));
    for (group, output) in output
        .as_chunks_mut::<GROUP_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let (codes, scales) = output.split_at_mut(CODES);
        let places = codes
            .as_chunks_mut::<{ GROUP / 2 }>()
            .0
            .iter_mut()
            .zip(scales.as_chunks_mut::<4>().0);
        for (row, (codes, scales)) in rows.iter().zip(places) {
            let stored = &row[group * GROUP * 2..][..GROUP * 2];
            let weights = std::array::from_fn(|i| {
                widen(u16::from_le_bytes([stored[2 * i], stored[2 * i + 1]]))
            });
            let rounded = Rounded::new(&weights);
            for (byte, pair) in codes.iter_mut().zip(rounded.codes.as_chunks::<2>().0) {
                *byte = pair[0] | pair[1] << 4;
            }
            scales[..2].copy_from_slice(&rounded.factor.to_le_bytes());
            scales[2..].copy_from_slice(&rounded.offset.to_le_bytes());
        }
    }
}
