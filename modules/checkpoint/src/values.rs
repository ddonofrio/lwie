//! Numbers of a checkpoint to FP32, and FP32 to the blocks of Q8_0.

use crate::{invalid, safetensors::Dtype};
use std::io;

pub const BLOCK: usize = 32;
pub const BLOCK_BYTES: usize = 34;

fn f16_to_f32(value: u16) -> f32 {
    let sign = (u32::from(value) & 0x8000) << 16;
    let (exponent, fraction) = (u32::from(value >> 10) & 31, u32::from(value) & 1023);
    match exponent {
        // Subnormals are exact multiples of 2^-24.
        0 => f32::from_bits(sign | 0x3380_0000) * fraction as f32,
        31 => f32::from_bits(sign | 0x7f80_0000 | fraction << 13),
        _ => f32::from_bits(sign | (exponent + 112) << 23 | fraction << 13),
    }
}

/// Rounds to the nearest FP16, and to the even one of two equally near.
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude >= 0x4780_0000 {
        // 65536 and up, infinity and NaN.
        return sign
            | if magnitude > 0x7f80_0000 {
                0x7e00
            } else {
                0x7c00
            };
    }
    if magnitude < 0x3880_0000 {
        // Below 2^-14 the result counts steps of 2^-24. The product is exact.
        let steps = f32::from_bits(magnitude) * 16_777_216.;
        return sign | steps.round_ties_even() as u16;
    }
    let (kept, rest) = (magnitude >> 13, magnitude & 0x1fff);
    let up = rest > 0x1000 || rest == 0x1000 && kept & 1 == 1;
    sign | (kept + u32::from(up) - (112 << 10)) as u16
}

/// Widens little-endian numbers. `input` holds as many as `output`.
pub fn widen(dtype: Dtype, input: &[u8], output: &mut [f32]) {
    match dtype {
        Dtype::F32 => {
            for (out, b) in output.iter_mut().zip(input.as_chunks::<4>().0) {
                *out = f32::from_le_bytes(*b);
            }
        }
        Dtype::BF16 => {
            for (out, b) in output.iter_mut().zip(input.as_chunks::<2>().0) {
                *out = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
            }
        }
        Dtype::F16 => {
            for (out, b) in output.iter_mut().zip(input.as_chunks::<2>().0) {
                *out = f16_to_f32(u16::from_le_bytes(*b));
            }
        }
        Dtype::U32 => unreachable!("packed codes have their own reader"),
    }
}

/// The weights of one row in MLX's affine quantization: `scale * code + bias`, with one scale and
/// one bias for each group. The codes are a stream of `bits` each, the lowest bits first.
pub fn affine(codes: &[u8], bits: usize, scales: &[f32], biases: &[f32], output: &mut [f32]) {
    let group = output.len() / scales.len();
    let groups = output
        .chunks_exact_mut(group)
        .zip(scales.iter().zip(biases));
    for (g, (output, (scale, bias))) in groups.enumerate() {
        // A group is a multiple of 8 codes, so it starts at a whole byte.
        let codes = &codes[g * group * bits / 8..][..group * bits / 8];
        if bits == 8 {
            for (out, &code) in output.iter_mut().zip(codes) {
                *out = scale * f32::from(code) + bias;
            }
            continue;
        }
        let mask = (1u32 << bits) - 1;
        let (mut held, mut count, mut codes) = (0u32, 0, codes.iter());
        for out in output {
            while count < bits {
                held |= u32::from(*codes.next().expect("whole groups")) << count;
                count += 8;
            }
            *out = scale * (held & mask) as f32 + bias;
            held >>= bits;
            count -= bits;
        }
    }
}

/// Quantizes as `quantize_row_q8_0_ref` of ggml does, so weights that come from the same
/// publication give the bytes that its GGUF has.
pub fn quantize(values: &[f32], output: &mut [u8]) -> io::Result<()> {
    for (values, output) in values
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<BLOCK_BYTES>().0)
    {
        if !values.iter().fold(true, |all, v| all & v.is_finite()) {
            return Err(invalid("A weight is not a finite number"));
        }
        let largest = values.iter().fold(0f32, |most, v| most.max(v.abs()));
        let scale = largest / 127.;
        let inverse = if scale == 0. { 0. } else { 1. / scale };
        output[..2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
        for (out, value) in output[2..].iter_mut().zip(values) {
            *out = (value * inverse).round() as i8 as u8;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_keeps_every_number_and_rounds_ties_to_even() {
        for half in 0..=u16::MAX {
            let wide = f16_to_f32(half);
            if !wide.is_nan() {
                assert_eq!(f32_to_f16(wide), half);
            }
        }
        for low in 0..0x7bffu16 {
            let (a, b) = (f16_to_f32(low), f16_to_f32(low + 1));
            // The middle is exact in FP32.
            let even = low + (low & 1);
            assert_eq!(f32_to_f16((a + b) / 2.), even);
            assert_eq!(f32_to_f16(((a + b) / 2.).next_down()), low);
            assert_eq!(f32_to_f16(((a + b) / 2.).next_up()), low + 1);
        }
        assert_eq!(f32_to_f16(65_519.), 0x7bff);
        assert_eq!(f32_to_f16(65_520.), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
    }

    #[test]
    fn blocks_follow_the_reference_quantizer() {
        let mut values = [0f32; 64];
        values[0] = -127.;
        values[1] = 126.5; // Away from zero, not to even.
        values[2] = -0.5;
        values[3] = 0.49;
        let mut out = [0xa5; 68];
        quantize(&values, &mut out).unwrap();
        assert_eq!(out[..2], 0x3c00u16.to_le_bytes()); // 1.0
        assert_eq!(
            out[2..6].iter().map(|b| *b as i8).collect::<Vec<_>>(),
            [-127, 127, -1, 0]
        );
        assert!(out[6..].iter().all(|b| *b == 0));
        values[40] = f32::NAN;
        assert!(quantize(&values, &mut out).is_err());
        values[40] = f32::INFINITY;
        assert!(quantize(&values, &mut out).is_err());
    }

    #[test]
    fn packed_codes_of_every_width_follow_the_formula() {
        for bits in [2, 3, 4, 5, 6, 8] {
            let codes: Vec<u32> = (0..64).map(|i| (i * 37 + 11) % (1 << bits)).collect();
            // An independent packer: bit `b` of code `i` is bit `i * bits + b` of the row.
            let mut packed = vec![0u8; 64 * bits / 8];
            for (i, code) in codes.iter().enumerate() {
                for b in 0..bits {
                    packed[(i * bits + b) / 8] |= ((code >> b & 1) as u8) << ((i * bits + b) % 8);
                }
            }
            let (scales, biases) = ([0.5, -0.25], [-3., 7.]);
            let mut out = [0f32; 64];
            affine(&packed, bits, &scales, &biases, &mut out);
            for (i, value) in out.iter().enumerate() {
                assert_eq!(
                    *value,
                    scales[i / 32] * codes[i] as f32 + biases[i / 32],
                    "{bits} bits, {i}"
                );
            }
        }
    }
}
