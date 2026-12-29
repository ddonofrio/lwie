//! Scalar reference for prompt products with int8 operands on both sides (SPLASH-02b).
//! A Q8_0 row keeps its codes. Activations round to int8 with one scale per 64 inputs.
//! Device kernels compare against these functions. No execution path calls them yet.

use crate::q8::{half_to_f32, Q8_BYTES, Q8_VALUES};
use std::io;

/// Inputs that share one activation scale: two Q8_0 blocks.
pub const GROUP: usize = 2 * Q8_VALUES;
/// A group whose largest magnitude is at most this codes as zeros.
pub const FLOOR: f32 = f32::from_bits(0x0d80_0000); // 2^-100

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// One position's activations as int8 codes and a scale per group.
#[derive(Debug, Clone, PartialEq)]
pub struct Int8Row {
    pub codes: Vec<i8>,
    pub scales: Vec<f32>,
}

/// `q = clamp(round_ties_even(x * 127 / m), -127, 127)` with `m` the group's
/// largest magnitude, and scale `m / 127`. A group with a non-finite input
/// takes a NaN scale so the fault reaches the output.
pub fn quantize(input: &[f32]) -> io::Result<Int8Row> {
    if input.is_empty() || input.len() % GROUP != 0 {
        return Err(invalid(
            "Activation width must be a positive multiple of 64",
        ));
    }
    let mut codes = Vec::with_capacity(input.len());
    let mut scales = Vec::with_capacity(input.len() / GROUP);
    for group in input.chunks_exact(GROUP) {
        if group.iter().any(|x| !x.is_finite()) {
            scales.push(f32::NAN);
            codes.extend(std::iter::repeat_n(0, GROUP));
            continue;
        }
        let largest = group.iter().fold(0f32, |m, x| m.max(x.abs()));
        if largest <= FLOOR {
            scales.push(0.0);
            codes.extend(std::iter::repeat_n(0, GROUP));
            continue;
        }
        let inverse = 127.0 / largest;
        scales.push(largest / 127.0);
        codes.extend(
            group
                .iter()
                .map(|x| (x * inverse).round_ties_even().clamp(-127.0, 127.0) as i8),
        );
    }
    Ok(Int8Row { codes, scales })
}

/// The values the codes stand for.
pub fn dequantize(row: &Int8Row) -> Vec<f32> {
    row.codes
        .chunks_exact(GROUP)
        .zip(&row.scales)
        .flat_map(|(group, &s)| group.iter().map(move |&q| f32::from(q) * s))
        .collect()
}

/// One output of the product: per Q8_0 block an exact integer sum of code
/// products, folded as `(activation scale * weight scale) * sum` in f32 in
/// block order.
pub fn dot(packed: &[u8], row: &Int8Row) -> io::Result<f32> {
    let blocks = row.codes.len() / Q8_VALUES;
    if row.scales.len() * GROUP != row.codes.len()
        || blocks.checked_mul(Q8_BYTES) != Some(packed.len())
    {
        return Err(invalid("Int8 operand width mismatch"));
    }
    let mut total = 0f32;
    for (index, (block, codes)) in packed
        .chunks_exact(Q8_BYTES)
        .zip(row.codes.chunks_exact(Q8_VALUES))
        .enumerate()
    {
        let weight_scale = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let sum: i32 = block[2..]
            .iter()
            .zip(codes)
            .map(|(&w, &a)| i32::from(w as i8) * i32::from(a))
            .sum();
        total += row.scales[index / 2] * weight_scale * sum as f32;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q8::Q8Row;

    const ONE: u16 = 0x3c00;
    const HALF: u16 = 0x3800;

    fn inputs(width: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..width)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 6.0
            })
            .collect()
    }

    fn weights(width: usize, seed: u32, scales: &[u16]) -> Vec<u8> {
        let mut state = seed;
        (0..width / Q8_VALUES)
            .flat_map(|block| {
                let mut bytes = scales[block % scales.len()].to_le_bytes().to_vec();
                bytes.extend((0..Q8_VALUES).map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 24) as i8).max(-127) as u8
                }));
                bytes
            })
            .collect()
    }

    #[test]
    fn multiples_of_the_scale_are_coded_exactly() {
        let mut input = vec![0f32; GROUP];
        for (i, x) in input.iter_mut().enumerate() {
            *x = (i as f32 - 32.0) * 0.25;
        }
        input[0] = -127.0 * 0.25;
        input[1] = 127.0 * 0.25;
        let row = quantize(&input).unwrap();
        assert_eq!(row.scales, [0.25]);
        assert_eq!(
            (row.codes[0], row.codes[1], row.codes[2], row.codes[32]),
            (-127, 127, -30, 0)
        );
        assert_eq!(dequantize(&row), input);
    }

    #[test]
    fn halfway_values_round_to_the_even_code() {
        let mut input = vec![0f32; GROUP];
        input[0] = 127.0;
        input[1] = 0.5;
        input[2] = 1.5;
        input[3] = -2.5;
        let row = quantize(&input).unwrap();
        assert_eq!(&row.codes[..4], [127, 0, 2, -2]);
    }

    #[test]
    fn each_group_takes_its_own_scale() {
        let mut input = vec![0f32; 2 * GROUP];
        input[5] = 254.0;
        input[GROUP + 7] = -1.0;
        let row = quantize(&input).unwrap();
        assert_eq!(row.scales, [2.0, 1.0 / 127.0]);
        assert_eq!((row.codes[5], row.codes[GROUP + 7]), (127, -127));
    }

    #[test]
    fn tiny_groups_code_as_zeros_and_faults_as_nan() {
        let mut input = vec![FLOOR; 3 * GROUP];
        input[GROUP] = 1.0;
        input[2 * GROUP + 3] = f32::INFINITY;
        let row = quantize(&input).unwrap();
        assert_eq!(row.scales[0], 0.0);
        assert!(row.codes[..GROUP].iter().all(|&q| q == 0));
        assert_eq!(row.codes[GROUP], 127);
        assert!(row.scales[2].is_nan());
        let packed = weights(3 * GROUP, 1, &[ONE]);
        assert!(dot(&packed, &row).unwrap().is_nan());
        assert_eq!(quantize(&vec![0.0; GROUP]).unwrap().scales, [0.0]);
    }

    #[test]
    fn the_product_matches_the_exact_row_on_coded_inputs() {
        // Codes times a power-of-two scale: the rounding step is the identity
        // and every partial sum is an exact f32.
        let width = 4 * GROUP;
        let mut input = inputs(width, 7);
        for group in input.chunks_exact_mut(GROUP) {
            for x in group.iter_mut() {
                *x = (*x * 20.0).round().clamp(-126.0, 126.0) * 0.125;
            }
            group[0] = 127.0 * 0.125;
        }
        let packed = weights(width, 11, &[ONE, HALF]);
        let row = quantize(&input).unwrap();
        assert_eq!(dequantize(&row), input);
        let exact = Q8Row::new(&packed, width).unwrap().dot(&input).unwrap();
        assert_eq!(dot(&packed, &row).unwrap(), exact);
    }

    #[test]
    fn rounding_error_stays_within_half_a_step_per_input() {
        let width = 4096;
        let input = inputs(width, 3);
        let packed = weights(width, 5, &[ONE, HALF]);
        let row = quantize(&input).unwrap();
        let exact: f64 = packed
            .chunks_exact(Q8_BYTES)
            .zip(input.chunks_exact(Q8_VALUES))
            .map(|(block, x)| {
                let d = f64::from(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
                block[2..]
                    .iter()
                    .zip(x)
                    .map(|(&w, &x)| d * f64::from(w as i8) * f64::from(x))
                    .sum::<f64>()
            })
            .sum();
        let bound: f64 = packed
            .chunks_exact(Q8_BYTES)
            .enumerate()
            .map(|(i, block)| {
                let d = f64::from(half_to_f32(u16::from_le_bytes([block[0], block[1]])));
                let step = f64::from(row.scales[i / 2]);
                block[2..]
                    .iter()
                    .map(|&w| d * f64::from((w as i8).unsigned_abs()) * step * 0.5)
                    .sum::<f64>()
            })
            .sum();
        let got = f64::from(dot(&packed, &row).unwrap());
        assert!(
            (got - exact).abs() <= bound + exact.abs() * 1e-5,
            "{got} {exact} {bound}"
        );
        assert!((got - exact).abs() > 0.0);
    }

    #[test]
    fn shapes_are_checked() {
        assert!(quantize(&[]).is_err());
        assert!(quantize(&[0.0; 32]).is_err());
        let row = quantize(&[1.0; GROUP]).unwrap();
        assert!(dot(&[0; Q8_BYTES], &row).is_err());
    }
}
