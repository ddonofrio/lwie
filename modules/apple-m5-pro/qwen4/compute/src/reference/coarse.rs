//! Reads the Q8_0 matrices of the trunk's blocks with fewer bits, to measure what
//! the model loses. The journal entry is QWEN4-63. The engine does not use this.

use super::weights::Weights;
use crate::decode::Format;
use crate::gguf::Tensor;
use crate::qwen4::{Layer, Mixer};
use std::io;
use std::str::FromStr;

/// Weights that share a scale, as in Q8_0.
const GROUP: usize = 32;
/// Groups whose scales and minimums share a pair of F16 values, as in Q4_K and Q5_K.
const GROUPS: usize = 8;

/// Matrices of one use in the 40 blocks of the trunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// The output of the attention and of the recurrent step.
    Outputs,
    /// The first half of each stream mix, with its inject rows.
    Mixes,
    /// Queries, keys and values of the attention.
    Attention,
    SharedExpert,
    /// The two gates of the recurrent step, 4 MB in all.
    Gates,
}

impl Family {
    pub const ALL: [Self; 5] = [Self::Outputs, Self::Mixes, Self::Attention, Self::SharedExpert, Self::Gates];

    /// The matrices of this family in one block.
    pub(super) fn tensors<'a>(self, layer: &Layer<'a>) -> Vec<&'a Tensor> {
        match (self, &layer.mixer) {
            (Self::Outputs, Mixer::Attention(attention)) => vec![attention.output],
            (Self::Outputs, Mixer::Recurrent(recurrent)) => vec![recurrent.output],
            (Self::Mixes, _) => vec![layer.mixer_mix.down, layer.expert_mix.down],
            (Self::Attention, Mixer::Attention(attention)) => vec![attention.q, attention.k, attention.v],
            (Self::SharedExpert, _) => vec![layer.experts.shared_gate, layer.experts.shared_up, layer.experts.shared_down],
            (Self::Gates, Mixer::Recurrent(recurrent)) => vec![recurrent.beta_alpha],
            (Self::Attention, Mixer::Recurrent(_)) | (Self::Gates, Mixer::Attention(_)) => Vec::new(),
        }
    }
}

/// How a matrix loses bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// Each code keeps its first bits, rounded to the nearest and to the even one
    /// between two. The scales stay.
    Drop { bits: u32 },
    /// Scales and minimums are fitted again to the decoded weights as llama.cpp
    /// makes Q4_K (4 bits) and Q5_K (5 bits). With 6 bits the fit is that of Q5_K.
    Fit { bits: u32 },
}

/// Which matrices lose bits and how, written `outputs+mixes:drop6` or `all:fit4`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Coarser {
    pub families: Vec<Family>,
    pub way: Way,
}

impl FromStr for Coarser {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let fail = || format!("{text} is not FAMILY+FAMILY:WAY, with outputs, mixes, attention, shared, gates or all, \
                               and drop4, drop6, fit4, fit5 or fit6");
        let (families, way) = text.split_once(':').ok_or_else(fail)?;
        let way = match way {
            "drop4" => Way::Drop { bits: 4 },
            "drop6" => Way::Drop { bits: 6 },
            "fit4" => Way::Fit { bits: 4 },
            "fit5" => Way::Fit { bits: 5 },
            "fit6" => Way::Fit { bits: 6 },
            _ => return Err(fail()),
        };
        let families = if families == "all" {
            Family::ALL.to_vec()
        } else {
            families.split('+').map(|family| match family {
                "outputs" => Ok(Family::Outputs),
                "mixes" => Ok(Family::Mixes),
                "attention" => Ok(Family::Attention),
                "shared" => Ok(Family::SharedExpert),
                "gates" => Ok(Family::Gates),
                _ => Err(fail()),
            }).collect::<Result<_, _>>()?
        };
        Ok(Self { families, way })
    }
}

/// 32 weights of `scale * code - minimum`.
#[derive(Debug, Clone, Copy, Default)]
struct Group {
    scale: f32,
    minimum: f32,
    codes: [i8; GROUP],
}

/// A whole matrix with fewer bits.
#[derive(Debug)]
pub(super) struct Matrix(Vec<Group>);

impl Matrix {
    pub fn new(weights: &Weights, tensor: &Tensor, way: Way) -> io::Result<Self> {
        let width = tensor.dimensions[0] as usize;
        if tensor.format != Format::Q8_0 || !width.is_multiple_of(GROUP * GROUPS) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                format!("Tensor {} is not Q8_0 with rows of whole blocks of 256", tensor.name)));
        }
        let rows = tensor.dimensions[1..].iter().product::<u64>() as usize;
        let mut groups = vec![Group::default(); rows * width / GROUP];
        let share = rows.div_ceil(weights.threads()).max(1);
        std::thread::scope(|scope| {
            let handles: Vec<_> = groups.chunks_mut(share * width / GROUP).enumerate()
                .map(|(index, groups)| scope.spawn(move || {
                    let mut values = vec![0.0; width];
                    for (row, groups) in groups.chunks_exact_mut(width / GROUP).enumerate() {
                        match way {
                            Way::Drop { bits } => drop_bits(weights.packed(tensor, index * share + row, 1)?, bits, groups),
                            Way::Fit { bits } => {
                                weights.rows(tensor, index * share + row, &mut values)?;
                                for (values, groups) in values.as_chunks::<{ GROUP * GROUPS }>().0.iter()
                                    .zip(groups.as_chunks_mut::<GROUPS>().0) {
                                    fit(values, bits, groups);
                                }
                            }
                        }
                    }
                    Ok(())
                }))
                .collect();
            handles.into_iter().try_for_each(|handle| handle.join().expect("a worker does not panic"))
        }).map(|()| Self(groups))
    }

    /// Writes whole rows. `first` counts weights from the start of the matrix.
    pub fn read(&self, first: usize, output: &mut [f32]) -> io::Result<()> {
        let groups = self.0.get(first / GROUP..(first + output.len()) / GROUP)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "Rows extend past the tensor"))?;
        for (group, output) in groups.iter().zip(output.as_chunks_mut::<GROUP>().0) {
            for (value, &code) in output.iter_mut().zip(&group.codes) {
                *value = group.scale * f32::from(code) - group.minimum;
            }
        }
        Ok(())
    }
}

/// `packed` holds Q8_0 blocks: an F16 scale and 32 codes.
fn drop_bits(packed: &[u8], bits: u32, groups: &mut [Group]) {
    let step = f32::from(1_u8 << (8 - bits));
    let highest = f32::from(1_i8 << (bits - 1));
    for (block, group) in packed.as_chunks::<34>().0.iter().zip(groups) {
        let scale = crate::decode::half_to_f32(u16::from_le_bytes([block[0], block[1]]));
        // A power of two times an F16 value is exact.
        group.scale = scale * step;
        group.minimum = 0.0;
        for (short, &code) in group.codes.iter_mut().zip(&block[2..]) {
            let nearest = (f32::from(code as i8) / step).round_ties_even();
            *short = nearest.clamp(-highest, highest - 1.0) as i8;
        }
    }
}

/// `quantize_row_q4_K_ref` and `quantize_row_q5_K_ref` of llama.cpp's `ggml-quants.c`
/// at `7b923e60af99239b876f33c192b736623ab573cf`, under the MIT License in
/// `../../THIRD_PARTY_NOTICES.md`.
fn fit(values: &[f32; GROUP * GROUPS], bits: u32, groups: &mut [Group; GROUPS]) {
    const LEVELS: f32 = 63.0;
    let highest = ((1_u32 << bits) - 1) as f32;
    let (start, tries) = if bits == 4 { (-1.0, 20) } else { (-0.5, 15) };
    for (values, group) in values.as_chunks::<GROUP>().0.iter().zip(groups.iter_mut()) {
        *group = fit_group(values, highest, start, tries);
    }
    let shared = |pick: fn(&Group) -> f32| groups.iter().map(pick).fold(0.0, f32::max);
    let (scale, minimum) = (shared(|group| group.scale), shared(|group| group.minimum));
    let level = |value: f32, most: f32| {
        let inverse = if most > 0.0 { LEVELS / most } else { 0.0 };
        (inverse * value).round_ties_even().min(LEVELS)
    };
    let (scale_step, minimum_step) = (to_half(scale / LEVELS), to_half(minimum / LEVELS));
    for (values, group) in values.as_chunks::<GROUP>().0.iter().zip(groups) {
        group.scale = scale_step * level(group.scale, scale);
        group.minimum = minimum_step * level(group.minimum, minimum);
        if group.scale != 0.0 {
            for (code, value) in group.codes.iter_mut().zip(values) {
                *code = ((value + group.minimum) / group.scale).round_ties_even().clamp(0.0, highest) as i8;
            }
        }
    }
}

/// `make_qkx2_quants`: the scale and the minimum with the least weighted square
/// error among `tries + 1` starting scales, each one solved again for its codes.
fn fit_group(values: &[f32; GROUP], highest: f32, start: f32, tries: u32) -> Group {
    let square: f32 = values.iter().map(|value| value * value).sum();
    let typical = (square / GROUP as f32).sqrt();
    let weights = values.map(|value| typical + value.abs());
    let mut least = values.iter().copied().fold(f32::INFINITY, f32::min).min(0.0);
    let most = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if most == least {
        return Group { scale: 0.0, minimum: -least, codes: [0; GROUP] };
    }
    let total: f32 = weights.iter().sum();
    let total_x: f32 = weights.iter().zip(values).map(|(weight, value)| weight * value).sum();
    let codes = |inverse: f32, least: f32| {
        values.map(|value| (inverse * (value - least)).round_ties_even().clamp(0.0, highest))
    };
    let error = |codes: &[f32; GROUP], scale: f32, least: f32| -> f32 {
        codes.iter().zip(values).zip(&weights).map(|((code, value), weight)| {
            let difference = scale * code + least - value;
            weight * (difference * difference)
        }).sum()
    };
    let inverse = highest / (most - least);
    let mut scale = 1.0 / inverse;
    let mut best = codes(inverse, least);
    let mut best_error = error(&best, scale, least);
    for step in 0..=tries {
        let tried = codes((start + 0.1 * step as f32 + highest) / (most - least), least);
        let (mut sum, mut squares, mut products) = (0.0_f32, 0.0_f32, 0.0_f32);
        for ((code, value), weight) in tried.iter().zip(values).zip(&weights) {
            sum += weight * code;
            squares += weight * code * code;
            products += weight * code * value;
        }
        let divisor = total * squares - sum * sum;
        if divisor > 0.0 {
            let mut new_scale = (total * products - total_x * sum) / divisor;
            let mut new_least = (squares * total_x - sum * products) / divisor;
            if new_least > 0.0 {
                new_least = 0.0;
                new_scale = products / squares;
            }
            let new_error = error(&tried, new_scale, new_least);
            if new_error < best_error {
                (best, best_error, scale, least) = (tried, new_error, new_scale, new_least);
            }
        }
    }
    Group { scale, minimum: -least, codes: best.map(|code| code as i8) }
}

/// The nearest F16 value of a positive number below 65,504.
fn to_half(value: f32) -> f32 {
    const SMALLEST: f32 = 1.0 / (1 << 24) as f32;
    let exponent = (value.to_bits() >> 23) as i32 - 127;
    let quantum = 2.0_f32.powi(exponent - 10).max(SMALLEST);
    (value / quantum).round_ties_even() * quantum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weights of many sizes from splitmix64, so that every branch of the fit is met.
    fn weights(groups: usize) -> Vec<f32> {
        let mut state = 7_u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            ((z ^ (z >> 27)) >> 40) as f32 / (1 << 24) as f32
        };
        (0..groups).flat_map(|group| {
            let (size, shift) = (0.001 + next() * 0.05, if group % 5 == 0 { 0.5 } else { -0.5 });
            let values: Vec<f32> = (0..GROUP)
                .map(|_| if group % 11 == 3 { 0.0 } else { (next() + if group % 3 == 0 { shift } else { -0.5 }) * size })
                .collect();
            values
        }).collect()
    }

    fn fitted(values: &[f32], bits: u32) -> Vec<f32> {
        let mut groups = vec![Group::default(); values.len() / GROUP];
        for (values, groups) in values.as_chunks::<{ GROUP * GROUPS }>().0.iter().zip(groups.as_chunks_mut().0) {
            fit(values, bits, groups);
        }
        let mut output = vec![0.0; values.len()];
        Matrix(groups).read(0, &mut output).unwrap();
        output
    }

    #[test]
    fn dropped_bits_round_to_the_nearest_code() {
        let mut block = [0_u8; 34];
        block[..2].copy_from_slice(&0x3800_u16.to_le_bytes()); // 0.5
        for (code, byte) in [0, 1, 2, 3, 5, 6, 7, 127, -1, -2, -6, -127, -128, 8, 24].into_iter().zip(&mut block[2..]) {
            *byte = code as i8 as u8;
        }
        let read = |bits| {
            let mut groups = [Group::default()];
            drop_bits(&block, bits, &mut groups);
            let mut output = [0.0; GROUP];
            Matrix(groups.to_vec()).read(0, &mut output).unwrap();
            output.map(|value| value / 0.5)
        };
        assert_eq!(read(6)[..15], [0.0, 0.0, 0.0, 4.0, 4.0, 8.0, 8.0, 124.0, 0.0, 0.0, -8.0, -128.0, -128.0, 8.0, 24.0]);
        assert_eq!(read(4)[..15], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 112.0, 0.0, 0.0, 0.0, -128.0, -128.0, 0.0, 32.0]);
    }

    #[test]
    fn fits_are_closer_with_more_bits() {
        let values = weights(64 * GROUPS);
        let error = |bits| {
            let squares: f64 = values.iter().zip(fitted(&values, bits)).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            (squares / values.iter().map(|value| f64::from(value * value)).sum::<f64>()).sqrt()
        };
        let (four, five, six) = (error(4), error(5), error(6));
        assert!(four < 0.06 && five < 0.55 * four && six < 0.55 * five, "{four} {five} {six}");
    }

    #[test]
    fn a_replaced_matrix_gives_its_own_rows() {
        const ROWS: usize = 7;
        let width = GROUP * GROUPS;
        let mut file = vec![9_u8; 5];
        for block in 0..ROWS * GROUPS {
            file.extend((0x3000 + 40 * block as u16).to_le_bytes());
            file.extend((0..GROUP).map(|index| (37 * index + 11 * block) as u8));
        }
        let path = std::env::temp_dir().join(format!("lwie-qwen4-coarse-{}", std::process::id()));
        std::fs::write(&path, &file).unwrap();
        let mut weights = Weights::open(&[&path]).unwrap();
        std::fs::remove_file(&path).unwrap();
        let tensor = Tensor {
            name: "blk.0.attn_k.weight".into(),
            dimensions: vec![width as u64, ROWS as u64],
            format: Format::Q8_0,
            part: 0,
            offset: 5,
            bytes: file.len() as u64 - 5,
        };
        let exact = weights.whole(&tensor).unwrap();
        let matrices = [Way::Drop { bits: 6 }, Way::Fit { bits: 4 }]
            .map(|way| Matrix::new(&weights, &tensor, way).unwrap());
        for matrix in matrices {
            weights.replace(&tensor, matrix);
            let coarse = weights.whole(&tensor).unwrap();
            for ((exact, coarse), row) in exact.chunks_exact(width).zip(coarse.chunks_exact(width)).zip(0..) {
                let most = exact.iter().fold(0.0_f32, |most, value| most.max(value.abs()));
                assert!(exact != coarse);
                assert!(exact.iter().zip(coarse).all(|(a, b)| (a - b).abs() < 0.09 * most), "row {row}");
                let mut alone = vec![0.0; width];
                weights.rows(&tensor, row, &mut alone).unwrap();
                assert_eq!(alone, coarse);
            }
        }
    }

    #[test]
    fn halves_are_f16_values() {
        for value in [0.0, 1e-9, 3.3e-8, 1e-6, 6.1e-5, 0.000_123, 0.1, 1.0, 1.9999, 3.7] {
            let half = to_half(value);
            assert!((half - value).abs() <= (value / 2048.0).max(1.0 / (1 << 25) as f32), "{value} {half}");
            assert_eq!(to_half(half), half);
        }
    }

    #[test]
    fn options_name_families_and_a_way() {
        assert_eq!("all:fit4".parse(), Ok(Coarser { families: Family::ALL.to_vec(), way: Way::Fit { bits: 4 } }));
        assert_eq!("outputs+shared:drop6".parse(),
            Ok(Coarser { families: vec![Family::Outputs, Family::SharedExpert], way: Way::Drop { bits: 6 } }));
        for wrong in ["all", "all:drop5", "head:fit4", ":fit4"] {
            assert!(wrong.parse::<Coarser>().is_err(), "{wrong}");
        }
    }
}
