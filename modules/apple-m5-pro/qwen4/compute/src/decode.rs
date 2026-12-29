//! Scalar decoders for the nine tensor formats of the Qwen4 file.
//!
//! This is the independent calculation that device kernels are compared with.
//! Every f32 equals the one llama.cpp's `dequantize_row_*` gives at
//! `7b923e60af99239b876f33c192b736623ab573cf`, bit for bit. The layouts and the
//! `IQ4_VALUES` table come from there, under the MIT License in
//! `../THIRD_PARTY_NOTICES.md`.
//!
//! The compute README lists each block layout and size.
//!
//! Scales and minimums are F16. All words are little-endian. The products are
//! exact in f32: a scale has 11 significant bits, and its multiplier and code add
//! at most 13 more. Q4_K and Q5_K round once, in the final subtraction. The
//! result is therefore the same with and without fused multiply-add.

use std::io;
use std::ops::Range;

/// The non-linear 4-bit code values of IQ4_NL and IQ4_XS, `kvalues_iq4nl` in llama.cpp.
pub(crate) const IQ4_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Values in the largest block.
const MAX_BLOCK: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum Format {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_XS,
    IQ4_NL,
}

/// The nearest value of BF16, and of two as near the one that ends in a zero bit, as
/// `bfloat(x)` rounds in Metal.
pub fn to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16
}

pub fn from_bf16(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

fn invalid_input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl Format {
    pub const fn block_values(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q8_0 | Self::IQ4_NL => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ4_XS => MAX_BLOCK,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 => 34,
            Self::IQ4_NL => 18,
            Self::IQ4_XS => 136,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    /// Byte range of consecutive rows, counted from the start of the tensor.
    ///
    /// `width` is the first GGUF dimension. The other dimensions count rows, so
    /// row `r` of matrix `m` in a width × rows × matrices tensor is `m * rows + r`.
    /// A row is a whole number of blocks and rows are stored without gaps.
    pub fn row_bytes(self, width: u64, rows: Range<u64>) -> io::Result<Range<u64>> {
        let block = self.block_values() as u64;
        if width == 0 || !width.is_multiple_of(block) {
            return Err(invalid_input("Row width is not a whole number of blocks"));
        }
        if rows.start > rows.end {
            return Err(invalid_input("Row range is reversed"));
        }
        let row = (width / block).checked_mul(self.block_bytes() as u64);
        let at = |index| {
            row.and_then(|bytes| bytes.checked_mul(index))
                .ok_or_else(|| invalid_input("Row range overflows"))
        };
        Ok(at(rows.start)?..at(rows.end)?)
    }

    /// Decodes whole blocks. `output` holds every value of `packed`.
    pub fn decode(self, packed: &[u8], output: &mut [f32]) -> io::Result<()> {
        if packed.len() / self.block_bytes() * self.block_values() != output.len() {
            return Err(invalid_input("Packed length and output length differ"));
        }
        self.decode_from(packed, 0, output)
    }

    /// Decodes `output.len()` values starting at value `first` of `packed`.
    ///
    /// `packed` begins at a block boundary. `first` and the end can fall inside a block.
    pub fn decode_from(self, packed: &[u8], first: usize, output: &mut [f32]) -> io::Result<()> {
        let (values, bytes) = (self.block_values(), self.block_bytes());
        if !packed.len().is_multiple_of(bytes) {
            return Err(invalid_input(
                "Packed length is not a whole number of blocks",
            ));
        }
        let held = (packed.len() / bytes)
            .checked_mul(values)
            .ok_or_else(|| invalid_input("Packed length overflows"))?;
        if first.checked_add(output.len()).is_none_or(|end| end > held) {
            return Err(invalid_input("Value range extends past the packed blocks"));
        }
        let mut block = [0.0; MAX_BLOCK];
        let mut skip = first % values;
        let mut rest = output;
        for source in packed.chunks_exact(bytes).skip(first / values) {
            if rest.is_empty() {
                break;
            }
            self.decode_block(source, &mut block[..values])?;
            let count = (values - skip).min(rest.len());
            let (now, later) = rest.split_at_mut(count);
            now.copy_from_slice(&block[skip..skip + count]);
            rest = later;
            skip = 0;
        }
        Ok(())
    }

    fn decode_block(self, block: &[u8], output: &mut [f32]) -> io::Result<()> {
        match self {
            Self::F32 => output[0] = f32::from_le_bytes([block[0], block[1], block[2], block[3]]),
            Self::F16 => output[0] = half_to_f32(word(block, 0)),
            Self::BF16 => output[0] = from_bf16(word(block, 0)),
            Self::Q8_0 => {
                let scale = scale(block, 0)?;
                for (out, &code) in output.iter_mut().zip(&block[2..]) {
                    *out = f32::from(code as i8) * scale;
                }
            }
            Self::IQ4_NL => decode_iq4(scale(block, 0)?, &block[2..], output),
            Self::IQ4_XS => {
                let scale = scale(block, 0)?;
                let high = word(block, 2);
                for (j, out) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                    let low = block[4 + j / 2] >> (4 * (j % 2)) & 15;
                    let multiplier = i16::from(low) + ((high >> (2 * j) & 3) << 4) as i16 - 32;
                    decode_iq4(
                        scale * f32::from(multiplier),
                        &block[8 + 16 * j..][..16],
                        out,
                    );
                }
            }
            Self::Q4_K => decode_min(block, None, &block[16..], output)?,
            Self::Q5_K => decode_min(block, Some(&block[16..48]), &block[48..], output)?,
            Self::Q6_K => {
                let scale = scale(block, 208)?;
                for (i, (out, code)) in output.iter_mut().zip(q6_k_codes(block)).enumerate() {
                    let multiplier = block[192 + i / 16] as i8;
                    *out = scale * f32::from(multiplier) * f32::from(code as i8 - 32);
                }
            }
        }
        Ok(())
    }
}

/// The 256 codes of a Q6_K block, from 0 to 63. A weight is proportional to its code minus 32.
pub(crate) fn q6_k_codes(block: &[u8]) -> [u8; MAX_BLOCK] {
    std::array::from_fn(|i| {
        // Each half of the block holds four runs of 32 values. Runs 0
        // and 2 share the bytes of their low bits, as do 1 and 3, and
        // one byte holds the high bits of all four.
        let (half, run, l) = (i / 128, i / 32 % 4, i % 32);
        let low = block[64 * half + 32 * (run % 2) + l] >> (4 * (run / 2)) & 15;
        let high = block[128 + 32 * half + l] >> (2 * run) & 3;
        low | high << 4
    })
}

fn word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// Reads a block's F16 scale. A quantizer writes finite scales only.
pub(crate) fn scale(bytes: &[u8], at: usize) -> io::Result<f32> {
    let half = word(bytes, at);
    if half & 0x7c00 == 0x7c00 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Non-finite block scale",
        ));
    }
    Ok(half_to_f32(half))
}

fn half_to_f32(half: u16) -> f32 {
    let sign = u32::from(half & 0x8000) << 16;
    let exponent = u32::from(half >> 10 & 31);
    let fraction = u32::from(half & 1023);
    match exponent {
        // Zeros and subnormals are exact multiples of 2^-24.
        0 => f32::from_bits(sign | 0x3380_0000) * fraction as f32,
        // Infinities, and NaNs with the quiet bit set as the reference returns them.
        31 => {
            let quiet = if fraction == 0 { 0 } else { 0x0040_0000 };
            f32::from_bits(sign | 0x7f80_0000 | quiet | fraction << 13)
        }
        _ => f32::from_bits(sign | (exponent + 112) << 23 | fraction << 13),
    }
}

/// Sixteen bytes of 4-bit codes: the low halves hold values 0 to 15, the high halves 16 to 31.
fn decode_iq4(scale: f32, codes: &[u8], output: &mut [f32]) {
    let (low, high) = output.split_at_mut(16);
    for ((low, high), &code) in low.iter_mut().zip(high).zip(codes) {
        *low = scale * f32::from(IQ4_VALUES[usize::from(code & 15)]);
        *high = scale * f32::from(IQ4_VALUES[usize::from(code >> 4)]);
    }
}

/// Q4_K and Q5_K: eight sub-blocks of 32 values, each with a 6-bit scale and a 6-bit minimum.
fn decode_min(
    block: &[u8],
    fifth: Option<&[u8]>,
    codes: &[u8],
    output: &mut [f32],
) -> io::Result<()> {
    let (scale, minimum) = (scale(block, 0)?, scale(block, 2)?);
    let packed = &block[4..16];
    for (j, out) in output.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        // The first four pairs lie in the low six bits of bytes 0 to 7. The last
        // four keep their low bits in bytes 8 to 11 and their high bits above the
        // first four.
        let (scale_code, min_code) = if j < 4 {
            (packed[j] & 63, packed[j + 4] & 63)
        } else {
            (
                packed[j + 4] & 15 | packed[j - 4] >> 6 << 4,
                packed[j + 4] >> 4 | packed[j] >> 6 << 4,
            )
        };
        let (scale, minimum) = (scale * f32::from(scale_code), minimum * f32::from(min_code));
        for (l, out) in out.iter_mut().enumerate() {
            let code = codes[32 * (j / 2) + l] >> (4 * (j % 2)) & 15;
            let high = fifth.map_or(0, |bits| (bits[l] >> j & 1) << 4);
            *out = scale * f32::from(code | high) - minimum;
        }
    }
    Ok(())
}
