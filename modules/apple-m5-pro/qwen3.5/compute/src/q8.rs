//! Scalar Q8_0 reference for embedding reads and Metal correctness fixtures.
//! The inference backend should keep weights packed instead of decoding matrices.

use std::io;

pub const Q8_VALUES: usize = 32;
pub const Q8_BYTES: usize = 2 + Q8_VALUES;

pub struct Q8Row<'a> {
    packed: &'a [u8],
    width: usize,
}

pub(crate) fn half_to_f32(value: u16) -> f32 {
    let sign = (u32::from(value) & 0x8000) << 16;
    let exponent = u32::from((value >> 10) & 31);
    let fraction = u32::from(value & 1023);
    if exponent == 0 {
        // Subnormals are exact multiples of 2^-24.
        return f32::from_bits(sign | 0x33800000) * fraction as f32;
    }
    f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13))
}

impl<'a> Q8Row<'a> {
    pub fn new(packed: &'a [u8], width: usize) -> io::Result<Self> {
        if width == 0
            || width % Q8_VALUES != 0
            || (width / Q8_VALUES).checked_mul(Q8_BYTES) != Some(packed.len())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid Q8_0 row shape",
            ));
        }
        if packed
            .chunks_exact(Q8_BYTES)
            .any(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 == 0x7c00)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Non-finite Q8_0 scale",
            ));
        }
        Ok(Self { packed, width })
    }

    fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.packed.chunks_exact(Q8_BYTES).flat_map(|block| {
            let scale = half_to_f32(u16::from_le_bytes([block[0], block[1]]));
            block[2..]
                .iter()
                .map(move |&code| (code as i8) as f32 * scale)
        })
    }

    fn check_width(&self, len: usize) -> io::Result<()> {
        if len != self.width {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Q8_0 operand width mismatch",
            ));
        }
        Ok(())
    }

    pub fn decode_into(&self, output: &mut [f32]) -> io::Result<()> {
        self.check_width(output.len())?;
        output
            .iter_mut()
            .zip(self.values())
            .for_each(|(out, value)| *out = value);
        Ok(())
    }

    pub fn dot(&self, input: &[f32]) -> io::Result<f32> {
        self.check_width(input.len())?;
        Ok(self
            .values()
            .zip(input)
            .map(|(weight, input)| weight * input)
            .sum())
    }
}
