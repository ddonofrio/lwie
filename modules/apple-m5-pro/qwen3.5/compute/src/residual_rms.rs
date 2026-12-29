//! Qwen3.5 residual and normalization dispatch, with a CPU correctness oracle.
use crate::{
    metal::{Encoder, Kernel, Slice},
    qwen35::WIDTH,
};
use std::io;

const CHANNELS: usize = WIDTH as usize;
pub const THREADS: u32 = 256;

/// Bind a distinct normalized output and distinct weight vector. When a
/// residual is supplied, the kernel updates hidden in place and normalizes
/// those same values. The caller owns dependencies before and after the call.
pub fn encode(
    encoder: &mut impl Encoder,
    hidden: Slice,
    residual: Option<Slice>,
    weights: Slice,
    normalized: Slice,
    epsilon: f32,
) -> io::Result<()> {
    verify_epsilon(epsilon)?;
    let mut params = [0; 8];
    params[..4].copy_from_slice(&epsilon.to_le_bytes());
    params[4..].copy_from_slice(&(residual.is_some() as u32).to_le_bytes());
    encoder.dispatch(
        Kernel::ResidualRms,
        1,
        THREADS,
        &[hidden, residual.unwrap_or(hidden), weights, normalized],
        Some((4, &params)),
    )
}

/// Independent scalar calculation for small fixtures and parity checks.
pub fn reference(
    hidden: &mut [f32],
    residual: Option<&[f32]>,
    weights: &[f32],
    normalized: &mut [f32],
    epsilon: f32,
) -> io::Result<()> {
    verify_epsilon(epsilon)?;
    if hidden.len() != CHANNELS
        || weights.len() != CHANNELS
        || normalized.len() != CHANNELS
        || residual.is_some_and(|values| values.len() != CHANNELS)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid residual normalization shape",
        ));
    }
    if let Some(residual) = residual {
        for (x, y) in hidden.iter_mut().zip(residual) {
            *x += *y;
        }
    }
    let mean_square = hidden.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / CHANNELS as f64;
    let scale = (mean_square + epsilon as f64).sqrt().recip() as f32;
    for ((out, &x), &weight) in normalized.iter_mut().zip(hidden.iter()).zip(weights) {
        *out = (x * scale) * weight;
    }
    Ok(())
}

fn verify_epsilon(epsilon: f32) -> io::Result<()> {
    if epsilon.is_finite() && epsilon > 0.0 {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid RMS epsilon",
        ))
    }
}
