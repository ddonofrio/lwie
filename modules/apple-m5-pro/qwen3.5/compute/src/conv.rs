//! Scalar reference for the recurrent layer's four-tap causal convolution.

use std::io;

/// Read old samples in chronological order, emit SiLU activations in place,
/// and preserve the current raw sample for the next token. History is
/// [slot][channel] with three zero-initialized slots. Weights are [channel][tap].
pub fn convolve_silu(
    qkv: &mut [f32],
    history: &mut [f32],
    weights: &[f32],
    oldest_slot: usize,
) -> io::Result<()> {
    let channels = qkv.len();
    if channels == 0
        || oldest_slot >= 3
        || channels.checked_mul(3) != Some(history.len())
        || channels.checked_mul(4) != Some(weights.len())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid convolution buffers",
        ));
    }
    let middle_slot = (oldest_slot + 1) % 3;
    let latest_slot = (oldest_slot + 2) % 3;
    for (channel, sample) in qkv.iter_mut().enumerate() {
        let oldest = oldest_slot * channels + channel;
        let filter = &weights[channel * 4..][..4];
        let raw = *sample;
        let sum = history[oldest] * filter[0]
            + history[middle_slot * channels + channel] * filter[1]
            + history[latest_slot * channels + channel] * filter[2]
            + raw * filter[3];
        history[oldest] = raw;
        *sample = sum / (1.0 + (-sum).exp());
    }
    Ok(())
}
