//! Single-query attention reference for one already selected KV head.

use std::io;

/// Q and K are already normalized and rotated. Provide only the causal prefix
/// (including the current token), packed as one contiguous row per token.
pub fn attention_head(
    query: &[f32],
    gate: &[f32],
    keys: &[f32],
    values: &[f32],
    output: &mut [f32],
) -> io::Result<()> {
    let width = query.len();
    if width == 0
        || output.len() != width
        || gate.len() != width
        || keys.is_empty()
        || keys.len() % width != 0
        || keys.len() != values.len()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid single-query attention shape",
        ));
    }
    let scale = (width as f32).sqrt().recip();
    let scores: Vec<f32> = keys
        .chunks_exact(width)
        .map(|key| query.iter().zip(key).map(|(&q, &k)| q * k).sum::<f32>() * scale)
        .collect();
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    output.fill(0.0);
    for (score, value) in scores.into_iter().zip(values.chunks_exact(width)) {
        let mass = (score - peak).exp();
        total += mass;
        for (out, &element) in output.iter_mut().zip(value) {
            *out += mass * element;
        }
    }
    for (out, &g) in output.iter_mut().zip(gate) {
        let sigmoid = 1.0 / (1.0 + (-g).exp());
        *out = (*out / total) * sigmoid;
    }
    Ok(())
}
