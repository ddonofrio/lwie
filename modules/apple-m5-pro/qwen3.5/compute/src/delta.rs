//! Single-token, single-head Gated DeltaNet reference for Qwen3.5.

use std::io;

/// State is laid out as [value channel][key channel]. Query and key have
/// already been L2-normalized; log_decay and beta are the transformed gates.
pub fn delta_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    log_decay: f32,
    beta: f32,
    out: &mut [f32],
) -> io::Result<()> {
    let width = q.len();
    if width == 0
        || k.len() != width
        || v.len() != width
        || out.len() != width
        || width.checked_mul(width) != Some(state.len())
        || !log_decay.is_finite()
        || log_decay > 0.0
        || !(0.0..=1.0).contains(&beta)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid delta step shape or gates",
        ));
    }
    let decay = log_decay.exp();
    let scale = (width as f32).sqrt().recip();

    for ((row, &value), output) in state.chunks_exact_mut(width).zip(v).zip(out) {
        let prediction: f32 = row.iter().zip(k).map(|(&s, &k)| (s * decay) * k).sum();
        let delta = (value - prediction) * beta;
        let mut projected = 0.0;
        for ((entry, &k), &q) in row.iter_mut().zip(k).zip(q) {
            *entry = k.mul_add(delta, *entry * decay);
            projected += *entry * q;
        }
        *output = projected * scale;
    }
    Ok(())
}
