//! Scalar references for Qwen3.5 recurrent input preparation.

use std::io;

/// Heads are consecutive, with Q heads followed by K heads.
pub fn normalize_qk(qk: &mut [f32], width: usize, epsilon: f32) -> io::Result<()> {
    if width == 0
        || qk.is_empty()
        || qk.len() % width != 0
        || qk.len() / width % 2 != 0
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid Q/K shape or epsilon",
        ));
    }
    for head in qk.chunks_exact_mut(width) {
        let squared: f32 = head.iter().map(|x| x * x).sum();
        let scale = (squared + epsilon).sqrt().recip();
        for x in head {
            *x *= scale;
        }
    }
    Ok(())
}

/// Returns (log decay, beta). The GGUF A tensor already stores negative A.
pub fn delta_gate(alpha: f32, dt_bias: f32, a: f32, beta_logit: f32) -> (f32, f32) {
    let x = alpha + dt_bias;
    let softplus = x.max(0.0) + (-x.abs()).exp().ln_1p();
    let t = (-beta_logit.abs()).exp();
    let beta = if beta_logit >= 0.0 {
        1.0 / (1.0 + t)
    } else {
        t / (1.0 + t)
    };
    (softplus * a, beta)
}
