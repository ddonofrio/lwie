//! Scalar reference for the Qwen3.5 recurrent output gate.

use std::io;

/// Apply per-head RMSNorm and elementwise SiLU(z). Norm weights are shared
/// across heads. The result replaces the ungated head activations.
pub fn gate_delta_output(
    output: &mut [f32],
    z: &[f32],
    weights: &[f32],
    epsilon: f32,
) -> io::Result<()> {
    let width = weights.len();
    if width == 0
        || output.is_empty()
        || z.len() != output.len()
        || output.len() % width != 0
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid recurrent output layout",
        ));
    }
    for (head, gate_head) in output.chunks_exact_mut(width).zip(z.chunks_exact(width)) {
        let squares: f32 = head.iter().map(|x| x * x).sum();
        let scale = (squares / width as f32 + epsilon).sqrt().recip();
        for ((value, &gate), &weight) in head.iter_mut().zip(gate_head).zip(weights) {
            let t = (-gate.abs()).exp();
            let silu = (if gate >= 0.0 { gate } else { gate * t }) / (1.0 + t);
            *value = ((*value * scale) * weight) * silu;
        }
    }
    Ok(())
}
