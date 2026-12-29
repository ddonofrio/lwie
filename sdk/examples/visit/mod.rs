//! One timed request, shared by the prefix examples.
use lwie::Engine;
use serde_json::Value;
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Visit {
    pub ids: Vec<u32>,
    pub bytes: Vec<u8>,
    pub token_ms: Vec<f64>,
    pub stats: Value,
}

/// Run `req` or the IDs of `input` and stop after `outputs` tokens.
pub fn visit(engine: &mut Engine, req: &Value, input: &[u32], outputs: usize) -> Result<Visit> {
    let (mut ids, mut bytes) = (Vec::with_capacity(outputs), Vec::new());
    let mut token_ms = Vec::with_capacity(outputs);
    let start = Instant::now();
    let stats = engine.run(req, input, &mut |id, token| {
        token_ms.push(start.elapsed().as_secs_f64() * 1e3);
        ids.push(id);
        bytes.extend_from_slice(token);
        ids.len() < outputs
    })?;
    Ok(Visit {
        ids,
        bytes,
        token_ms,
        stats,
    })
}

/// Tokens per second after the first one.
pub fn rate(token_ms: &[f64]) -> Option<f64> {
    match token_ms {
        [first, .., last] => Some((token_ms.len() - 1) as f64 * 1e3 / (last - first)),
        _ => None,
    }
}
