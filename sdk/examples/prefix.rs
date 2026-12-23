//! Compare a follow-up prompt that resumes after a shared prefix with one
//! processed in full, through the public SDK. Supply a JSON array of input
//! IDs, the length of the first prompt, the length of the follow-up, both
//! taken from the start of the array, the output length and the pair count.
use lwie::{Engine, Result};
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

struct Visit {
    first_ms: f64,
    ids: Vec<u32>,
    bytes: Vec<u8>,
    stats: Value,
}

fn visit(engine: &mut Engine, input: &[u32], outputs: usize) -> Result<Visit> {
    let (mut first_ms, mut ids, mut bytes) = (0., Vec::with_capacity(outputs), Vec::new());
    let start = Instant::now();
    let stats = engine.run(&json!({}), input, &mut |id, token| {
        if ids.is_empty() {
            first_ms = start.elapsed().as_secs_f64() * 1e3;
        }
        ids.push(id);
        bytes.extend_from_slice(token);
        ids.len() < outputs
    })?;
    Ok(Visit {
        first_ms,
        ids,
        bytes,
        stats,
    })
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, input, numbers @ ..] = &args[..] else {
        return Err("Use prefix MODEL.gguf INPUT.json FIRST FOLLOW_UP OUTPUTS PAIRS".into());
    };
    let numbers: Vec<usize> = numbers
        .iter()
        .map(|n| n.parse().map_err(|_| format!("Invalid number {n}")))
        .collect::<Result<_>>()?;
    let [first, follow, outputs, pairs] = numbers[..] else {
        return Err("Supply the two lengths, the output length and the pair count".into());
    };
    let input: Vec<u32> = serde_json::from_slice(&fs::read(input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if first == 0 || first > follow || follow > input.len() || outputs == 0 {
        return Err("Use 1 <= FIRST <= FOLLOW_UP <= input length and positive outputs".into());
    }
    let mut engine = Engine::discover()?;
    let info = engine.load(model, &json!({"temperature":0.0}))?;
    let kept = info["settings"]["prefix_snapshots"].clone();
    println!(
        "{}",
        json!({"ready":info["device"],"settings":info["settings"],"module":info["module"],"version":info["version"]})
    );
    // Mirrored orders spread drift over both arms.
    for (n, full) in (0..pairs).flat_map(|n| [(n, n % 2 == 0), (n, n % 2 != 0)]) {
        let limit = if full { json!(0) } else { kept.clone() };
        // Releasing the copies makes the first prompt run in full in both arms.
        engine.set(&json!({"prefix_snapshots":0}))?;
        visit(&mut engine, &input[..1], 1)?;
        engine.set(&json!({ "prefix_snapshots": limit }))?;
        let before = visit(&mut engine, &input[..first], outputs)?;
        let after = visit(&mut engine, &input[..follow], outputs)?;
        for (prompt, v) in [("first", before), ("follow_up", after)] {
            println!(
                "{}",
                json!({"pair":n,"arm":if full {"full"} else {"reuse"},"prompt":prompt,"first_ms":v.first_ms,
                "cached_tokens":v.stats["cached_tokens"],"device":v.stats["device"],"ids":v.ids,"bytes":v.bytes})
            );
        }
    }
    assert!(engine.eject());
    Ok(())
}
