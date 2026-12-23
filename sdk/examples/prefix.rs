//! Compare a follow-up prompt that resumes after a shared prefix with one
//! processed in full, through the public SDK. Supply a JSON array of input
//! IDs, the length of the first prompt, the length of the follow-up, both
//! taken from the start of the array, the output length and the pair count.
//! `control` runs both arms in full to measure the noise. `sampled` uses the
//! model's recommended sampler with a fixed seed. `plain` leaves the
//! prediction head out. Different output fails.
use lwie::{Engine, Result};
use serde_json::{json, Value};
use std::{collections::HashMap, env, fs, time::Instant};

/// Enough IDs for one full block of the widest automatic schedule.
const UNRELATED: usize = 2100;

struct Visit {
    ids: Vec<u32>,
    bytes: Vec<u8>,
    token_ms: Vec<f64>,
    stats: Value,
}

fn visit(engine: &mut Engine, input: &[u32], outputs: usize) -> Result<Visit> {
    let (mut ids, mut bytes) = (Vec::with_capacity(outputs), Vec::new());
    let mut token_ms = Vec::with_capacity(outputs);
    let start = Instant::now();
    let stats = engine.run(&json!({}), input, &mut |id, token| {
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
fn rate(token_ms: &[f64]) -> Option<f64> {
    match token_ms {
        [first, .., last] => Some((token_ms.len() - 1) as f64 * 1e3 / (last - first)),
        _ => None,
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, input, first, follow, outputs, pairs, modes @ ..] = &args[..] else {
        return Err(
            "Use prefix MODEL.gguf INPUT.json FIRST FOLLOW_UP OUTPUTS PAIRS [control] [sampled] [plain]"
                .into(),
        );
    };
    let number = |n: &String| {
        n.parse::<usize>()
            .map_err(|_| format!("Invalid number {n}"))
    };
    let (first, follow) = (number(first)?, number(follow)?);
    let (outputs, pairs) = (number(outputs)?, number(pairs)?);
    let known = ["control", "sampled", "plain"];
    if let Some(mode) = modes.iter().find(|m| !known.contains(&m.as_str())) {
        return Err(format!("Unknown mode {mode}"));
    }
    let [control, sampled, plain] = known.map(|k| modes.iter().any(|m| m == k));
    let input: Vec<u32> = serde_json::from_slice(&fs::read(input).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    if first == 0 || first > follow || follow > input.len() || outputs == 0 {
        return Err("Use 1 <= FIRST <= FOLLOW_UP <= input length and positive outputs".into());
    }
    let unrelated: Vec<u32> = input.iter().rev().take(UNRELATED).copied().collect();
    let mut engine = Engine::discover()?;
    let mut load = if sampled {
        json!({"seed":7})
    } else {
        json!({"temperature":0.0})
    };
    if plain {
        load["mtp_head"] = json!("off");
    }
    let info = engine.load(model, &load)?;
    if sampled && info["settings"]["temperature"].as_f64() == Some(0.) {
        return Err("The model recommends greedy decoding".into());
    }
    let kept = info["settings"]["prefix_snapshots"].clone();
    println!(
        "{}",
        json!({"ready":info["device"],"settings":info["settings"],"module":info["module"],"version":info["version"],
            "control":control,"sampled":sampled,"plain":plain})
    );
    let mut expected: HashMap<&str, (Vec<u32>, Vec<u8>)> = HashMap::new();
    // Mirrored orders spread drift over both arms.
    for (n, baseline) in (0..pairs).flat_map(|n| [(n, n % 2 == 0), (n, n % 2 != 0)]) {
        let (arm, limit) = match (baseline, control) {
            (true, _) => ("full", json!(0)),
            (false, true) => ("full_again", json!(0)),
            (false, false) => ("reuse", kept.clone()),
        };
        // Zero releases the memory of the copies, so `cold` allocates it and
        // `first` finds it in place. Neither shares its start with the prompt
        // before it. The short visit drops the copies `cold` left.
        engine.set(&json!({"prefix_snapshots":0}))?;
        engine.set(&json!({ "prefix_snapshots": limit }))?;
        for (prompt, ids, count) in [
            ("cold", &unrelated[..], 1),
            ("reset", &input[..1], 1),
            ("first", &input[..first], outputs),
            ("follow_up", &input[..follow], outputs),
        ] {
            let v = visit(&mut engine, ids, count)?;
            println!(
                "{}",
                json!({"pair":n,"arm":arm,"prompt":prompt,"first_ms":v.token_ms.first(),"tokens_per_s":rate(&v.token_ms),
                    "cached_tokens":v.stats["cached_tokens"],"device":v.stats["device"],"token_ms":v.token_ms,
                    "ids":v.ids,"bytes":v.bytes})
            );
            let output = (v.ids, v.bytes);
            if *expected.entry(prompt).or_insert_with(|| output.clone()) != output {
                return Err(format!(
                    "Pair {n}: the {arm} arm changed the {prompt} output"
                ));
            }
        }
    }
    assert!(engine.eject());
    Ok(())
}
