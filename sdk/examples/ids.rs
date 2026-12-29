//! Continue sequences of token IDs, for a comparison with another route to the
//! same engine. `ids MODEL.gguf SEQUENCES COUNT SEED [SETTINGS.json]` takes a file with
//! a line of IDs for each prompt and prints a JSON line for each reply.
//! `benchmarks/tools/routes.py` compares the lines.
use lwie::Engine;
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, sequences, count, seed, rest @ ..] = args.as_slice() else {
        return Err("Use ids MODEL.gguf SEQUENCES COUNT SEED [SETTINGS.json]".into());
    };
    let number = |text: &str| text.parse::<u64>().map_err(|e| format!("{text}: {e}"));
    let read = |path: &str| fs::read_to_string(path).map_err(|e| format!("{path}: {e}"));
    let mut settings = match rest.first() {
        Some(path) => serde_json::from_str(&read(path)?)?,
        None => json!({}),
    };
    settings["max_tokens"] = json!(number(count)?);
    settings["seed"] = json!(number(seed)?);
    let mut engine = Engine::discover()?;
    let info = engine.load(model, &settings)?;
    eprintln!("{}", info["device"]);
    for (index, line) in read(sequences)?.lines().enumerate() {
        let prompt = line
            .split_whitespace()
            .map(|id| number(id).map(|id| id as u32))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut reply = Vec::new();
        let mut times = Vec::new();
        let start = Instant::now();
        let stats = engine.run(&json!({}), &prompt, &mut |id, _| {
            times.push(start.elapsed().as_secs_f64());
            reply.push(id);
            true
        })?;
        let first = times.first().copied().unwrap_or_default();
        let last = times.last().copied().unwrap_or_default();
        println!(
            "{}",
            json!({"route":"sdk","prompt":index,"reply":reply,"first_seconds":first,"seconds":last - first,
                "finish_reason":stats["finish_reason"],"speculation":stats.get("speculation").unwrap_or(&Value::Null)})
        );
    }
    engine.eject();
    Ok(())
}
