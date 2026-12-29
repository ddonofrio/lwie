//! Measure two loaded visits through the public SDK. Supply a JSON array
//! of input IDs and the expected output IDs as separate files.
use lwie::Engine;
use serde_json::json;
use std::{env, fs, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn ids(path: &str) -> Result<Vec<u32>> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("Use measure MODEL.gguf INPUT.json EXPECTED.json".into());
    }
    let input = ids(&args[1])?;
    let expected = ids(&args[2])?;
    let mut engine = Engine::discover()?;
    let info = engine.load(
        &args[0],
        &json!({"temperature":0.0,"max_tokens":expected.len(),"prefix_snapshots":0}),
    )?;
    println!(
        "{}",
        json!({"ready":info["device"],"settings":info["settings"],"module":info["module"]})
    );
    for visit in ["first", "reset"] {
        let mut output = Vec::with_capacity(expected.len());
        let mut times = Vec::with_capacity(expected.len());
        let mut bytes = Vec::with_capacity(expected.len() * 8);
        let request = json!({});
        let start = Instant::now();
        let stats = engine.run(&request, &input, &mut |id, token| {
            times.push(start.elapsed().as_nanos() as u64);
            output.push(id);
            bytes.extend_from_slice(token);
            true
        })?;
        let elapsed = start.elapsed().as_nanos() as u64;
        println!(
            "{}",
            json!({"visit":visit,"elapsed_ns":elapsed,"times_ns":times,"ids":output,"bytes":bytes,"stats":stats})
        );
        if output != expected {
            let first = output
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap_or(output.len().min(expected.len()));
            return Err(format!("{visit} diverged at output index {first}").into());
        }
    }
    assert!(engine.eject());
    Ok(())
}
