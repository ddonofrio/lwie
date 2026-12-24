//! Embed prepared input IDs through the public SDK and report vectors, time,
//! device memory and the greedy output around them.
use lwie::{normalize, Engine, Result};
use serde_json::{json, Value};
use std::fmt::Write;
use std::io::Read;
use std::time::Instant;

fn hex(values: &[f32]) -> String {
    values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .fold(String::new(), |mut out, b| {
            write!(out, "{b:02x}").unwrap();
            out
        })
}

fn main() -> Result<()> {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let job: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let library = job["library"].as_str().ok_or("Pin the native module")?;
    let outputs = job["output_tokens"].as_u64().unwrap_or(32);
    let mut engine = Engine::from_paths([library.into()])?;
    let info = engine.load(
        job["model"].as_str().ok_or("Supply GGUF path")?,
        &json!({"context":job["context_capacity"],"temperature":0.0,"max_tokens":outputs}),
    )?;
    println!(
        "{}",
        json!({"embeddings":info["embeddings"],"module":info["module"],
        "loaded_bytes":info["device"]["metal_bytes"]})
    );
    for file in job["input_files"].as_array().ok_or("Supply input IDs")? {
        let file = file.as_str().ok_or("Supply input IDs")?;
        let ids: Vec<u32> =
            serde_json::from_slice(&std::fs::read(file).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        let generate = |engine: &mut Engine| -> Result<(Vec<u32>, Value)> {
            let mut output = Vec::new();
            let stats = engine.run(&json!({}), &ids, &mut |id, _| {
                output.push(id);
                true
            })?;
            Ok((output, stats["device"]["metal_bytes"].clone()))
        };
        let (before, generation_bytes) = generate(&mut engine)?;
        let mut visits = Vec::new();
        let mut raw = Vec::new();
        for visit in 0..job["visits"].as_u64().unwrap_or(5) {
            let mut vector = Vec::new();
            let start = Instant::now();
            let stats = engine.embed(&json!({"lengths":[ids.len()]}), &ids, &mut |_, values| {
                vector.extend_from_slice(values);
                true
            })?;
            let ns = start.elapsed().as_nanos() as u64;
            visits.push(json!({"ns":ns,"metal_bytes":stats["device"]["metal_bytes"]}));
            if visit == 0 {
                raw = vector;
            } else if hex(&raw) != hex(&vector) {
                return Err(format!("Repeated embeddings of {file} differ"));
            }
        }
        let (after, _) = generate(&mut engine)?;
        let mut unit = raw.clone();
        normalize(&mut unit);
        println!(
            "{}",
            json!({"input":file,"tokens":ids.len(),"visits":visits,
            "generation_bytes":generation_bytes,"generation_unchanged":before == after,
            "raw_hex":hex(&raw),"unit_hex":hex(&unit)})
        );
    }
    engine.eject();
    Ok(())
}
