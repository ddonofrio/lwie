//! Replay requests on one loaded model and record every token and its time.
//! `replay MODEL.gguf REQUESTS.json LOAD.json` takes an array of SDK request
//! objects and the load settings. `cancel_after` in a request cancels it after
//! that many tokens. It serves the array twice and prints one JSON
//! line per request. Every prompt runs in full unless the load settings name
//! `prefix_snapshots`.
use lwie::Engine;
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn read(path: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("Use replay MODEL.gguf REQUESTS.json LOAD.json".into());
    }
    let requests = read(&args[1])?;
    let requests = requests.as_array().ok_or("Supply an array of requests")?;
    let mut engine = Engine::discover()?;
    let start = Instant::now();
    let mut load = read(&args[2])?;
    if load.get("prefix_snapshots").is_none() {
        load["prefix_snapshots"] = json!(0);
    }
    let info = engine.load(&args[0], &load)?;
    println!(
        "{}",
        json!({"load_ms":start.elapsed().as_millis() as u64,"ready":info["device"],"settings":info["settings"]})
    );
    for visit in ["first", "reset"] {
        for (index, request) in requests.iter().enumerate() {
            let (mut ids, mut times, mut bytes) = (Vec::new(), Vec::new(), Vec::new());
            let cancel = request["cancel_after"].as_u64();
            let start = Instant::now();
            let stats = engine.run(request, &[], &mut |id, token| {
                times.push(start.elapsed().as_nanos() as u64);
                ids.push(id);
                bytes.extend_from_slice(token);
                cancel != Some(ids.len() as u64)
            })?;
            println!(
                "{}",
                json!({"visit":visit,"request":index,"elapsed_ns":start.elapsed().as_nanos() as u64,
                    "times_ns":times,"ids":ids,"bytes":bytes,"stats":stats})
            );
        }
    }
    engine.eject();
    Ok(())
}
