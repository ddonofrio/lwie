//! Public SDK adapter for the external benchmark runner.
use lwie::Engine;
use serde_json::{json, Value};
use std::fmt::Write;
use std::io::Read;
use std::path::PathBuf;

/// The clock of `now`, which other processes of the host can read too.
#[cfg(unix)]
const CLOCK: &str = "CLOCK_MONOTONIC";
#[cfg(windows)]
const CLOCK: &str = "QueryPerformanceCounter";

#[cfg(unix)]
fn now() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the OS writes a timespec to a valid local variable.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) },
        0
    );
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

#[cfg(windows)]
fn now() -> u64 {
    #[link(name = "kernel32")]
    extern "system" {
        fn QueryPerformanceCounter(count: *mut i64) -> i32;
        fn QueryPerformanceFrequency(frequency: *mut i64) -> i32;
    }
    let (mut count, mut frequency) = (0, 0);
    // SAFETY: the OS writes one integer to each valid local variable.
    let read = unsafe {
        QueryPerformanceFrequency(&mut frequency) != 0 && QueryPerformanceCounter(&mut count) != 0
    };
    assert!(read);
    (i128::from(count) * 1_000_000_000 / i128::from(frequency)) as u64
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn input(job: &Value) -> Result<Vec<u32>> {
    if job["concurrency"] != 1
        || (job["mtp"] != false
            && (job["draft_depth"] != 4 || job["draft_model"]["path"].as_str().is_none()))
        || job["decoding"] != "greedy"
    {
        return Err(
            "This adapter measures one greedy sequence, optionally with a four-token MTP head"
                .into(),
        );
    }
    let file = job["input_files"][0].as_str().ok_or("Supply input IDs")?;
    let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(file)?)?;
    if job["input_tokens"] != ids.len() {
        return Err("Input length mismatch".into());
    }
    Ok(ids)
}

fn main() -> Result<()> {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text)?;
    let job: Value = serde_json::from_str(&text)?;
    let ids = input(&job)?;
    let explicit = job["explicit"] == true;
    let mut args = if explicit {
        job["options"].clone()
    } else {
        json!({})
    };
    let n = job["output_tokens"].as_u64().ok_or("Output budget")? as usize;
    let mtp = job["mtp"] == true;
    // The plain arm keeps the module default unless its options pin `mtp_head`.
    if mtp {
        args["mtp_head"] = job["draft_model"]["path"].clone();
    }
    args["context"] = job["context_capacity"].clone();
    args["max_tokens"] = json!(n);
    args["temperature"] = json!(0.0);
    args["seed"] = job["generation"]["seed"].clone();
    let module = PathBuf::from(
        job["libraries"][0]
            .as_str()
            .ok_or("Pin the native module")?,
    );
    let load = now();
    let mut engine = Engine::from_paths([module])?;
    let mut info = engine.load(job["model"].as_str().ok_or("Supply GGUF path")?, &args)?;
    let load_ns = now() - load;
    // Both visits process the whole prompt. Earlier modules lack the option.
    if info["options"].get("prefix_snapshots").is_some() {
        info = engine.set(&json!({"prefix_snapshots":0}))?;
    }
    let mut options = json!({});
    for (key, spec) in info["options"]
        .as_object()
        .ok_or("Missing module descriptor")?
    {
        if spec["owner"] == "module" && key != "context" && !(mtp && key == "mtp_head") {
            options[key] = info["settings"][key].clone();
        }
    }
    let generation = json!({"profile":info["profile"],"sampler_order":["greedy"],"parameters":{"temperature":info["settings"]["temperature"]},"seed":info["settings"]["seed"],"stopping":"eog-or-budget"});
    // The standard module drafts by default when it finds a head.
    let adaptive = !mtp && info["device"]["speculation"]["enabled"] == true;
    let observed = json!({"options":options,"decoding":"greedy","generation":generation,"draft_model":job["draft_model"],"draft_depth":if mtp {4} else {0},
        "clock":CLOCK,"selection":if explicit {"explicit"} else {"automatic"},
        "configuration":job["configuration"],"settings":info["settings"],"module":info["module"],"ready":info["device"],
        "dispatch":{"batch":"module-selected","microbatch":"module-selected","threads":1,"cache_precision":"f16","prefill":info["settings"]["prefill"],"prefix_reuse":false,"lookup":adaptive,"speculation":if adaptive {"adaptive"} else {"off"}}});
    for reset in [false, true] {
        let mut output = Vec::with_capacity(n);
        let mut bytes = Vec::with_capacity(n * 8);
        let mut times = Vec::with_capacity(n);
        let req = json!({"native_timing":true});
        let start = now();
        let stats = engine.run(&req, &ids, &mut |id, token| {
            times.push(now());
            output.push(id);
            bytes.extend_from_slice(token);
            true
        })?;
        let end = now();
        let native = &stats["native_timing"];
        let mut hex = String::with_capacity(2 * bytes.len());
        for v in bytes {
            write!(hex, "{v:02x}").unwrap();
        }
        let mut request = json!({"request_id":"r0","arrival_ns":start,
            "prefill_start_ns":native["prefill_start_ns"],"prefill_end_ns":native["prefill_end_ns"],
            "first_token_ns":times.first(),"last_token_ns":times.last(),"delivery_end_ns":end,
            "actual_input":stats["prompt_tokens"],"actual_output":stats["completion_tokens"],
            "context_capacity":stats["device"]["context"],"occupied_at_first":stats["prompt_tokens"],
            "cache_hits":stats["cached_tokens"].as_u64().unwrap_or(0),"token_times_ns":times});
        let enabled = stats["mtp_steps"].is_array();
        if enabled {
            request["mtp_steps"] = stats["mtp_steps"].clone();
        }
        if enabled != mtp {
            return Err("MTP activation differs from request".into());
        }
        println!(
            "{}",
            json!({"visit":if reset {"reset"}else{"first"},"batch_start_ns":start,"batch_end_ns":end,
            "requests":[request],"outputs":[{"ids":output,"bytes_hex":hex}],"clock_origin":"host monotonic",
            "load_ns":(!reset).then_some(load_ns),"reset_ns":native["reset_ns"],"mtp_enabled":enabled,
            "gpu_allocated_bytes":stats["device"]["metal_bytes"],"observed":observed})
        );
    }
    engine.eject();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_clock_counts_nanoseconds_forward() {
        let (start, elapsed) = (now(), std::time::Instant::now());
        std::thread::sleep(std::time::Duration::from_millis(20));
        let (measured, reference) = (now() - start, elapsed.elapsed().as_nanos() as u64);
        assert!(measured.abs_diff(reference) < 10_000_000);
    }
    #[test]
    fn rejects_multiple_sequences_and_draft_requests_before_loading() {
        for (c, m) in [(2, false), (1, true)] {
            assert!(input(&json!({"concurrency":c,"mtp":m,"decoding":"greedy"}))
                .unwrap_err()
                .to_string()
                .contains("one greedy sequence"));
        }
    }
}
