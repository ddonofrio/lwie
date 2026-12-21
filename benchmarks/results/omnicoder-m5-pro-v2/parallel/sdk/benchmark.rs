//! Public SDK adapter for the external benchmark runner.
use lwie::{Engine, Result};
use serde_json::{json, Value};
use std::fmt::Write;
use std::io::{Read, Write as _};
use std::path::PathBuf;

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

const OUTPUT_TOKENS: usize = 1024;
const TOKEN_BITS: u32 = 24;
const TOKEN_ID_MASK: u32 = (1 << TOKEN_BITS) - 1;

fn job_shape(job: &Value) -> Result<(usize, usize, usize, bool)> {
    let shape = (
        job["concurrency"].as_u64(),
        job["input_tokens"].as_u64(),
        job["context_capacity"].as_u64(),
    );
    let (sequences, prompt_tokens, capacity) = match shape {
        (Some(c @ (1 | 2)), Some(50_000), Some(51_200)) => (c as usize, 50_000, 51_200),
        (Some(c @ (1 | 2 | 4 | 8)), Some(10_000), Some(12_288)) => (c as usize, 10_000, 12_288),
        _ => return Err("Supply 1–2 lanes at 50K or 1, 2, 4, or 8 lanes at 10K".into()),
    };
    if job["decoding"] != "greedy" || job["output_tokens"] != OUTPUT_TOKENS {
        return Err("Use greedy decoding with a 1,024-token budget".into());
    }
    let mtp = job["mtp"].as_bool().ok_or("Set MTP explicitly")?;
    let draft = &job["draft_model"];
    if mtp {
        if job["draft_depth"] != 4 || draft["path"].as_str().filter(|s| !s.is_empty()).is_none() {
            return Err("Supply a four-token MTP head".into());
        }
    } else if job["draft_depth"] != 0 || !draft.is_null() {
        return Err("Disable the draft depth and model when MTP is off".into());
    }
    Ok((sequences, prompt_tokens, capacity, mtp))
}

fn read_ids(file: &str) -> Result<Vec<u32>> {
    let data = std::fs::read(file).map_err(|e| e.to_string())?;
    serde_json::from_slice(&data).map_err(|e| e.to_string().into())
}

fn input(
    job: &Value,
    sequences: usize,
    prompt_tokens: usize,
    mut read: impl FnMut(&str) -> Result<Vec<u32>>,
) -> Result<Vec<u32>> {
    let files = job["input_files"].as_array().ok_or("Supply input fixtures")?;
    if files.len() != sequences {
        return Err("Supply one input file per sequence".into());
    }
    let mut ids = Vec::with_capacity(sequences * prompt_tokens);
    for fixture in files {
        let path = fixture.as_str().ok_or("Supply an input file path")?;
        let lane = read(path)?;
        if lane.len() != prompt_tokens {
            return Err("Input length mismatch".into());
        }
        if ids.chunks_exact(prompt_tokens).any(|prior| prior == lane.as_slice()) {
            return Err("Supply independent input sequences".into());
        }
        ids.extend(lane);
    }
    Ok(ids)
}

#[derive(Default)]
struct Lane {
    ids: Vec<u32>,
    bytes: Vec<u8>,
    times: Vec<u64>,
    delivery_end_ns: Option<u64>,
}

impl Lane {
    fn new() -> Self {
        Self {
            ids: Vec::with_capacity(OUTPUT_TOKENS),
            bytes: Vec::with_capacity(OUTPUT_TOKENS * 8),
            times: Vec::with_capacity(OUTPUT_TOKENS),
            delivery_end_ns: None,
        }
    }
}

fn append_token(
    lanes: &mut [Lane],
    tagged_id: u32,
    token: &[u8],
    at: u64,
) -> std::result::Result<(), &'static str> {
    let index = (tagged_id >> TOKEN_BITS) as usize;
    let lane = lanes.get_mut(index).ok_or("Native callback emitted an unknown lane")?;
    if lane.ids.len() == OUTPUT_TOKENS {
        return Err("Native callback exceeded the lane output budget");
    }
    lane.ids.push(tagged_id & TOKEN_ID_MASK);
    lane.bytes.extend_from_slice(token);
    lane.times.push(at);
    if lane.ids.len() == OUTPUT_TOKENS {
        lane.delivery_end_ns = Some(now());
    }
    Ok(())
}

fn report_lane(
    index: usize,
    output: &Lane,
    stats: &Value,
    prompt_tokens: usize,
    capacity: usize,
    (start, end): (u64, u64),
    mtp: bool,
) -> Result<(Value, Value)> {
    let first = *output.times.first().ok_or("A lane emitted no tokens")?;
    let last = *output.times.last().ok_or("A lane emitted no tokens")?;
    let delivery_end = output.delivery_end_ns.ok_or("A lane did not deliver the full output budget")?;
    let occupied = stats["occupied_at_first"].as_u64().ok_or("Missing native occupancy")?;
    if stats["prompt_tokens"] != prompt_tokens || stats["completion_tokens"] != output.ids.len()
        || occupied != prompt_tokens as u64
    {
        return Err("Native lane counts differ from the request or callback".into());
    }
    let prefill_start = stats["prefill_start_ns"].as_u64().ok_or("Missing lane prefill start")?;
    let prefill_end = stats["prefill_end_ns"].as_u64().ok_or("Missing lane prefill end")?;
    if !(start <= prefill_start && prefill_start < prefill_end
        && prefill_end <= first && first <= last && last <= delivery_end && delivery_end <= end)
    {
        return Err("Native lane timestamps disagree with the callback or batch clock".into());
    }
    let steps = &stats["mtp_steps"];
    if (mtp && !steps.is_array()) || (!mtp && !steps.is_null()) {
        return Err("MTP activation differs from request".into());
    }
    let mut hex = String::with_capacity(2 * output.bytes.len());
    for byte in &output.bytes {
        write!(hex, "{byte:02x}").unwrap();
    }
    let mut request = json!({
        "request_id":format!("r{index}"),"arrival_ns":start,
        "prefill_start_ns":prefill_start,"prefill_end_ns":prefill_end,
        "first_token_ns":first,"last_token_ns":last,"delivery_end_ns":delivery_end,
        "actual_input":prompt_tokens,"actual_output":output.ids.len(),
        "context_capacity":capacity,"occupied_at_first":occupied,
        "cache_hits":0,"token_times_ns":&output.times,
    });
    if mtp {
        request["mtp_steps"] = steps.clone();
    }
    Ok((request, json!({"ids":&output.ids,"bytes_hex":hex})))
}

fn main() -> Result<()> {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .map_err(|e| e.to_string())?;
    let job: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let (sequences, prompt_tokens, capacity, mtp) = job_shape(&job)?;
    let ids = input(&job, sequences, prompt_tokens, read_ids)?;
    let explicit = job["explicit"] == true;
    let mut args = if explicit {
        job["options"].clone()
    } else {
        json!({})
    };
    if mtp {
        args["mtp_head"] = job["draft_model"]["path"].clone();
    }
    args["context"] = job["context_capacity"].clone();
    args["sequences"] = job["concurrency"].clone();
    args["max_tokens"] = json!(OUTPUT_TOKENS);
    args["temperature"] = json!(0.0);
    args["seed"] = job["generation"]["seed"].clone();
    let module = PathBuf::from(
        job["libraries"][0]
            .as_str()
            .ok_or("Pin the native module")?,
    );
    let load = now();
    let mut engine = Engine::from_paths([module])?;
    let info = engine.load(job["model"].as_str().ok_or("Supply GGUF path")?, &args)?;
    let load_ns = now() - load;
    let mut options = json!({});
    for (key, spec) in info["options"]
        .as_object()
        .ok_or("Missing module descriptor")?
    {
        if spec["owner"] == "module" && !matches!(key.as_str(), "context" | "sequences" | "mtp_head") {
            options[key] = info["settings"][key].clone();
        }
    }
    let generation = json!({"profile":info["profile"],"sampler_order":["greedy"],"parameters":{"temperature":info["settings"]["temperature"]},"seed":info["settings"]["seed"],"stopping":"eog-or-budget"});
    let observed = json!({"options":options,"decoding":"greedy","generation":generation,"draft_model":job["draft_model"],"draft_depth":if mtp {4} else {0},
        "clock":"CLOCK_MONOTONIC","selection":if explicit {"explicit"} else {"automatic"},
        "configuration":job["configuration"],"settings":info["settings"],"module":info["module"],"ready":info["device"],
        "dispatch":{"batch":"module-selected","microbatch":"module-selected","threads":1,"cache_precision":"f16","prefill":info["settings"]["prefill"],"prefix_reuse":false,"lookup":false,"speculation":"off"}});
    for reset in [false, true] {
        let mut lanes: Vec<_> = (0..sequences).map(|_| Lane::new()).collect();
        let mut callback_error = None;
        let req = json!({"native_timing":true});
        let start = now();
        let native_result = engine.run(&req, &ids, &mut |id, token| {
            let at = now();
            if let Err(error) = append_token(&mut lanes, id, token, at) {
                callback_error = Some(error);
            }
            callback_error.is_none()
        });
        let end = now();
        if let Some(error) = callback_error {
            return Err(error.into());
        }
        let stats = native_result?;
        let native = &stats["native_timing"];
        let reset_ns = native["reset_ns"].as_u64().ok_or("Missing native reset timing")?;
        if stats["device"]["context"] != capacity {
            return Err("Native capacity differs from the per-sequence request".into());
        }
        let lane_stats = stats["lanes"].as_array().ok_or("Missing native lane stats")?;
        if lane_stats.len() != sequences {
            return Err("Native lane count differs from the request".into());
        }
        let mut requests = Vec::with_capacity(sequences);
        let mut outputs = Vec::with_capacity(sequences);
        for (index, (output, lane)) in lanes.iter().zip(lane_stats).enumerate() {
            let (request, observation) = report_lane(
                index, output, lane, prompt_tokens, capacity, (start, end), mtp,
            )?;
            requests.push(request);
            outputs.push(observation);
        }
        let mut observed = observed.clone();
        observed["dispatch"]["sequences"] = json!(sequences);
        observed["dispatch"]["pair"] = stats["pair"].clone();
        observed["dispatch"]["schedule"] = json!(match (sequences, mtp) {
            (1, _) => "single",
            (_, false) => "joint-pass",
            (_, true) => "interleaved-fixed-verifications",
        });
        println!(
            "{}",
            json!({"visit":if reset {"reset"}else{"first"},"batch_start_ns":start,"batch_end_ns":end,
            "requests":requests,"outputs":outputs,"clock_origin":"host monotonic",
            "load_ns":(!reset).then_some(load_ns),"reset_ns":reset_ns,"mtp_enabled":mtp,
            "gpu_allocated_bytes":stats["device"]["metal_bytes"],"observed":observed})
        );
        std::io::stdout().flush().map_err(|e| e.to_string())?;
    }
    engine.eject();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job(sequences: usize, tokens: usize, capacity: usize, mtp: bool) -> Value {
        json!({
            "concurrency": sequences, "input_tokens": tokens, "context_capacity": capacity,
            "decoding": "greedy", "output_tokens": 1024, "mtp": mtp,
            "draft_depth": if mtp { 4 } else { 0 },
            "draft_model": if mtp { json!({"path":"head.gguf"}) } else { Value::Null },
            "input_files": (0..sequences).map(|i| format!("lane-{i}")).collect::<Vec<_>>(),
        })
    }

    #[test]
    fn restricts_the_measured_matrix_and_draft_settings() {
        for (c, n, capacity, mtp) in [
            (1, 50_000, 51_200, false), (2, 50_000, 51_200, true),
            (1, 10_000, 12_288, true), (2, 10_000, 12_288, false),
            (4, 10_000, 12_288, true), (8, 10_000, 12_288, false),
        ] {
            assert_eq!(job_shape(&job(c, n, capacity, mtp)).unwrap(), (c, n, capacity, mtp));
        }
        for (c, n, capacity) in [(0, 10_000, 12_288), (3, 10_000, 12_288),
            (4, 50_000, 51_200), (2, 50_000, 12_288), (2, 10_000, 51_200)] {
            assert!(job_shape(&job(c, n, capacity, false)).is_err());
        }
        let mut bad = job(2, 10_000, 12_288, true);
        bad["draft_depth"] = json!(3);
        assert!(job_shape(&bad).is_err());
        bad["draft_depth"] = json!(4);
        bad["draft_model"] = Value::Null;
        assert!(job_shape(&bad).is_err());
        let mut bad = job(2, 10_000, 12_288, false);
        bad["decoding"] = json!("sampled");
        assert!(job_shape(&bad).is_err());
        bad["decoding"] = json!("greedy");
        bad["output_tokens"] = json!(1023);
        assert!(job_shape(&bad).is_err());
    }

    #[test]
    fn concatenates_independent_lanes_in_job_order() {
        let j = job(2, 10_000, 12_288, false);
        let ids = input(&j, 2, 10_000, |file| match file {
            "lane-0" => Ok(vec![101; 10_000]),
            "lane-1" => Ok(vec![202; 10_000]),
            _ => panic!("unexpected fixture path"),
        }).unwrap();
        assert_eq!(&ids[..10_000], &[101; 10_000]);
        assert_eq!(&ids[10_000..], &[202; 10_000]);
        assert!(input(&j, 2, 10_000, |_| Ok(vec![101; 10_000])).is_err());
        assert!(input(&j, 2, 10_000, |_| Ok(vec![101; 9_999])).is_err());
    }

    #[test]
    fn routes_interleaved_callback_ids_bytes_and_timestamps() {
        let mut lanes = vec![Lane::default(), Lane::default()];
        for (id, token, at) in [
            ((1 << 24) | 717, &b"x"[..], 6),
            (81, &b"a"[..], 7),
            ((1 << 24) | 720, &b"y"[..], 8),
            (82, &b"b"[..], 9),
        ] {
            append_token(&mut lanes, id, token, at).unwrap();
        }
        assert_eq!((&lanes[0].ids[..], &lanes[0].bytes[..], &lanes[0].times[..]), (&[81, 82][..], &b"ab"[..], &[7, 9][..]));
        assert_eq!((&lanes[1].ids[..], &lanes[1].bytes[..], &lanes[1].times[..]), (&[717, 720][..], &b"xy"[..], &[6, 8][..]));
        assert!(append_token(&mut lanes, 2 << 24, b"bad", 10).is_err());
    }

    #[test]
    fn publishes_real_batch_boundaries_and_per_lane_stats() {
        let mut lane = Lane::default();
        append_token(std::slice::from_mut(&mut lane), 71, b"\x00\xff", 107).unwrap();
        append_token(std::slice::from_mut(&mut lane), 72, b"a", 110).unwrap();
        lane.delivery_end_ns = Some(111);
        let stats = json!({"prompt_tokens": 10_000, "completion_tokens": 2, "occupied_at_first": 10_000,
            "prefill_start_ns": 102, "prefill_end_ns": 106, "mtp_steps": [{"accepted": 1}]});
        let (req, out) = report_lane(1, &lane, &stats, 10_000, 12_288, (100, 120), true).unwrap();
        assert_eq!(req["arrival_ns"], 100);
        assert_eq!(req["delivery_end_ns"], 111);
        assert_eq!(req["first_token_ns"], 107);
        assert_eq!(req["last_token_ns"], 110);
        assert_eq!(req["token_times_ns"], json!([107, 110]));
        assert_eq!(req["mtp_steps"], stats["mtp_steps"]);
        assert_eq!(req["request_id"], "r1");
        assert_eq!(out, json!({"ids":[71,72],"bytes_hex":"00ff61"}));
        assert!(report_lane(1, &lane, &stats, 10_000, 12_288, (100, 120), false).is_err());
        assert!(report_lane(1, &lane, &stats, 50_000, 51_200, (100, 120), true).is_err());
        lane.delivery_end_ns = Some(109);
        assert!(report_lane(1, &lane, &stats, 10_000, 12_288, (100, 120), true).is_err());
    }
}
