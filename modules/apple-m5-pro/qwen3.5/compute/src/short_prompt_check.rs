//! Exact passes for short prompts against plain steps, and the single padded
//! tail block against the former separate tile. Run each check alone:
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf \
//!   cargo test --release --lib -- --ignored --nocapture --test-threads=1 short_prompt_
//! ```
use super::*;
use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};
use std::{env, fs::File, io::BufReader, time::Instant};

const HYBRID_MIN: &str = "LWIE_TEST_HYBRID_MIN_PROMPT";
const SPLIT_TAIL: &str = "LWIE_TEST_SPLIT_PREFILL_TAIL";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// One plain step per position: the reference.
    Serial,
    /// Prefill blocks with a separate block for the last partial tile.
    Split,
    /// Prefill blocks with one padded tail.
    Merged,
    /// The merged tail with the FP16 operands of longer prompts.
    MergedHalf,
    /// Exact passes.
    Passes,
}

fn load(capacity: usize) -> (NativeModel, Vec<u32>) {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer = crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
    let ids = crate::text::encode(&tokenizer, include_str!("../tests/fixtures/python_decode_3000.py")).unwrap();
    let mut model = NativeModel::load(reader, size, capacity).unwrap();
    model.set_fp16_prefill(true).unwrap();
    (model, ids)
}

fn choose(model: &mut NativeModel, route: Route) {
    model.prefill_enabled = route != Route::Serial;
    model.short_prompt = if route == Route::Passes { usize::MAX } else { 0 };
    env::remove_var(HYBRID_MIN);
    env::remove_var(SPLIT_TAIL);
    if route == Route::Split { env::set_var(SPLIT_TAIL, "1"); }
    if route == Route::MergedHalf { env::set_var(HYBRID_MIN, "17"); }
}

fn restore_defaults(model: &mut NativeModel) {
    choose(model, Route::Merged);
    model.short_prompt = SHORT_PROMPT;
}

/// Recurrent state and history, and the K/V slots of `end` positions.
fn state(model: &mut NativeModel, end: usize) -> Vec<Vec<u8>> {
    let ranges: Vec<_> = model.bindings.workspace.persistent().iter().flat_map(|p| match *p {
        Persistent::Recurrent { history, state } => [(history.start, history.byte_len), (state.start, state.byte_len)],
        Persistent::Attention { key, value } => [(key.start, end * KV_SLOT_BYTES), (value.start, end * KV_SLOT_BYTES)],
    }).collect();
    ranges.into_iter().map(|(at, len)| buffer_bytes(&mut model.buffers, at, len).unwrap().to_vec()).collect()
}

fn hidden(model: &mut NativeModel, route: Route, ids: &[u32]) -> Vec<f32> {
    choose(model, route);
    model.reset().unwrap();
    model.hidden(ids).unwrap()
}

fn generate(model: &mut NativeModel, route: Route, ids: &[u32], count: usize) -> Vec<u32> {
    choose(model, route);
    model.reset().unwrap();
    let mut out = vec![model.greedy(ids).unwrap()];
    while out.len() < count { out.push(model.greedy(&[out[out.len() - 1]]).unwrap()); }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// Every size from 2 to past two passes, at three residues of the ring.
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn short_prompt_passes_match_plain_steps_bit_for_bit() {
    let (mut model, ids) = load(256);
    let mut failures = Vec::new();
    for offset in [0, 1, 17] {
        for n in (2..=35).chain([48, 63, 64]) {
            let end = offset + n;
            let mut run = |route| {
                choose(&mut model, Route::Serial);
                model.reset().unwrap();
                if offset > 0 { model.greedy(&ids[..offset]).unwrap(); }
                choose(&mut model, route);
                if route == Route::Passes { assert!(model.runs_exact_passes(n)); }
                let first = model.greedy(&ids[offset..end]).unwrap();
                let vector: Vec<u32> = model.read_normalized().unwrap().iter().map(|v| v.to_bits()).collect();
                (first, vector, state(&mut model, end))
            };
            let (serial, passes) = (run(Route::Serial), run(Route::Passes));
            let same = (serial.0 == passes.0, serial.1 == passes.1, serial.2 == passes.2);
            if same != (true, true, true) { failures.push(format!("offset {offset} n {n}: token, vector, state {same:?}")); }
        }
    }
    restore_defaults(&mut model);
    println!("SHORT_PROMPT_EXACT failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The merged tail may round differently. It must keep the IDs and stay as
/// close to plain steps as the separate tile was.
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn short_prompt_merged_tail_keeps_the_generated_ids() {
    let (mut model, ids) = load(3000);
    let mut failures = Vec::new();
    for n in [33, 34, 47, 49, 63, 64, 65, 100, 128, 200, 256, 257, 288, 300, 511, 512, 513, 1000, 1025, 2047, 2049, 2900] {
        let prompt = &ids[..n];
        let split = hidden(&mut model, Route::Split, prompt);
        let merged = hidden(&mut model, Route::Merged, prompt);
        let reference = if n <= 513 { hidden(&mut model, Route::Serial, prompt) } else { split.clone() };
        let (before, after) = (cosine(&split, &reference), cosine(&merged, &reference));
        let old = generate(&mut model, Route::Split, prompt, 16);
        let new = generate(&mut model, Route::Merged, prompt, 16);
        println!("MERGED_TAIL n={n} split_cosine={before:.9} merged_cosine={after:.9} same_ids={}", old == new);
        if old != new || after < 0.999 { failures.push(format!("{n}: {old:?} against {new:?}, cosine {after}")); }
    }
    restore_defaults(&mut model);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Milliseconds to a prompt's final vector on each route, for the thresholds.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn short_prompt_routes_measure() {
    const VISITS: usize = 7;
    let (mut model, ids) = load(3000);
    for n in [2, 4, 8, 12, 16, 17, 24, 32, 33, 40, 48, 64, 80, 96, 128, 192, 256, 257, 384, 512, 1024, 2047, 2900] {
        let mut routes = vec![Route::Split, Route::Merged];
        if (17..257).contains(&n) { routes.push(Route::MergedHalf); }
        if n <= 192 { routes.push(Route::Passes); }
        let reference = (n <= 257).then(|| hidden(&mut model, Route::Serial, &ids[..n]));
        let mut times = vec![Vec::new(); routes.len()];
        let mut close = vec![f64::NAN; routes.len()];
        // Visit 0 warms every route. Alternate the order to balance drift.
        for visit in 0..=VISITS {
            let mut order: Vec<usize> = (0..routes.len()).collect();
            if visit % 2 == 1 { order.reverse(); }
            for i in order {
                choose(&mut model, routes[i]);
                model.reset().unwrap();
                let begin = Instant::now();
                let values = model.hidden(&ids[..n]).unwrap();
                let ms = begin.elapsed().as_secs_f64() * 1e3;
                if visit > 0 { times[i].push(ms); }
                if let Some(reference) = &reference { close[i] = cosine(&values, reference); }
            }
        }
        for (i, route) in routes.iter().enumerate() {
            times[i].sort_by(f64::total_cmp);
            println!("SHORT_PROMPT n={n} route={route:?} median_ms={:.2} min_ms={:.2} max_ms={:.2} cosine={:.9}",
                times[i][VISITS / 2], times[i][0], times[i][VISITS - 1], close[i]);
        }
    }
    restore_defaults(&mut model);
}
