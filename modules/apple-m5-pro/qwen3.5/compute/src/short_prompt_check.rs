//! Exact passes for short prompts against plain steps, and the routes of
//! embeddings against those of a generation prompt. Run each check alone:
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf \
//!   cargo test --release --lib -- --ignored --nocapture --test-threads=1 short_prompt_
//! ```
use super::*;
use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};
use std::{env, fs::File, io::BufReader, time::Instant};

const DEFAULT_CONTEXT: usize = 102_400;
const HYBRID_MIN: &str = "LWIE_TEST_HYBRID_MIN_PROMPT";
const SPLIT_TAIL: &str = "LWIE_TEST_SPLIT_PREFILL_TAIL";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    /// One plain step per position: the reference.
    Serial,
    /// The blocks of a generation prompt: a separate one for the last partial
    /// tile, and FP16 operands from 257 IDs only.
    Split,
    /// One padded tail, FP16 operands from 257 IDs only.
    Merged,
    /// One padded tail with FP16 operands: the default of `hidden` from 33 IDs.
    MergedHalf,
    /// Exact passes.
    Passes,
}

fn load(capacity: usize) -> (NativeModel, Vec<u32>) {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer =
        crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
            .unwrap();
    let ids = crate::text::encode(
        &tokenizer,
        include_str!("../tests/fixtures/python_decode_3000.py"),
    )
    .unwrap();
    let mut model = NativeModel::load(reader, size, capacity).unwrap();
    model.set_fp16_prefill(true).unwrap();
    (model, ids)
}

fn choose(model: &mut NativeModel, route: Route) {
    model.prefill_enabled = route != Route::Serial;
    model.short_prompt = if route == Route::Passes {
        usize::MAX
    } else {
        0
    };
    env::set_var(
        HYBRID_MIN,
        if route == Route::MergedHalf {
            "17"
        } else {
            "257"
        },
    );
    env::remove_var(SPLIT_TAIL);
    if route == Route::Split {
        env::set_var(SPLIT_TAIL, "1");
    }
}

fn restore_defaults(model: &mut NativeModel) {
    choose(model, Route::Merged);
    env::remove_var(HYBRID_MIN);
    model.short_prompt = SHORT_PROMPT;
}

/// Recurrent state and history, and the K/V slots of `end` positions.
fn state(model: &mut NativeModel, end: usize) -> Vec<Vec<u8>> {
    let ranges: Vec<_> = model
        .bindings
        .workspace
        .persistent()
        .iter()
        .flat_map(|p| match *p {
            Persistent::Recurrent { history, state } => [
                (history.start, history.byte_len),
                (state.start, state.byte_len),
            ],
            Persistent::Attention { key, value } => [
                (key.start, end * KV_SLOT_BYTES),
                (value.start, end * KV_SLOT_BYTES),
            ],
        })
        .collect();
    ranges
        .into_iter()
        .map(|(at, len)| buffer_bytes(&mut model.buffers, at, len).unwrap().to_vec())
        .collect()
}

fn hidden(model: &mut NativeModel, route: Route, ids: &[u32]) -> Vec<f32> {
    choose(model, route);
    model.reset().unwrap();
    model.hidden(ids).unwrap()
}

/// The prompt's final vector and the first `count` generated IDs.
fn generate(model: &mut NativeModel, ids: &[u32], count: usize) -> (Vec<f32>, Vec<u32>) {
    model.reset().unwrap();
    let mut out = vec![model.greedy(ids).unwrap()];
    let vector = model.read_normalized().unwrap();
    while out.len() < count {
        out.push(model.greedy(&[out[out.len() - 1]]).unwrap());
    }
    (vector, out)
}

/// Median, fastest and slowest milliseconds of `hidden` on each route, and
/// its last vector. Visit 0 warms every route; alternate visits reverse the
/// order to balance drift.
fn measure(
    model: &mut NativeModel,
    routes: &[Route],
    ids: &[u32],
    visits: usize,
) -> Vec<([f64; 3], Vec<f32>)> {
    let mut times = vec![Vec::new(); routes.len()];
    let mut vectors = vec![Vec::new(); routes.len()];
    for visit in 0..=visits {
        let mut order: Vec<usize> = (0..routes.len()).collect();
        if visit % 2 == 1 {
            order.reverse();
        }
        for i in order {
            choose(model, routes[i]);
            model.reset().unwrap();
            let begin = Instant::now();
            vectors[i] = model.hidden(ids).unwrap();
            if visit > 0 {
                times[i].push(begin.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    times
        .into_iter()
        .zip(vectors)
        .map(|(mut t, vector)| {
            t.sort_by(f64::total_cmp);
            ([t[visits / 2], t[0], t[visits - 1]], vector)
        })
        .collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>()
    };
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
                if offset > 0 {
                    model.greedy(&ids[..offset]).unwrap();
                }
                choose(&mut model, route);
                if route == Route::Passes {
                    assert!(model.runs_exact_passes(n));
                }
                // Generation takes the passes up to 16 IDs, embeddings all of them.
                let first = if n < crate::prefill::MIN_PROMPT {
                    model.greedy(&ids[offset..end]).unwrap()
                } else {
                    model.hidden(&ids[offset..end]).unwrap();
                    0
                };
                let vector: Vec<u32> = model
                    .read_normalized()
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                (first, vector, state(&mut model, end))
            };
            let (serial, passes) = (run(Route::Serial), run(Route::Passes));
            let same = (
                serial.0 == passes.0,
                serial.1 == passes.1,
                serial.2 == passes.2,
            );
            if same != (true, true, true) {
                failures.push(format!(
                    "offset {offset} n {n}: token, vector, state {same:?}"
                ));
            }
        }
    }
    restore_defaults(&mut model);
    println!("SHORT_PROMPT_EXACT failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The default routes of `hidden` against the state of a generation prompt.
/// Generation runs the same IDs before and after. The long sizes end in a
/// padded tail after wide blocks: at the full width, and past 49,152.
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU access"]
fn short_prompt_vectors_stay_within_the_embedding_tolerance() {
    let (mut model, ids) = load(DEFAULT_CONTEXT);
    let ids = ids.repeat(18);
    let mut failures = Vec::new();
    for n in [
        17, 24, 32, 33, 34, 40, 47, 48, 49, 63, 64, 65, 80, 96, 100, 128, 129, 160, 192, 200, 224,
        255, 256, 257, 258, 288, 300, 511, 512, 513, 1000, 1026, 2047, 2050, 2900, 4095, 4096,
        6143, 10_000, 49_154, 51_199, 52_000,
    ] {
        let (expected, before) = generate(&mut model, &ids[..n], 8);
        model.reset().unwrap();
        let close = cosine(&model.hidden(&ids[..n]).unwrap(), &expected);
        let same = generate(&mut model, &ids[..n], 8).1 == before;
        println!("SHORT_PROMPT_VECTOR n={n} cosine={close:.9} generation_unchanged={same}");
        if close < 0.999 || !same {
            failures.push(format!("{n}: cosine {close}, generation unchanged {same}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Milliseconds to a prompt's final vector on each route, for `SHORT_PROMPT`.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn short_prompt_routes_measure() {
    let (mut model, ids) = load(3000);
    for n in [
        2, 4, 8, 12, 16, 17, 24, 32, 33, 40, 48, 64, 80, 96, 128, 192, 256, 257, 384, 512, 1024,
        2047, 2900,
    ] {
        let mut routes = vec![Route::Split, Route::Merged];
        if (33..257).contains(&n) {
            routes.push(Route::MergedHalf);
        }
        if n <= 192 {
            routes.push(Route::Passes);
        }
        let reference = (n <= 257).then(|| hidden(&mut model, Route::Serial, &ids[..n]));
        for (route, (ms, vector)) in routes
            .iter()
            .zip(measure(&mut model, &routes, &ids[..n], 7))
        {
            let close = reference.as_ref().map_or(f64::NAN, |r| cosine(&vector, r));
            println!("SHORT_PROMPT n={n} route={route:?} median_ms={:.2} min_ms={:.2} max_ms={:.2} cosine={close:.9}",
                ms[0], ms[1], ms[2]);
        }
    }
    restore_defaults(&mut model);
}

/// Every small remainder after complete tiles.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn short_prompt_remainders_measure() {
    let (mut model, ids) = load(3000);
    for tiles in [32, 96, 256, 512, 2048] {
        for live in [1, 2, 3, 4, 6, 8, 12, 15] {
            // One more ID is kept for the token path.
            let n = tiles + live + 1;
            let result = measure(&mut model, &[Route::Split, Route::MergedHalf], &ids[..n], 7);
            println!(
                "REMAINDER tiles={tiles} live={live} split_ms={:.2} merged_ms={:.2} saved_ms={:.2}",
                result[0].0[0],
                result[1].0[0],
                result[0].0[0] - result[1].0[0]
            );
        }
    }
    restore_defaults(&mut model);
}

/// Long prompts, with the former route measured twice to show the noise.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn short_prompt_long_tails_measure() {
    let (mut model, ids) = load(DEFAULT_CONTEXT);
    let ids = ids.repeat(18);
    for (n, visits) in [(4095, 9), (6143, 9), (10_000, 9), (51_199, 5)] {
        let result = measure(
            &mut model,
            &[Route::Split, Route::Merged, Route::Split],
            &ids[..n],
            visits,
        );
        println!(
            "LONG_TAIL n={n} split_ms={:.2} merged_ms={:.2} split_again_ms={:.2}",
            result[0].0[0], result[1].0[0], result[2].0[0]
        );
    }
    restore_defaults(&mut model);
}
