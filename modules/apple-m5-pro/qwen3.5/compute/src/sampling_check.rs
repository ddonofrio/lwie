//! Sampling on the real model: the GPU's top candidates against the full
//! scores, the greedy settings against the dumps, the selection's GPU time
//! by candidate count, and sampled speculative generation (lookup, lookup
//! plus head) against plain sampled steps, with rates and acceptance.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf LWIE_MTP_GGUF=/path/to/Qwen3.5-9B-Q8_0.gguf \
//! LWIE_TEST_DUMPS=/path/to/dumps cargo test --release --lib --features ...,mtp,sampling \
//!   -- --ignored --nocapture --test-threads 1 sampling_
//! ```
use super::*;
use crate::{
    chat::{self, Request, Specials},
    sample::{self, Params},
    vocab_prune::TOP_OFFSET,
};
use std::{env, fs::{self, File}, io::BufReader, time::Instant};

fn int_array(text: &str, key: &str) -> Vec<u32> {
    let start = text.find(&format!("\"{key}\"")).expect("key in dump");
    let open = start + text[start..].find('[').unwrap();
    let close = open + text[open..].find(']').unwrap();
    text[open + 1..close].split(',').map(|s| s.trim().parse().unwrap()).collect()
}

fn stats3(v: &[f64]) -> (f64, f64, f64) {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    (s[s.len() / 2], s[0], s[s.len() - 1])
}

fn gguf() -> std::ffi::OsString { env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0") }

fn load(capacity: usize) -> NativeModel {
    let path = gguf();
    let file = File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    NativeModel::load(BufReader::new(file), len, capacity).unwrap()
}

fn tokenizer() -> (crate::bpe::ByteBpe, Specials) {
    let path = gguf();
    let read = || {
        let file = File::open(&path).unwrap();
        let len = file.metadata().unwrap().len();
        crate::gguf::read_tokenizer(&mut BufReader::new(file), len).unwrap()
    };
    let specials = Specials::from_gguf(&read());
    (crate::bpe::ByteBpe::from_gguf(read()).unwrap(), specials)
}

/// The dumps' prompts and greedy outputs, by name.
fn dumps() -> Vec<(String, Vec<u32>, Vec<u32>)> {
    let dir = env::var_os("LWIE_TEST_DUMPS").expect("point at the dump directory");
    let mut paths: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    paths.into_iter().map(|p| {
        let text = fs::read_to_string(&p).unwrap();
        (p.file_stem().unwrap().to_string_lossy().into(), int_array(&text, "prompt_ids"), int_array(&text, "output_ids"))
    }).collect()
}

/// Chat fixtures with and without a tool declaration.
pub(crate) fn chat_cases() -> Vec<(String, Request)> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat");
    ["tools_system", "user"].iter().map(|n| (format!("chat-{n}"),
        Request::from_json(&fs::read_to_string(format!("{dir}/{n}.json")).unwrap()).unwrap())).collect()
}

/// Where the output starts repeating a block to its end: the earliest
/// start `t` and period `p` such that `ids[t..]` repeats with period `p`
/// at least three times over at least 24 IDs.
pub(crate) fn loop_start(ids: &[u32]) -> Option<(usize, usize)> {
    let n = ids.len();
    let mut best: Option<(usize, usize)> = None;
    for p in 1..=n / 3 {
        // The periodic tail with period p: walk back from the end.
        let mut t = n - p;
        while t > 0 && ids[t - 1] == ids[t - 1 + p] { t -= 1; }
        if n - t >= 3 * p && n - t >= 24 && best.is_none_or(|(bt, _)| t < bt) { best = Some((t, p)); }
    }
    best
}

#[test]
fn a_loop_is_found_where_the_output_starts_repeating() {
    let mut ids: Vec<u32> = (0..40).collect();
    for _ in 0..10 { ids.extend([7, 8, 9]); }
    assert_eq!(loop_start(&ids), Some((40, 3)));
    assert_eq!(loop_start(&(0..100).collect::<Vec<_>>()), None);
}

/// Exact top candidates: at several positions of a generation, the plain
/// step's pruned selection and a pass's full-vector selection both equal
/// the best scores of the pass's full logits, for each candidate count;
/// the first candidate is the greedy token.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn sampling_top_candidates_equal_the_full_scores() {
    let prompt: Vec<u32> = vec![1642, 632, 32779, 401, 1147, 855, 6245, 11, 401, 185523, 12371, 874, 220];
    let mut model = load(prompt.len() + 80);
    model.enable_speculation().unwrap();
    let mut id = model.greedy(&prompt).unwrap();
    let mut failures = Vec::new();
    let mut checked = 0;
    for step in 0..40 {
        let start = model.position;
        let saved: Vec<Vec<u8>> = model.bindings.reset_ranges().collect::<Vec<_>>().iter()
            .map(|r| buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().to_vec()).collect();
        let ranges: Vec<_> = model.bindings.reset_ranges().collect();
        let restore = |model: &mut NativeModel| {
            for (r, bytes) in ranges.iter().zip(&saved) {
                buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().copy_from_slice(bytes);
            }
            model.position = start;
        };
        let k = [1, 20, 40, 64, 128][step % 5];
        // The pass's full logits and its own top area (a pass of two).
        model.set_sampling(Some(Params { top_k: k, ..Params::recommended(1) })).unwrap();
        model.run_pass(&[id, id]).unwrap();
        let spec = &model.speculation.as_ref().unwrap().scratch;
        let (logits, area) = (spec.logits(0), spec.top_area(0));
        let full: Vec<(u32, f32)> = model.speculation_bytes(logits, VOCABULARY as usize * 4).unwrap()
            .chunks_exact(4).enumerate().map(|(i, b)| (i as u32, f32::from_le_bytes(b.try_into().unwrap()))).collect();
        let want = sample::top(full, k);
        let pass_top = crate::vocab_prune::read_top(model.speculation_bytes(area, crate::vocab_prune::TOP_BYTES).unwrap(), k);
        // The plain step's pruned selection.
        restore(&mut model);
        model.stage(&[]);
        let command = Pending::begin(&model.queue).unwrap();
        {
            let mut e = unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &model.handles).unwrap() };
            model.dispatch.encode_greedy(&mut e, &model.bindings, start, id).unwrap();
        }
        command.finish().unwrap();
        let count = u32::from_le_bytes(buffer_bytes(&mut model.buffers,
            Slice { byte_offset: model.bindings.vocab_prune.unwrap().byte_offset + TOP_OFFSET + 4, ..model.bindings.vocab_prune.unwrap() }, 4)
            .unwrap().try_into().unwrap());
        let (known, below) = model.first_selection().unwrap();
        let params = model.sampling().unwrap();
        let settled = sample::partial_survivors(&params, &known, below);
        if let Some(cur) = &settled {
            let full_chain = sample::distribution(&params, &want, &[]);
            let partial: Vec<u32> = cur.iter().map(|c| c.0).collect();
            if partial != full_chain.iter().map(|c| c.0).collect::<Vec<_>>() {
                failures.push(format!("step {step} k {k}: settled survivors differ from the full chain's"));
            }
        }
        let plain_top = model.selected_candidates().unwrap();
        let bits = |v: &[(u32, f32)]| v.iter().map(|c| (c.0, c.1.to_bits())).collect::<Vec<_>>();
        if bits(&plain_top) != bits(&want) { failures.push(format!("step {step} k {k}: pruned selection differs")); }
        if pass_top.as_ref().map(|(v, _)| bits(v)) != Some(bits(&want)) { failures.push(format!("step {step} k {k}: pass selection differs")); }
        // The greedy token of today's selection.
        restore(&mut model);
        model.set_sampling(None).unwrap();
        let greedy = model.greedy(&[id]).unwrap();
        if greedy != want[0].0 { failures.push(format!("step {step}: greedy {greedy} against top {}", want[0].0)); }
        println!("SAMPLING_TOP step={step} k={k} first_listed={count} settled={} best={} ok={}", settled.is_some(), want[0].0,
            failures.is_empty());
        checked += 1;
        id = greedy;
    }
    println!("SAMPLING_TOP checked={checked} failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The score vector that the decode step left: minus infinity for a token
/// that its pruned selection did not score.
fn left_scores(model: &mut NativeModel) -> Vec<f32> {
    let at = model.bindings.workspace.output().logits;
    buffer_bytes(&mut model.buffers, at, VOCABULARY as usize * 4).unwrap()
        .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()) }

/// `NativeModel::scores` against the scores that a verification pass computes
/// for the same state, against what the pruned selection left and against the
/// token that came, after a prompt of plain arithmetic and after one in FP16
/// blocks that passes the 3,000 positions where a session with a head changes
/// its reader. Then the same IDs one step at a time, as a request that scores
/// its prompt reads them: the rows do not depend on the sampler, and those of
/// the short reply are the ones it was generated from.
#[cfg(feature = "prefill-fp16")]
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn sampling_scores_equal_the_rows_of_a_pass() {
    const STEPS: usize = 12;
    let (bpe, _) = tokenizer();
    let code = crate::text::encode(&bpe, include_str!("../tests/fixtures/python_decode_3000.py")).unwrap();
    let ids: Vec<u32> = code.iter().copied().cycle().take(3_100).collect();
    let mut model = load(ids.len() + STEPS + 2);
    model.enable_speculation().unwrap();
    model.set_fp16_prefill(true).unwrap();
    // The plugin's automatic choice with a head.
    model.set_matrix_reader(MatrixReader::drafted()).unwrap();
    assert!(model.scores().is_err(), "a session without a step has no scores");
    let samplers = [None, Some(Params::recommended(7)),
        Some(Params { temperature: 1.2, top_k: 40, repeat_penalty: 1.1, ..Params::recommended(8) })];
    let mut failures = Vec::new();
    let mut short = None;
    for n in [13, ids.len()] {
        let prompt = &ids[..n];
        for (s, &params) in samplers.iter().enumerate() {
            let mut fail = |step: usize, what: &str| failures.push(format!("prompt {n} sampler {s} step {step}: {what}"));
            model.set_sampling(params).unwrap();
            // The reply without a look at the scores.
            model.reset().unwrap();
            let mut plain = vec![model.greedy(prompt).unwrap()];
            while plain.len() <= STEPS { plain.push(model.greedy(&plain[plain.len() - 1..]).unwrap()); }
            let allocated = model.metal_allocated_bytes();
            model.set_sampling(params).unwrap();
            model.reset().unwrap();
            let mut reply = vec![model.greedy(prompt).unwrap()];
            let mut rows: Vec<Vec<f32>> = Vec::new();
            let mut pass_row: Option<Vec<f32>> = None;
            loop {
                let (step, id) = (rows.len(), reply[reply.len() - 1]);
                // Before `scores`, which writes over both.
                let listed = params.map(|_| model.first_selection().unwrap());
                let left = left_scores(&mut model);
                let row = model.scores().unwrap();
                if row.len() != VOCABULARY as usize || row.iter().any(|v| !v.is_finite()) { fail(step, "the row is not complete"); }
                if pass_row.as_ref().is_some_and(|want| !same_bits(want, &row)) { fail(step, "the row differs from the pass's"); }
                let kept = left.iter().filter(|v| v.is_finite()).count();
                if kept == 0 || left.iter().zip(&row).any(|(l, r)| l.is_finite() && l.to_bits() != r.to_bits()) {
                    fail(step, "a score of the pruned selection differs");
                }
                let all: Vec<_> = row.iter().enumerate().map(|(id, &score)| (id as u32, score)).collect();
                // Ranks, margins and the best tokens follow from the order of the best scores.
                // A list that overflowed has no cutoff and is not complete.
                if let Some((known, _)) = listed.as_ref().filter(|(_, below)| below.is_finite()) {
                    let best = sample::top(all.clone(), known.len());
                    if known.is_empty() || known.iter().zip(&best).any(|(a, b)| a.0 != b.0 || a.1.to_bits() != b.1.to_bits()) {
                        fail(step, "the listed candidates are not the best of the row");
                    }
                }
                let history: Vec<u32> = prompt.iter().chain(&reply[..step]).copied().collect();
                let chosen = match &params {
                    None => Some(sample::top(all, 1)[0].0),
                    Some(p) => sample::choose(p, &sample::top(all, p.candidates()), &history, history.len() as u64),
                };
                if chosen != Some(id) { fail(step, "the token is not the one that the row gives"); }
                println!("SAMPLING_SCORES prompt={n} sampler={s} step={step} id={id} kept={kept} listed={} pass={}",
                    listed.as_ref().map_or(0, |(known, _)| known.len()), pass_row.is_some());
                rows.push(row);
                if rows.len() > STEPS { break; }
                // The full scores of a pass over the same ID, and then the plain step.
                let start = model.position;
                let ranges: Vec<_> = model.bindings.reset_ranges().collect();
                let saved: Vec<Vec<u8>> = ranges.iter()
                    .map(|r| buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().to_vec()).collect();
                model.run_pass(&[id, id]).unwrap();
                let at = model.speculation.as_ref().unwrap().scratch.logits(0);
                pass_row = Some(model.speculation_bytes(at, VOCABULARY as usize * 4).unwrap()
                    .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect());
                for (r, bytes) in ranges.iter().zip(&saved) {
                    buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().copy_from_slice(bytes);
                }
                model.position = start;
                reply.push(model.greedy(&[id]).unwrap());
            }
            if reply != plain { fail(0, "reading the scores changed the reply"); }
            if model.sampling_counts().whole != 0 { fail(0, "`scores` counts as a selection"); }
            if model.metal_allocated_bytes() != allocated { fail(0, "`scores` took device memory"); }
            if n == 13 && params.is_none() { short = Some((reply, rows)); }
        }
    }
    let (reply, rows) = short.unwrap();
    let text: Vec<u32> = ids[..13].iter().chain(&reply[..STEPS]).copied().collect();
    let mut read = samplers.map(|params| {
        model.set_sampling(params).unwrap();
        model.reset().unwrap();
        text.iter().map(|&id| { model.greedy(&[id]).unwrap(); model.scores().unwrap() }).collect::<Vec<_>>()
    }).into_iter();
    let first = read.next().unwrap();
    for (s, other) in read.enumerate() {
        if first.iter().zip(&other).any(|(a, b)| !same_bits(a, b)) { failures.push(format!("the rows depend on sampler {}", s + 1)); }
    }
    if first[12..].len() != rows.len() || first[12..].iter().zip(&rows).any(|(a, b)| !same_bits(a, b)) {
        failures.push("the rows of a reply that is read again differ from those it was generated from".into());
    }
    println!("SAMPLING_SCORES failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Temperature 0 and top-k 1 return today's greedy output, token for
/// token, on every dump (plain steps; the prompt consumed serially, as the
/// dumps were made).
#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn sampling_greedy_settings_reproduce_the_dumps() {
    // `LWIE_SAMPLING_CASES` picks dumps; `LWIE_GREEDY_SETTING=temp|top_k` one setting.
    let only = env::var("LWIE_SAMPLING_CASES").ok();
    let setting = env::var("LWIE_GREEDY_SETTING").ok();
    let mut failures = Vec::new();
    for (case, prompt, expected) in dumps() {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|c| c == case)) { continue; }
        let mut model = load(prompt.len() + expected.len());
        let settings = [("temp", Params { temperature: 0.0, ..Params::recommended(5) }), ("top_k", Params { top_k: 1, ..Params::recommended(5) })];
        for params in settings.into_iter().filter(|(n, _)| setting.as_ref().is_none_or(|s| s == n)).map(|(_, p)| p) {
            model.reset().unwrap();
            model.set_sampling(Some(params)).unwrap();
            let mut got = vec![model.greedy(&prompt).unwrap()];
            while got.len() < expected.len() { let next = model.greedy(&[*got.last().unwrap()]).unwrap(); got.push(next); }
            let same = got == expected;
            println!("SAMPLING_GREEDY {case} temp={} top_k={} tokens={} equal={same} counts={:?}",
                params.temperature, params.top_k, got.len(), model.sampling_counts());
            if !same {
                let at = got.iter().zip(&expected).position(|(a, b)| a != b).unwrap();
                failures.push(format!("{case} {params:?}: first differing ID at {at}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// GPU time of the selection alone after a decode step: today's arg-max
/// selection against the top-k selection, pruned (the decode step) and
/// over full scores (a pass position), interleaved, `LWIE_SELECT_ROUNDS`
/// rounds (default 60); A/A rows time today's selection twice.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn sampling_measure_selection_cost() {
    let rounds: usize = env::var("LWIE_SELECT_ROUNDS").map_or(60, |v| v.parse().unwrap());
    let prompt: Vec<u32> = vec![1642, 632, 32779, 401, 1147, 855, 6245, 11, 401, 185523, 12371, 874, 220];
    let mut model = load(prompt.len() + 8);
    model.enable_speculation().unwrap();
    let id = model.greedy(&prompt).unwrap();
    // A pass leaves full logits at position 0 of the scratch; the decode
    // step leaves its normalized vector in the output workspace.
    model.run_pass(&[id, id]).unwrap();
    model.greedy(&[id]).unwrap();
    let arena = model.bindings.vocab_prune.unwrap();
    let work = model.bindings.workspace.output();
    #[derive(Clone, Copy, Debug)]
    enum What { Today, Pruned(usize), Refine(usize), TodayFull, Full(usize) }
    let time = |model: &mut NativeModel, what: What| -> f64 {
        let command = Pending::begin(&model.queue).unwrap();
        {
            let mut e = unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &model.handles).unwrap() };
            let spec = &model.speculation.as_ref().unwrap().scratch;
            let b = &model.bindings;
            match what {
                What::Today => {
                    crate::vocab_prune::encode(&mut e, b.output, &work, arena).unwrap();
                    output::OutputDispatch::select(&mut e, &work).unwrap();
                }
                What::Pruned(k) => crate::vocab_prune::encode_top(&mut e, b.output, &work, arena, k).unwrap(),
                What::Refine(k) => crate::vocab_prune::encode_top_refine(&mut e, b.output, &work, arena, k).unwrap(),
                What::TodayFull => output::OutputDispatch::select(&mut e, &output::Workspace {
                    normalized: work.normalized, logits: spec.logits(0), tiles: work.tiles, token: work.token }).unwrap(),
                What::Full(k) => crate::vocab_prune::encode_top_full(&mut e, spec.logits(0),
                    Slice { byte_offset: spec.top_area(0).byte_offset - crate::vocab_prune::TILE_CANDIDATE_BYTES, ..spec.top_area(0) },
                    spec.top_area(0), k).unwrap(),
            }
        }
        command.finish_timed().unwrap() * 1e6
    };
    let kinds = [What::Today, What::Today, What::Pruned(1), What::Pruned(4), What::Pruned(20), What::Pruned(40),
        What::Pruned(64), What::Pruned(128), What::Refine(20), What::Refine(64), What::TodayFull, What::TodayFull, What::Full(1), What::Full(20), What::Full(40), What::Full(64),
        What::Full(128)];
    let mut us = vec![Vec::new(); kinds.len()];
    for round in 0..rounds {
        for j in 0..kinds.len() {
            let i = if round % 2 == 0 { j } else { kinds.len() - 1 - j };
            us[i].push(time(&mut model, kinds[i]));
        }
    }
    for (i, kind) in kinds.iter().enumerate() {
        let (m, lo, hi) = stats3(&us[i]);
        let base = if i < 10 { 0 } else { 10 };
        let diffs: Vec<f64> = us[i].iter().zip(&us[base]).map(|(a, b)| a - b).collect();
        let (dm, dlo, dhi) = stats3(&diffs);
        println!("SAMPLING_SELECT {kind:?} gpu_us median={m:.1} min={lo:.1} max={hi:.1} paired_minus_today median={dm:.1} min={dlo:.1} max={dhi:.1}");
    }
}

/// Recommended parameters, fixed seed, per case (the dumps' prompts and
/// the two chat requests): plain sampled steps (twice, A/A), the lookup
/// loop and the lookup-plus-head loop, from the same saved state in an
/// order that rotates every round; every run must return the IDs of the
/// first plain run. Prints rates, paired differences, acceptance, and where
/// the sampled and the greedy outputs start to loop.
#[test]
#[ignore = "loads OmniCoder and the MTP head and generates thousands of tokens; requires exclusive machine access"]
fn sampling_speculative_equals_plain_and_measure() {
    let head_path = env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF");
    let rounds: usize = env::var("LWIE_SAMPLING_ROUNDS").map_or(5, |v| v.parse().unwrap());
    let tokens: usize = env::var("LWIE_SAMPLING_TOKENS").map_or(512, |v| v.parse().unwrap());
    let seed: u64 = env::var("LWIE_SAMPLING_SEED").map_or(20261219, |v| v.parse().unwrap());
    let only = env::var("LWIE_SAMPLING_CASES").ok();
    let params = Params::recommended(seed);
    let (bpe, specials) = tokenizer();
    let mut cases: Vec<(String, Vec<u32>)> = dumps().into_iter().map(|(c, p, _)| (c, p)).collect();
    for (name, request) in chat_cases() { cases.push((name, chat::prompt(&request, &specials, &bpe).unwrap())); }
    let text = |ids: &[u32]| {
        let mut bytes = Vec::new();
        for &id in ids { bytes.extend(specials.decode(&bpe, id).unwrap_or_default()); }
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let mut failures = Vec::new();
    for (case, prompt) in cases {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|c| c == case)) { continue; }
        let mut model = load(prompt.len() + tokens + 2 * crate::speculate::MAX_WIDTH);
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(&model, &head_path).unwrap();
        head.set_variants(&[DraftVocab::High(131072)]).unwrap();
        model.set_sampling(Some(params)).unwrap();
        let started = Instant::now();
        let first = prefill_with_head(&mut model, &mut head, &prompt).unwrap();
        let greedy_first = model.selected_candidates().unwrap()[0].0;
        println!("SAMPLING_CASE {case} prompt={} first_token_ms={:.0} params={params:?}", prompt.len(),
            started.elapsed().as_secs_f64() * 1e3);
        let start = model.position;
        let ranges: Vec<_> = model.bindings.reset_ranges().collect();
        let saved: Vec<Vec<u8>> = ranges.iter()
            .map(|r| buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().to_vec()).collect();
        let pending = head.plan.work().pending;
        let saved_pending = buffer_bytes(&mut head.buffers, pending, WIDTH_BYTES).unwrap().to_vec();
        let restore = |model: &mut NativeModel, head: &mut MtpHead| {
            for (r, bytes) in ranges.iter().zip(&saved) {
                buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().copy_from_slice(bytes);
            }
            buffer_bytes(&mut head.buffers, pending, WIDTH_BYTES).unwrap().copy_from_slice(&saved_pending);
            model.position = start;
        };
        let plain = |model: &mut NativeModel, first: u32| {
            let mut got = vec![first];
            while got.len() < tokens { let next = model.greedy(&[*got.last().unwrap()]).unwrap(); got.push(next); }
            got
        };
        let mut reference: Option<Vec<u32>> = None;
        let mut rates = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let (mut lookup_stats, mut mtp_stats) = (None, None);
        for round in 0..rounds {
            for slot in 0..4 {
                let mode = (round + slot) % 4;
                restore(&mut model, &mut head);
                let t = Instant::now();
                let got = match mode {
                    0 | 1 => plain(&mut model, first),
                    2 => {
                        let mut proposer = crate::propose::SuffixLookup::new(Default::default());
                        proposer.reserve(model.capacity());
                        crate::propose::Proposer::observe(&mut proposer, &prompt);
                        crate::propose::Proposer::observe(&mut proposer, &[first]);
                        let (got, stats) = crate::speculate::generate(&mut model, &mut proposer, first, tokens, u32::MAX).unwrap();
                        lookup_stats = Some(stats);
                        got
                    }
                    _ => {
                        let (got, stats) = generate_mtp(&mut model, &mut head, &prompt, first, tokens, u32::MAX,
                            CatchUp::from_env().unwrap()).unwrap();
                        mtp_stats = Some(stats);
                        got
                    }
                };
                rates[mode].push((tokens - 1) as f64 / t.elapsed().as_secs_f64());
                match &reference {
                    None => reference = Some(got),
                    Some(want) if *want != got => {
                        let at = got.iter().zip(want).position(|(a, b)| a != b).unwrap_or(got.len().min(want.len()));
                        failures.push(format!("{case} round {round} mode {mode}: first differing ID at {at}"));
                    }
                    Some(_) => {}
                }
            }
        }
        let reference = reference.unwrap();
        let paired = |m: usize| stats3(&rates[m].iter().zip(&rates[0]).map(|(s, p)| s - p).collect::<Vec<_>>());
        let ((p, p0, p1), (a, a0, a1), (l, l0, l1), (m, m0, m1)) = (stats3(&rates[0]), stats3(&rates[1]), stats3(&rates[2]), stats3(&rates[3]));
        let ((ad, ad0, ad1), (ld, ld0, ld1), (md, md0, md1)) = (paired(1), paired(2), paired(3));
        println!("SAMPLING_RATE {case} context={} tokens={tokens} plain={p:.2} [{p0:.2},{p1:.2}] plain_aa={a:.2} [{a0:.2},{a1:.2}] \
            lookup={l:.2} [{l0:.2},{l1:.2}] mtp={m:.2} [{m0:.2},{m1:.2}] aa_diff={ad:.2} [{ad0:.2},{ad1:.2}] \
            lookup_diff={ld:.2} [{ld0:.2},{ld1:.2}] mtp_diff={md:.2} [{md0:.2},{md1:.2}] decode_selections={:?}",
            prompt.len(), model.sampling_counts());
        let ls = lookup_stats.unwrap();
        let ms = mtp_stats.unwrap();
        println!("SAMPLING_STATS {case} lookup_only: passes={} by_width=1:{},2:{},4:{},8:{} proposed={} accepted={} tpp={:.3} \
            | mtp: passes={} by_width=1:{},2:{},4:{},8:{} lookup={:?} head={:?} drafted={} tpp={:.3}",
            ls.total(), ls.passes[1], ls.passes[2], ls.passes[4], ls.passes[8], ls.proposed, ls.accepted,
            (tokens - 1) as f64 / ls.total() as f64,
            ms.total(), ms.passes[1], ms.passes[2], ms.passes[4], ms.passes[8], ms.lookup, ms.head, ms.drafted,
            (tokens - 1) as f64 / ms.total() as f64);
        // The greedy output of the same prompt, plain steps from the same state.
        model.set_sampling(None).unwrap();
        restore(&mut model, &mut head);
        let greedy = plain(&mut model, greedy_first);
        model.set_sampling(Some(params)).unwrap();
        println!("SAMPLING_LOOP {case} sampled={:?} greedy={:?}", loop_start(&reference), loop_start(&greedy));
        println!("SAMPLING_TEXT {case} sampled={:?}", text(&reference));
        println!("SAMPLING_TEXT {case} greedy={:?}", text(&greedy));
        println!("SAMPLING_IDS {case} sampled={reference:?}");
    }
    println!("SAMPLING_MEASURE failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The chat format against the reference engine: the token IDs llama.cpp's
/// server produced (`/apply-template`, then `/tokenize` with special
/// parsing) for each request in `tests/fixtures/chat` (or
/// `LWIE_CHAT_REFERENCE`): `NAME.json` requests, `NAME.template.json` and
/// `NAME.tokens.json` results.
#[test]
#[ignore = "reads the GGUF's tokenizer and the reference engine's output"]
fn sampling_chat_format_matches_the_reference_engine() {
    let dir = std::path::PathBuf::from(env::var_os("LWIE_CHAT_REFERENCE")
        .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/chat").into()));
    let (bpe, specials) = tokenizer();
    let mut names: Vec<String> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".tokens.json")).map(|n| n.trim_end_matches(".tokens.json").to_owned()).collect();
    names.sort();
    assert!(!names.is_empty());
    let mut failures = Vec::new();
    for name in &names {
        let request = Request::from_json(&fs::read_to_string(dir.join(format!("{name}.json"))).unwrap()).unwrap();
        let want = int_array(&fs::read_to_string(dir.join(format!("{name}.tokens.json"))).unwrap(), "tokens");
        let template = fs::read_to_string(dir.join(format!("{name}.template.json"))).unwrap();
        let rendered = chat::Json::parse(&template).unwrap().get("prompt").and_then(chat::Json::as_str).unwrap().to_owned();
        let text_equal = request.render().unwrap() == rendered;
        let got = chat::prompt(&request, &specials, &bpe).unwrap();
        println!("SAMPLING_CHAT {name} ids={} text_equal={text_equal} ids_equal={}", got.len(), got == want);
        if !text_equal || got != want { failures.push(name.clone()); }
    }
    assert!(failures.is_empty(), "{failures:?}");
}

/// Two requests in one session with sampling: sequence s, drawing with
/// seed S + s, returns the IDs it returns alone with that seed. The two
/// chat requests (or `LWIE_PAIR_IDS=A.json,B.json`), `LWIE_SAMPLING_TOKENS`
/// tokens (default 512), the pair's prompts consumed as the console does.
#[cfg(feature = "sequences")]
#[test]
#[ignore = "loads OmniCoder three times and generates thousands of tokens; requires exclusive machine access"]
fn sampling_pair_returns_each_sequence_alone() {
    let tokens: usize = env::var("LWIE_SAMPLING_TOKENS").map_or(512, |v| v.parse().unwrap());
    let seed: u64 = env::var("LWIE_SAMPLING_SEED").map_or(20261219, |v| v.parse().unwrap());
    let blocked = env::var("LWIE_PREFILL").is_ok_and(|v| v == "fp16");
    let mode = env::var("LWIE_PAIR_MODE").unwrap_or_else(|_| "plain".into());
    let prompts: Vec<Vec<u32>> = match env::var("LWIE_PAIR_IDS") {
        Ok(paths) => paths.split(',').map(|p| {
            let text = fs::read_to_string(p).unwrap();
            let open = text.find('[').unwrap();
            let close = text.rfind(']').unwrap();
            text[open + 1..close].split(',').map(|s| s.trim().parse().unwrap()).collect()
        }).collect(),
        Err(_) => {
            let (bpe, specials) = tokenizer();
            chat_cases().iter().map(|(_, r)| chat::prompt(r, &specials, &bpe).unwrap()).collect()
        }
    };
    let capacity = prompts.iter().map(Vec::len).max().unwrap() + tokens + 2 * crate::speculate::MAX_WIDTH;
    let path = gguf();
    let len = fs::metadata(&path).unwrap().len();
    let prefill = |model: &mut NativeModel| {
        model.enable_speculation().unwrap();
        model.set_blocked_prefill(blocked).unwrap();
        model.set_hybrid_prefill(blocked).unwrap();
        model.set_fp16_prefill(blocked).unwrap();
    };
    let pair = {
        let mut model = NativeModel::load_sequences(BufReader::new(File::open(&path).unwrap()), len, capacity, 2).unwrap();
        prefill(&mut model);
        // The passes of this check have to keep the bits of plain steps.
        model.set_matrix_products(false).unwrap();
        model.set_sampling(Some(Params::recommended(seed))).unwrap();
        let refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        // `LWIE_PAIR_MODE=plain|lookup|mtp`: the plain joint loop or the speculative one.
        let started = Instant::now();
        let outputs: Vec<Vec<u32>> = match mode.as_str() {
            "plain" => {
                let joint = crate::native_model::sequences::generate(&mut model, &refs, &[tokens, tokens], u32::MAX).unwrap();
                println!("SAMPLING_PAIR mode=plain steps_by_live={:?}", joint.steps_by_live);
                joint.sequences.into_iter().map(|g| g.output).collect()
            }
            _ => {
                let mut head = (mode == "mtp").then(|| {
                    let mut h = MtpHead::load(&model, env::var_os("LWIE_MTP_GGUF").unwrap()).unwrap();
                    h.set_variants(&[env::var("LWIE_MTP_VOCAB").map_or(DraftVocab::High(131072), |v| v.parse().unwrap())]).unwrap();
                    h
                });
                let joint = crate::native_model::sequences::generate_speculative(&mut model, &refs, &[tokens, tokens],
                    u32::MAX, head.as_mut()).unwrap();
                println!("SAMPLING_PAIR mode={mode} lookup={:?} head={:?}", joint.lookup, joint.head);
                joint.joint.sequences.into_iter().map(|g| g.output).collect()
            }
        };
        let generated: usize = outputs.iter().map(|o| o.len() - 1).sum();
        println!("SAMPLING_PAIR mode={mode} seconds={:.1} tokens={generated} counts={:?}",
            started.elapsed().as_secs_f64(), model.sampling_counts());
        outputs
    };
    let mut failures = Vec::new();
    for (s, prompt) in prompts.iter().enumerate() {
        let mut model = load(capacity);
        prefill(&mut model);
        model.set_sampling(Some(Params::recommended(seed + s as u64))).unwrap();
        let mut got = vec![model.greedy(prompt).unwrap()];
        while got.len() < tokens { let next = model.greedy(&[*got.last().unwrap()]).unwrap(); got.push(next); }
        let same = got == pair[s];
        println!("SAMPLING_PAIR sequence={s} seed={} prompt={} tokens={} equal_alone={same}", seed + s as u64, prompt.len(), got.len());
        if !same {
            let at = got.iter().zip(&pair[s]).position(|(a, b)| a != b).unwrap_or(got.len().min(pair[s].len()));
            failures.push(format!("sequence {s}: first differing ID at {at}"));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
