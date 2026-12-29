//! The speculative pass and its rollback against plain single-position steps
//! on the real model: tokens, logits, recurrent state, convolution history
//! and K/V slots must be bit-identical.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf [LWIE_TEST_LONG_DUMP=/path/to/python-3000.json] \
//!   cargo test --release --lib --features speculative,... -- --ignored --nocapture speculative_
//! ```
use super::*;
use crate::{
    agreement::Accepted,
    attention_inputs::KV_SLOT_BYTES,
    decode_workspace::Persistent,
    propose::{Proposer, SuffixConfig, SuffixLookup},
    speculate::MAX_WIDTH,
};
use std::{
    env,
    fs::{self, File},
    io::BufReader,
};

const VOCAB_BYTES: usize = VOCABULARY as usize * 4;
const QUIJOTE: [u32; 13] = [
    1642, 632, 32779, 401, 1147, 855, 6245, 11, 401, 185523, 12371, 874, 220,
];

/// The integers of the JSON array under `key`.
pub(super) fn int_array(text: &str, key: &str) -> Vec<u32> {
    let start = text.find(&format!("\"{key}\"")).expect("key in dump");
    let open = start + text[start..].find('[').unwrap();
    let close = open + text[open..].find(']').unwrap();
    text[open + 1..close]
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn load(capacity: usize) -> NativeModel {
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load(BufReader::new(file), len, capacity).unwrap();
    model.enable_speculation().unwrap();
    model
}

/// Prompts: Don Quixote's 13 IDs, and the long dump's prompt when given.
fn prompts() -> Vec<Vec<u32>> {
    let mut all = vec![QUIJOTE.to_vec()];
    if let Some(path) = env::var_os("LWIE_TEST_LONG_DUMP").filter(|p| !p.is_empty()) {
        all.push(int_array(&fs::read_to_string(path).unwrap(), "prompt_ids"));
    }
    all
}

type Saved = Vec<Vec<u8>>;

/// Every persistent range in full, to return to a prefix exactly.
fn save(model: &mut NativeModel) -> Saved {
    ranges(model, 0, model.bindings.workspace.capacity())
        .into_iter()
        .map(|(s, len)| buffer_bytes(&mut model.buffers, s, len).unwrap().to_vec())
        .collect()
}

fn restore(model: &mut NativeModel, saved: &Saved, position: usize) {
    for ((s, len), bytes) in ranges(model, 0, model.bindings.workspace.capacity())
        .into_iter()
        .zip(saved)
    {
        buffer_bytes(&mut model.buffers, s, len)
            .unwrap()
            .copy_from_slice(bytes);
    }
    model.position = position;
}

/// Recurrent state and history in full, K/V slots `from..to`.
fn ranges(model: &NativeModel, from: usize, to: usize) -> Vec<(Slice, usize)> {
    let mut out = Vec::new();
    for p in model.bindings.workspace.persistent() {
        match *p {
            Persistent::Recurrent { history, state } => out.extend([
                (history.start, history.byte_len),
                (state.start, state.byte_len),
            ]),
            Persistent::Attention { key, value } => {
                for r in [key, value] {
                    out.push((
                        Slice {
                            byte_offset: r.start.byte_offset + from * KV_SLOT_BYTES,
                            ..r.start
                        },
                        (to - from) * KV_SLOT_BYTES,
                    ));
                }
            }
        }
    }
    out
}

fn capture(model: &mut NativeModel, from: usize, to: usize) -> Saved {
    ranges(model, from, to)
        .into_iter()
        .map(|(s, len)| buffer_bytes(&mut model.buffers, s, len).unwrap().to_vec())
        .collect()
}

/// Describe the first difference of each differing range.
fn differences(what: &str, a: &Saved, b: &Saved) -> Vec<String> {
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .map(|(i, (x, y))| {
            let first = x.iter().zip(y.iter()).position(|(p, q)| p != q).unwrap();
            let count = x.chunks(4).zip(y.chunks(4)).filter(|(p, q)| p != q).count();
            format!("{what}: range {i} differs in {count} words, first at byte {first}")
        })
        .collect()
}

fn logits(model: &mut NativeModel) -> Vec<u8> {
    let at = model.bindings.workspace.output().logits;
    buffer_bytes(&mut model.buffers, at, VOCAB_BYTES)
        .unwrap()
        .to_vec()
}

/// Plain steps over `ids`: the token after each and its logits.
fn plain(model: &mut NativeModel, ids: &[u32]) -> (Vec<u32>, Vec<Vec<u8>>) {
    ids.iter()
        .map(|&id| {
            let t = model.greedy(&[id]).unwrap();
            (t, logits(model))
        })
        .unzip()
}

/// Logits of the pruned plain path: every row it scored must match the pass.
fn logit_differences(position: usize, plain: &[u8], pass: &[u8]) -> Vec<String> {
    let mut scored = 0;
    let mut bad = 0;
    for (p, q) in plain.chunks(4).zip(pass.chunks(4)) {
        if f32::from_le_bytes(p.try_into().unwrap()).is_finite() {
            scored += 1;
            if p != q {
                bad += 1;
            }
        }
    }
    if scored == 0 || bad != 0 {
        vec![format!(
            "logits at {position}: {bad} of {scored} scored rows differ"
        )]
    } else {
        vec![]
    }
}

/// The model's own continuation of `first` for `count` tokens, from `saved`.
fn continuation(
    model: &mut NativeModel,
    saved: &Saved,
    start: usize,
    first: u32,
    count: usize,
) -> Vec<u32> {
    restore(model, saved, start);
    let mut out = vec![first];
    while out.len() < count + 1 {
        let next = model.greedy(&[*out.last().unwrap()]).unwrap();
        out.push(next);
    }
    out
}

#[test]
#[ignore = "loads OmniCoder and runs the GPU; requires exclusive machine access"]
fn speculative_pass_leaves_the_tokens_logits_and_state_of_plain_steps() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for prompt in prompts() {
        let mut model = load(prompt.len() + 40);
        let mut first = model.greedy(&prompt).unwrap();
        for offset in 0..3 {
            // Starts at three residues of the convolution ring.
            if offset > 0 {
                first = model.greedy(&[first]).unwrap();
            }
            let start = model.position;
            let saved = save(&mut model);
            let own = continuation(&mut model, &saved, start, first, 8);
            let foreign: Vec<u32> = std::iter::once(first)
                .chain((1..8).map(|i| 1000 + 7919 * i))
                .collect();
            for n in [2, 3, 4, 5, 6, 7, 8] {
                for (kind, ids) in [("own", &own[..n]), ("foreign", &foreign[..n])] {
                    let case = format!("prompt {} start {start} n {n} {kind}", prompt.len());
                    restore(&mut model, &saved, start);
                    let (tokens, plain_logits) = plain(&mut model, ids);
                    let plain_state = capture(&mut model, start, start + n);
                    restore(&mut model, &saved, start);
                    let pass_tokens = model.run_pass(ids).unwrap();
                    let pass_state = capture(&mut model, start, start + n);
                    if tokens != pass_tokens {
                        failures.push(format!("{case}: tokens {tokens:?} against {pass_tokens:?}"));
                    }
                    for i in 0..n {
                        let spec = model.speculation.as_ref().unwrap().scratch.logits(i);
                        let pass_logits =
                            model.speculation_bytes(spec, VOCAB_BYTES).unwrap().to_vec();
                        failures.extend(
                            logit_differences(i, &plain_logits[i], &pass_logits)
                                .into_iter()
                                .map(|d| format!("{case}: {d}")),
                        );
                    }
                    failures.extend(differences(&case, &plain_state, &pass_state));
                    checked += 1;
                    println!(
                        "SPEC_PASS {case} tokens={tokens:?} same={}",
                        tokens == pass_tokens
                    );
                }
            }
            restore(&mut model, &saved, start);
        }
    }
    println!("SPEC_PASS cases={checked} failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn median(v: &mut [f64]) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

/// Same session, per dump in `LWIE_TEST_DUMPS`: prefill the prompt once
/// (plain steps, as the dumps were made), then alternate plain and
/// speculative generation from that exact state, `LWIE_SPEC_PAIRS` pairs
/// (default 5) for each length in `LWIE_SPEC_TOKENS` (default 100,512, plus
/// the stretch before the Don Quixote loops). Every run must return the
/// dump's IDs. Also times a pass of each width and its rollback.
#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn speculative_measure_against_plain_on_the_dumps() {
    use std::time::Instant;
    let dir = env::var_os("LWIE_TEST_DUMPS").expect("point at the dump directory");
    let pairs: usize = env::var("LWIE_SPEC_PAIRS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let only = env::var("LWIE_SPEC_CASES").ok();
    let mut paths: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    paths.sort();
    let mut failures = Vec::new();
    for path in paths {
        let case = path.file_stem().unwrap().to_string_lossy().to_string();
        if only
            .as_ref()
            .is_some_and(|o| !o.split(',').any(|c| c == case))
        {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let (prompt, expected) = (
            int_array(&text, "prompt_ids"),
            int_array(&text, "output_ids"),
        );
        let mut lengths: Vec<usize> = env::var("LWIE_SPEC_TOKENS")
            .ok()
            .map(|v| v.split(',').map(|s| s.parse().unwrap()).collect())
            .unwrap_or(vec![100, 512]);
        match case.as_str() {
            "quijote-13" => lengths.push(284),
            "quijote-3000" => lengths.push(87),
            _ => {}
        }
        let mut model = load(prompt.len() + expected.len() + MAX_WIDTH);
        let started = Instant::now();
        let first = model.greedy(&prompt).unwrap();
        println!(
            "SPEC_CASE {case} prompt={} first_token_ms={:.0}",
            prompt.len(),
            started.elapsed().as_secs_f64() * 1e3
        );
        if first != expected[0] {
            failures.push(format!(
                "{case}: first token {first} against {}",
                expected[0]
            ));
        }
        let start = model.position;
        let saved = save(&mut model);

        // Pass cost: a pass of each width over arbitrary IDs, then its rollback to one kept position.
        let mut step = Vec::new();
        for _ in 0..12 {
            restore(&mut model, &saved, start);
            let t = Instant::now();
            model.greedy(&[first]).unwrap();
            step.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let (plain_ms, ..) = median(&mut step);
        for width in [2, 4, 5, 6, 8] {
            let ids: Vec<u32> = std::iter::once(first)
                .chain((1..width as u32).map(|i| 1000 + 7919 * i))
                .collect();
            let (mut pass, mut back) = (Vec::new(), Vec::new());
            for _ in 0..12 {
                restore(&mut model, &saved, start);
                let t = Instant::now();
                model.run_pass(&ids).unwrap();
                pass.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                model.replay(1).unwrap();
                back.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let ((p, p0, p1), (r, r0, r1)) = (median(&mut pass), median(&mut back));
            println!("SPEC_COST {case} width={width} plain_ms={plain_ms:.2} pass_ms={p:.2} [{p0:.2},{p1:.2}] \
                rollback_ms={r:.2} [{r0:.2},{r1:.2}] pass_over_plain={:.3}", p / plain_ms);
        }

        if env::var_os("LWIE_SPEC_COST_ONLY").is_some() {
            continue;
        }
        for &tokens in &lengths {
            let want = &expected[..tokens];
            let mut rates = [Vec::new(), Vec::new()];
            let mut last_stats = None;
            for pair in 0..pairs {
                for k in 0..2 {
                    let speculative = (pair + k) % 2 == 1;
                    restore(&mut model, &saved, start);
                    let t = Instant::now();
                    let got = if speculative {
                        let mut proposer = SuffixLookup::new(SuffixConfig::default());
                        proposer.reserve(model.capacity());
                        proposer.observe(&prompt);
                        proposer.observe(&[first]);
                        let (got, stats) = crate::speculate::generate(
                            &mut model,
                            &mut proposer,
                            first,
                            tokens,
                            u32::MAX,
                        )
                        .unwrap();
                        last_stats = Some(stats);
                        got
                    } else {
                        let mut got = vec![first];
                        while got.len() < tokens {
                            let next = model.greedy(&[*got.last().unwrap()]).unwrap();
                            got.push(next);
                        }
                        got
                    };
                    let seconds = t.elapsed().as_secs_f64();
                    if got != want {
                        let at = got
                            .iter()
                            .zip(want)
                            .position(|(a, b)| a != b)
                            .unwrap_or(got.len().min(want.len()));
                        failures.push(format!(
                            "{case} {tokens} {}: first differing ID at {at}",
                            if speculative { "speculative" } else { "plain" }
                        ));
                    }
                    rates[usize::from(speculative)].push((tokens - 1) as f64 / seconds);
                }
            }
            let gains: Vec<f64> = rates[1]
                .iter()
                .zip(&rates[0])
                .map(|(s, p)| s / p - 1.0)
                .collect();
            let (mut plain_rates, mut spec_rates, mut gains) =
                (rates[0].clone(), rates[1].clone(), gains);
            let ((pm, p0, p1), (sm, s0, s1), (gm, g0, g1)) = (
                median(&mut plain_rates),
                median(&mut spec_rates),
                median(&mut gains),
            );
            let stats = last_stats.unwrap();
            println!("SPEC_RATE {case} tokens={tokens} plain_tok_s={pm:.2} [{p0:.2},{p1:.2}] spec_tok_s={sm:.2} [{s0:.2},{s1:.2}] \
                gain={:.1}% [{:.1},{:.1}] passes={} by_width=1:{},2:{},4:{},5:{},6:{},8:{} proposed={} accepted={} tokens_per_pass={:.3}",
                gm * 100.0, g0 * 100.0, g1 * 100.0, stats.total(), stats.passes[1], stats.passes[2], stats.passes[4], stats.passes[5], stats.passes[6],
                stats.passes[8], stats.proposed, stats.accepted, (tokens - 1) as f64 / stats.total() as f64);
        }
    }
    println!("SPEC_MEASURE failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "loads OmniCoder and runs the GPU; requires exclusive machine access"]
fn speculative_rollback_leaves_the_state_of_the_kept_plain_steps() {
    let mut failures = Vec::new();
    let mut checked = 0;
    for prompt in prompts() {
        let mut model = load(prompt.len() + 40);
        let first = model.greedy(&prompt).unwrap();
        let start = model.position;
        let saved = save(&mut model);
        let own = continuation(&mut model, &saved, start, first, 9);
        for n in [2, 3, 4, 5, 6, 7, 8] {
            for keep in 1..=n {
                let case = format!("prompt {} n {n} keep {keep}", prompt.len());
                // Proposals agree up to `keep`; the one after is wrong.
                let mut pass = own[..n].to_vec();
                if keep < n {
                    pass[keep] = own[keep] ^ 1;
                }
                restore(&mut model, &saved, start);
                let verdict = model.speculate(&pass).unwrap();
                let expected = Accepted {
                    keep,
                    next: own[keep],
                };
                if verdict != expected {
                    failures.push(format!("{case}: verdict {verdict:?} against {expected:?}"));
                }
                if model.position != start + keep {
                    failures.push(format!("{case}: position {}", model.position));
                }
                let spec_state = capture(&mut model, start, start + keep);
                let spec_next = model.greedy(&[verdict.next]).unwrap();
                let (spec_logits, spec_after) = (
                    logits(&mut model),
                    capture(&mut model, start, start + keep + 1),
                );

                restore(&mut model, &saved, start);
                plain(&mut model, &own[..keep]);
                let plain_state = capture(&mut model, start, start + keep);
                let plain_next = model.greedy(&[own[keep]]).unwrap();
                let (plain_logits, plain_after) = (
                    logits(&mut model),
                    capture(&mut model, start, start + keep + 1),
                );

                failures.extend(differences(
                    &format!("{case} after the pass"),
                    &plain_state,
                    &spec_state,
                ));
                failures.extend(differences(
                    &format!("{case} after the next step"),
                    &plain_after,
                    &spec_after,
                ));
                if spec_next != plain_next {
                    failures.push(format!(
                        "{case}: next step {spec_next} against {plain_next}"
                    ));
                }
                if spec_logits != plain_logits {
                    failures.push(format!("{case}: next step logits differ"));
                }
                checked += 1;
            }
        }
    }
    println!("SPEC_ROLLBACK cases={checked} failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// What `PASS_COST` holds: a pass of each number of rows with its rollback,
/// over a plain step, in mirrored order. `LWIE_SPEC_PROMPT` is a JSON array of
/// IDs, `LWIE_SPEC_CONTEXTS` the lengths of it to read (default 64,2000,10000)
/// and `LWIE_SPEC_ROUNDS` the rounds (default 24).
#[cfg(feature = "prefill-fp16")]
#[test]
#[ignore = "loads OmniCoder and times whole passes; requires exclusive machine access"]
fn measure_whole_passes_by_rows() {
    let text =
        fs::read_to_string(env::var_os("LWIE_SPEC_PROMPT").expect("point at a JSON array of IDs"))
            .unwrap();
    let prompt: Vec<u32> = text
        .trim()
        .trim_matches(['[', ']'])
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();
    let contexts = env::var("LWIE_SPEC_CONTEXTS").unwrap_or_else(|_| "64,2000,10000".into());
    let rounds: usize = env::var("LWIE_SPEC_ROUNDS").map_or(24, |v| v.parse().unwrap());
    const ROWS: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    for context in contexts.split(',').map(|c| c.parse::<usize>().unwrap()) {
        let mut model = load(context + (rounds + 2) * ROWS.len() + MAX_WIDTH);
        model.set_fp16_prefill(true).unwrap();
        let mut id = model.greedy(&prompt[..context]).unwrap();
        let mut times = vec![Vec::new(); ROWS.len()];
        for round in 0..rounds + 2 {
            let mut order: Vec<usize> = (0..ROWS.len()).collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for i in order {
                let pass: Vec<u32> = std::iter::once(id)
                    .chain((1..ROWS[i] as u32).map(|j| 1000 + 7919 * j))
                    .collect();
                let started = std::time::Instant::now();
                let verdict = model.speculate(&pass).unwrap();
                let ms = started.elapsed().as_secs_f64() * 1e3;
                if round >= 2 && verdict.keep == 1 {
                    times[i].push(ms);
                }
                id = verdict.next;
            }
        }
        let (plain, ..) = median(&mut times[0]);
        for (rows, times) in ROWS.iter().zip(&mut times) {
            let (ms, least, most) = median(times);
            println!("SPEC_WHOLE context={context} rows={rows} ms={ms:.3} [{least:.3},{most:.3}] over_plain={:.3} n={}",
                ms / plain, times.len());
        }
    }
}
