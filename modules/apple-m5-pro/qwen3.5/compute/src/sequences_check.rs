//! Two sequences in one session against each sequence alone, on the real
//! model: tokens, logits, recurrent state, convolution history and K/V
//! slots must be bit-identical; then the joint loop against plain greedy
//! generation on the dumps, and its timing.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf [LWIE_TEST_LONG_DUMP=/path/to/python-3000.json] \
//!   cargo test --release --lib --features prefill-fp16,kv-fp16,kv-shared,split-ffn,ffn-down-tile,\
//!   recurrent-gates-fused,vocab-prune,attention-chunked,speculative,sequences -- --ignored --nocapture sequences_
//! ```
use super::*;
use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent, metal::Slice};
use std::{
    collections::hash_map::DefaultHasher,
    env,
    fs::{self, File},
    hash::{Hash, Hasher},
    io::BufReader,
};

const VOCAB_BYTES: usize = VOCABULARY as usize * 4;
const QUIJOTE: [u32; 13] = [
    1642, 632, 32779, 401, 1147, 855, 6245, 11, 401, 185523, 12371, 874, 220,
];
pub(super) const PYTHON: &str = include_str!("../tests/fixtures/python_decode_3000.py");
pub(super) const QUIJOTE_TEXT: &str = include_str!("../tests/fixtures/quijote_3000.txt");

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

fn model_path() -> std::ffi::OsString {
    env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")
}

pub(super) fn tokenizer() -> crate::bpe::ByteBpe {
    let file = File::open(model_path()).unwrap();
    let size = file.metadata().unwrap().len();
    crate::bpe::ByteBpe::from_gguf(
        crate::gguf::read_tokenizer(&mut BufReader::new(file), size).unwrap(),
    )
    .unwrap()
}

/// Two sequences, speculation enabled (every plain step then reads
/// attention with the pass's arithmetic), and the prefill `LWIE_PREFILL`
/// names (fp16 by default, as the validated console runs).
pub(super) fn load(capacity: usize) -> NativeModel {
    let file = File::open(model_path()).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load_sequences(BufReader::new(file), len, capacity, 2).unwrap();
    model.enable_speculation().unwrap();
    // The passes of this check have to keep the bits of plain steps.
    model.set_matrix_products(false).unwrap();
    match env::var("LWIE_PREFILL").as_deref() {
        Ok("serial") => {}
        Ok("blocked") => model.set_blocked_prefill(true).unwrap(),
        _ => model.set_fp16_prefill(true).unwrap(),
    }
    model
}

/// Sequence `s`'s recurrent states and rings in full, K/V slots `from..to`.
fn ranges(model: &NativeModel, s: usize, from: usize, to: usize) -> Vec<(Slice, usize)> {
    let mut out = Vec::new();
    for p in model.bindings.workspace.persistent_of(s).unwrap() {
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

/// One hash per range: 48 recurrent ranges then 16 K/V ranges.
pub(super) fn digest(model: &mut NativeModel, s: usize, from: usize, to: usize) -> Vec<u64> {
    ranges(model, s, from, to)
        .into_iter()
        .map(|(at, len)| {
            let mut h = DefaultHasher::new();
            buffer_bytes(&mut model.buffers, at, len)
                .unwrap()
                .hash(&mut h);
            h.finish()
        })
        .collect()
}

pub(super) fn differences(what: &str, a: &[u64], b: &[u64]) -> Vec<String> {
    let bad: Vec<usize> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .map(|(i, _)| i)
        .collect();
    if bad.is_empty() {
        vec![]
    } else {
        vec![format!(
            "{what}: ranges {bad:?} differ (0..48 recurrent, 48.. K/V)"
        )]
    }
}

pub(super) type Saved = Vec<Vec<u8>>;

/// Sequence `s`'s recurrent state in full; K/V slots of the prefix are
/// never rewritten by later steps, and later slots are written before read.
pub(super) fn save(model: &mut NativeModel, s: usize) -> Saved {
    ranges(model, s, 0, 0)
        .into_iter()
        .filter(|r| r.1 > 0)
        .map(|(at, len)| buffer_bytes(&mut model.buffers, at, len).unwrap().to_vec())
        .collect()
}

pub(super) fn restore(model: &mut NativeModel, s: usize, saved: &Saved, position: usize) {
    for ((at, len), bytes) in ranges(model, s, 0, 0)
        .into_iter()
        .filter(|r| r.1 > 0)
        .zip(saved)
    {
        buffer_bytes(&mut model.buffers, at, len)
            .unwrap()
            .copy_from_slice(bytes);
    }
    model.set_position_of(s, position);
}

fn plain_logits(model: &mut NativeModel) -> Vec<u8> {
    let at = model.bindings.workspace.output().logits;
    buffer_bytes(&mut model.buffers, at, VOCAB_BYTES)
        .unwrap()
        .to_vec()
}

fn pass_logits(model: &NativeModel, column: usize) -> Vec<u8> {
    let spec = model.speculation.as_ref().unwrap().scratch.logits(column);
    model.speculation_bytes(spec, VOCAB_BYTES).unwrap().to_vec()
}

/// Every row the pruned plain step scored must equal the pass's.
fn logit_differences(what: &str, plain: &[u8], pass: &[u8]) -> Vec<String> {
    let (mut scored, mut bad) = (0, 0);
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
            "{what}: {bad} of {scored} scored logit rows differ"
        )]
    } else {
        vec![]
    }
}

/// The two prompts of the state checks: Don Quixote's 13 IDs and the first
/// 62 IDs of the Python fixture (the two start at different residues of the
/// convolution ring and the second crosses a 64-position chunk), or the
/// long dump's prompt in place of the second when `LWIE_TEST_LONG_DUMP` is set.
pub(super) fn check_prompts() -> [Vec<u32>; 2] {
    let second = match env::var_os("LWIE_TEST_LONG_DUMP").filter(|p| !p.is_empty()) {
        Some(path) => int_array(&fs::read_to_string(path).unwrap(), "prompt_ids"),
        None => crate::text::encode(&tokenizer(), PYTHON).unwrap()[..62].to_vec(),
    };
    [QUIJOTE.to_vec(), second]
}

/// A sequence alone after its prompt: per step, the token, the logits and
/// the digest of the state; the first token is the prompt's.
pub(super) struct Alone {
    pub(super) tokens: Vec<u32>,
    pub(super) logits: Vec<Vec<u8>>,
    pub(super) states: Vec<Vec<u64>>,
}

pub(super) fn alone(model: &mut NativeModel, s: usize, prompt: &[u32], steps: usize) -> Alone {
    model.select(s).unwrap();
    model.reset().unwrap();
    let mut tokens = vec![model.greedy(prompt).unwrap()];
    let (mut logits, mut states) = (
        vec![plain_logits(model)],
        vec![digest(model, s, 0, prompt.len())],
    );
    for i in 0..steps {
        tokens.push(model.greedy(&[tokens[i]]).unwrap());
        logits.push(plain_logits(model));
        states.push(digest(model, s, 0, prompt.len() + i + 1));
    }
    Alone {
        tokens,
        logits,
        states,
    }
}

#[test]
#[ignore = "loads OmniCoder and runs the GPU; requires exclusive machine access"]
fn sequences_interleaved_steps_leave_each_sequence_as_alone() {
    const STEPS: usize = 20;
    let prompts = check_prompts();
    let mut model = load(prompts.iter().map(Vec::len).max().unwrap() + STEPS + MAX_WIDTH);
    let mut failures = Vec::new();
    // Each prompt alone, in sequence 0.
    let reference: Vec<Alone> = prompts
        .iter()
        .map(|p| alone(&mut model, 0, p, STEPS))
        .collect();
    for order in [[0, 1], [1, 0]] {
        // Prompt a in sequence order[a]; prompts and steps interleaved.
        let case = format!(
            "prompt 0 in sequence {}, prompt 1 in sequence {}",
            order[0], order[1]
        );
        for s in 0..2 {
            model.reset_sequence(s).unwrap();
        }
        let mut tokens = [Vec::new(), Vec::new()];
        for a in 0..2 {
            model.select(order[a]).unwrap();
            tokens[a].push(model.greedy(&prompts[a]).unwrap());
            failures.extend(logit_differences(
                &format!("{case}: prompt {a}"),
                &reference[a].logits[0],
                &plain_logits(&mut model),
            ));
        }
        for i in 0..STEPS {
            for a in 0..2 {
                model.select(order[a]).unwrap();
                let next = model.greedy(&[tokens[a][i]]).unwrap();
                tokens[a].push(next);
                if plain_logits(&mut model) != reference[a].logits[i + 1] {
                    failures.push(format!("{case}: prompt {a} step {i}: logits differ"));
                }
                let state = digest(&mut model, order[a], 0, prompts[a].len() + i + 1);
                failures.extend(differences(
                    &format!("{case}: prompt {a} step {i}"),
                    &reference[a].states[i + 1],
                    &state,
                ));
            }
        }
        for a in 0..2 {
            if tokens[a] != reference[a].tokens {
                failures.push(format!("{case}: prompt {a} tokens differ"));
            }
        }
        // Resetting one sequence leaves the other as it was.
        let kept = digest(&mut model, order[0], 0, prompts[0].len() + STEPS);
        model.reset_sequence(order[1]).unwrap();
        failures.extend(differences(
            &format!("{case}: after resetting the other"),
            &kept,
            &digest(&mut model, order[0], 0, prompts[0].len() + STEPS),
        ));
        if model.position_of(order[0]) != Some(prompts[0].len() + STEPS)
            || model.position_of(order[1]) != Some(0)
        {
            failures.push(format!("{case}: positions after reset"));
        }
        println!(
            "SEQ_INTERLEAVED {case} tokens_0={:?} same={}",
            &tokens[0][..4],
            tokens == [reference[0].tokens.clone(), reference[1].tokens.clone()]
        );
    }
    println!("SEQ_INTERLEAVED failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "loads OmniCoder and runs the GPU; requires exclusive machine access"]
fn sequences_lane_pass_leaves_each_sequence_as_its_plain_steps_alone() {
    const STEPS: usize = 12;
    let prompts = check_prompts();
    let mut model = load(prompts.iter().map(Vec::len).max().unwrap() + STEPS + MAX_WIDTH);
    let mut failures = Vec::new();
    let reference: Vec<Alone> = (0..2)
        .map(|a| alone(&mut model, a, &prompts[a], STEPS))
        .collect();
    // Back to each sequence's state after its prompt.
    for a in 0..2 {
        model.select(a).unwrap();
        model.reset().unwrap();
        assert_eq!(model.greedy(&prompts[a]).unwrap(), reference[a].tokens[0]);
    }
    let saved: Vec<Saved> = (0..2).map(|a| save(&mut model, a)).collect();
    // Schedules of lanes (sequence, IDs consumed) per pass: one token each,
    // the lanes swapped, and one lane of three next to a lane of one.
    let schedules: [(&str, &[[usize; 2]]); 3] = [
        ("one each", &[[1, 1]; STEPS]),
        ("one each, swapped", &[[1, 1]; STEPS]),
        (
            "three and one",
            &[[3, 1], [1, 3], [1, 1], [3, 1], [1, 1], [3, 1]],
        ),
    ];
    let mut checked = 0;
    for (name, schedule) in schedules {
        for a in 0..2 {
            restore(&mut model, a, &saved[a], prompts[a].len());
        }
        let mut done = [0_usize; 2];
        for (pass, counts) in schedule.iter().enumerate() {
            let order = if name.ends_with("swapped") ^ (pass % 2 == 1 && name == "three and one") {
                [1, 0]
            } else {
                [0, 1]
            };
            let ids: Vec<Vec<u32>> = (0..2)
                .map(|a| reference[a].tokens[done[a]..done[a] + counts[a]].to_vec())
                .collect();
            let lanes: Vec<(usize, &[u32])> = order.iter().map(|&a| (a, &ids[a][..])).collect();
            let tokens = model.run_lanes(&lanes, Pass::Full).unwrap();
            let mut column = 0;
            for &a in &order {
                for k in 0..counts[a] {
                    let step = done[a] + k;
                    let case =
                        format!("{name} pass {pass} sequence {a} step {step} column {column}");
                    if tokens[column] != reference[a].tokens[step + 1] {
                        failures.push(format!(
                            "{case}: token {} against {}",
                            tokens[column],
                            reference[a].tokens[step + 1]
                        ));
                    }
                    failures.extend(logit_differences(
                        &case,
                        &reference[a].logits[step + 1],
                        &pass_logits(&model, column),
                    ));
                    column += 1;
                }
                done[a] += counts[a];
                let state = digest(&mut model, a, 0, prompts[a].len() + done[a]);
                failures.extend(differences(
                    &format!("{name} pass {pass} sequence {a}"),
                    &reference[a].states[done[a]],
                    &state,
                ));
                checked += 1;
            }
        }
        println!(
            "SEQ_LANES {name} passes={} positions={:?} failures={}",
            schedule.len(),
            [model.position_of(0).unwrap(), model.position_of(1).unwrap()],
            failures.len()
        );
    }
    println!("SEQ_LANES checked={checked} failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Plain greedy generation of sequence `s` alone from `prompt`.
pub(super) fn plain_alone(
    model: &mut NativeModel,
    s: usize,
    prompt: &[u32],
    max: usize,
) -> Vec<u32> {
    model.select(s).unwrap();
    model.reset().unwrap();
    let mut out = vec![model.greedy(prompt).unwrap()];
    while out.len() < max {
        let next = model.greedy(&[*out.last().unwrap()]).unwrap();
        out.push(next);
    }
    out
}

/// Pairs of the dumps in `LWIE_TEST_DUMPS` (`LWIE_SEQ_PAIRS`, default
/// long with short, long with long, and the other two): the joint loop
/// must give each sequence exactly its own plain greedy IDs alone after the
/// same prefill, over `LWIE_SEQ_TOKENS` (default 512) tokens for the first
/// sequence and three quarters of that for the second, which drops out
/// first. Agreement with the dump itself is printed.
#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn sequences_joint_generation_returns_each_sequence_alone_ids_on_the_dumps() {
    let dir = env::var_os("LWIE_TEST_DUMPS").expect("point at the dump directory");
    let tokens: usize = env::var("LWIE_SEQ_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let pairs = env::var("LWIE_SEQ_PAIRS").unwrap_or(
        "python-3000+quijote-13,python-3000+quijote-3000,code-edit-store+python-trite-upper".into(),
    );
    let read = |case: &str| {
        let text =
            fs::read_to_string(std::path::Path::new(&dir).join(format!("{case}.json"))).unwrap();
        (
            int_array(&text, "prompt_ids"),
            int_array(&text, "output_ids"),
        )
    };
    let mut failures = Vec::new();
    for pair in pairs.split(',') {
        let cases: Vec<&str> = pair.split('+').collect();
        let dumps: Vec<_> = cases.iter().map(|c| read(c)).collect();
        let capacity = dumps.iter().map(|d| d.0.len()).max().unwrap() + tokens;
        let mut model = load(capacity);
        let prompts: Vec<&[u32]> = dumps.iter().map(|d| &d.0[..]).collect();
        // The second sequence stops first, so the first finishes in plain steps.
        let max = [tokens, tokens - tokens / 4];
        let joint = generate(&mut model, &prompts, &max, u32::MAX).unwrap();
        for (s, case) in cases.iter().enumerate() {
            let own = plain_alone(&mut model, 0, prompts[s], max[s]);
            let got = &joint.sequences[s].output;
            let first = |a: &[u32], b: &[u32]| a.iter().zip(b).position(|(x, y)| x != y);
            let dump = &dumps[s].1[..max[s].min(dumps[s].1.len())];
            println!("SEQ_PAIR {pair} sequence={s} case={case} same_as_alone={} first_difference={:?} same_as_dump={} \
                first_dump_difference={:?} first_token_ms={:.0} decode_tps={:.2} joint_tps={:.2}",
                got == &own, first(got, &own), &got[..] == dump, first(got, dump),
                joint.sequences[s].first_token.as_secs_f64() * 1e3,
                (got.len() - 1) as f64 / joint.sequences[s].decode.as_secs_f64(),
                (got.len() - 1) as f64 / joint.sequences[s].joint.as_secs_f64());
            if got != &own {
                failures.push(format!(
                    "{pair} sequence {s} ({case}): differs from alone at {:?}",
                    first(got, &own)
                ));
            }
        }
        let generated: usize = joint.sequences.iter().map(|g| g.output.len() - 1).sum();
        println!("SEQ_PAIR {pair} aggregate_tokens={generated} joint_ms={:.0} aggregate_tps={:.2} steps_by_live=1:{},2:{}",
            joint.joint.as_secs_f64() * 1e3, generated as f64 / joint.joint.as_secs_f64(),
            joint.steps_by_live[1], joint.steps_by_live[2]);
    }
    println!("SEQ_PAIR failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

pub(super) fn median(v: &[f64]) -> (f64, f64, f64) {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

/// The Python fixture and the first 3,000 IDs of the Don Quixote fixture,
/// each prefilled once in its own sequence. Then, from that exact state:
/// the time of a two-sequence pass against a plain step, and two sequences
/// generating `LWIE_SEQ_TOKENS` (default 512) tokens each in parallel
/// against the same two one after the other, `LWIE_SEQ_ROUNDS` (default 6)
/// rounds, each in the order parallel, serial, serial, parallel (alternated
/// every round), so each mode also gives its own A/A noise. Every run must
/// return the first serial run's IDs.
#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn sequences_measure_two_in_parallel_against_one_after_the_other() {
    let tokens: usize = env::var("LWIE_SEQ_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let rounds: usize = env::var("LWIE_SEQ_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let tokenizer = tokenizer();
    let python = crate::text::encode(&tokenizer, PYTHON).unwrap();
    let quijote = crate::text::encode(&tokenizer, QUIJOTE_TEXT).unwrap()[..3000].to_vec();
    assert_eq!(python.len(), 3000);
    let prompts = [python, quijote];
    let mut model = load(3000 + tokens + MAX_WIDTH);
    let mut firsts = [0; 2];
    for a in 0..2 {
        model.select(a).unwrap();
        model.reset().unwrap();
        let t = Instant::now();
        firsts[a] = model.greedy(&prompts[a]).unwrap();
        println!(
            "SEQ_MEASURE prompt {a} ids=3000 first_token_ms={:.0}",
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let saved: Vec<Saved> = (0..2).map(|a| save(&mut model, a)).collect();
    let back = |model: &mut NativeModel| {
        for a in 0..2 {
            restore(model, a, &saved[a], 3000);
        }
    };

    // A pass of two sequences against a plain step of each, at 3,000 tokens of context.
    let (mut plain, mut pass) = ([Vec::new(), Vec::new()], Vec::new());
    for _ in 0..15 {
        back(&mut model);
        for a in 0..2 {
            model.select(a).unwrap();
            let t = Instant::now();
            model.greedy(&[firsts[a]]).unwrap();
            plain[a].push(t.elapsed().as_secs_f64() * 1e3);
        }
        back(&mut model);
        let t = Instant::now();
        model
            .step_sequences(&[(0, firsts[0]), (1, firsts[1])])
            .unwrap();
        pass.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let ((p0, ..), (p1, ..), (q, q0, q1)) = (median(&plain[0]), median(&plain[1]), median(&pass));
    println!("SEQ_PASS plain_ms=[{p0:.2},{p1:.2}] pass_ms={q:.2} [{q0:.2},{q1:.2}] pass_over_plain={:.3}", q / ((p0 + p1) / 2.0));

    // Decode only: from the saved post-prompt state, the prompts' first tokens known.
    let serial = |model: &mut NativeModel| -> ([Vec<u32>; 2], [f64; 2]) {
        back(model);
        let mut out = [vec![firsts[0]], vec![firsts[1]]];
        let mut seconds = [0.0; 2];
        for a in 0..2 {
            model.select(a).unwrap();
            let t = Instant::now();
            while out[a].len() < tokens {
                let next = model.greedy(&[*out[a].last().unwrap()]).unwrap();
                out[a].push(next);
            }
            seconds[a] = t.elapsed().as_secs_f64();
        }
        (out, seconds)
    };
    let parallel = |model: &mut NativeModel| -> ([Vec<u32>; 2], f64) {
        back(model);
        let mut out = [vec![firsts[0]], vec![firsts[1]]];
        let t = Instant::now();
        while out[0].len() < tokens {
            let next = model
                .step_sequences(&[(0, *out[0].last().unwrap()), (1, *out[1].last().unwrap())])
                .unwrap();
            out[0].push(next[0]);
            out[1].push(next[1]);
        }
        (out, t.elapsed().as_secs_f64())
    };
    let generated = (tokens - 1) as f64;
    let (reference, _) = serial(&mut model);
    let mut failures = Vec::new();
    let (mut par, mut ser, mut ser_each) = (Vec::new(), Vec::new(), [Vec::new(), Vec::new()]);
    let (mut gain, mut aa_par, mut aa_ser) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..rounds {
        let order = if round % 2 == 0 {
            [true, false, false, true]
        } else {
            [false, true, true, false]
        };
        let (mut p, mut s) = (Vec::new(), Vec::new());
        for &is_parallel in &order {
            if is_parallel {
                let (out, seconds) = parallel(&mut model);
                if out != reference {
                    failures.push(format!("round {round}: parallel IDs differ"));
                }
                p.push(2.0 * generated / seconds);
            } else {
                let (out, seconds) = serial(&mut model);
                if out != reference {
                    failures.push(format!("round {round}: serial IDs differ"));
                }
                s.push(2.0 * generated / (seconds[0] + seconds[1]));
                for a in 0..2 {
                    ser_each[a].push(generated / seconds[a]);
                }
            }
        }
        println!("SEQ_ROUND {round} parallel_tps={p:.2?} serial_tps={s:.2?}");
        gain.push(((p[0] + p[1]) / (s[0] + s[1]) - 1.0) * 100.0);
        aa_par.push((p[1] / p[0] - 1.0) * 100.0);
        aa_ser.push((s[1] / s[0] - 1.0) * 100.0);
        par.extend(p);
        ser.extend(s);
    }
    let show = |v: &[f64]| {
        let (m, a, b) = median(v);
        format!("{m:.2} [{a:.2},{b:.2}]")
    };
    println!("SEQ_RATE tokens={tokens} rounds={rounds} aggregate_parallel_tps={} aggregate_serial_tps={} \
        per_sequence_parallel_tps={} serial_alone_tps=[{} ; {}] paired_gain_pct={} aa_parallel_pct={} aa_serial_pct={}",
        show(&par), show(&ser), show(&par.iter().map(|r| r / 2.0).collect::<Vec<_>>()),
        show(&ser_each[0]), show(&ser_each[1]), show(&gain), show(&aa_par), show(&aa_ser));
    println!("SEQ_MEASURE failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The token-only path can leave fewer finite logits than a full pass.
/// Check its state and every retained score against that full pass.
#[test]
#[ignore = "requires OmniCoder on Metal and exclusive machine access"]
fn sequences_greedy_pair_matches_full_pass_across_swaps() {
    const STEPS: usize = 6;
    let prompts = check_prompts();
    let mut model = load(prompts.iter().map(Vec::len).max().unwrap() + STEPS + MAX_WIDTH);
    let mut inputs = [0; 2];
    for s in 0..2 {
        model.select(s).unwrap();
        inputs[s] = model.greedy(&prompts[s]).unwrap();
    }
    let mut skipped = false;
    for step in 0..STEPS {
        let saved = [save(&mut model, 0), save(&mut model, 1)];
        let order = if step % 2 == 0 { [0, 1] } else { [1, 0] };
        let ids = order.map(|s| (s, std::slice::from_ref(&inputs[s])));
        let expected = model.run_lanes(&ids, Pass::Full).unwrap();
        let logits = [pass_logits(&model, 0), pass_logits(&model, 1)];
        let state = order.map(|s| digest(&mut model, s, 0, prompts[s].len() + step + 1));
        for s in 0..2 {
            restore(&mut model, s, &saved[s], prompts[s].len() + step);
        }
        let tokens = model
            .step_sequences(&order.map(|s| (s, inputs[s])))
            .unwrap();
        assert_eq!(tokens, expected);
        for (i, s) in order.into_iter().enumerate() {
            inputs[s] = tokens[i];
            assert_eq!(
                digest(&mut model, s, 0, prompts[s].len() + step + 1),
                state[i]
            );
            let kept = pass_logits(&model, i);
            assert!(logit_differences("greedy pair", &kept, &logits[i]).is_empty());
            skipped |= kept != logits[i];
        }
    }
    assert!(
        skipped,
        "expected the pair to prove at least one row cannot win"
    );
}

#[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
#[test]
#[ignore = "loads the 9B model and requires exclusive GPU access"]
fn sequences_short_split_pair_matches_logits_and_each_persistent_range() {
    if !crate::attention_inputs::KV_FP16_ENABLED {
        return;
    }
    use crate::attention_dispatch::{MatrixReader, SHORT_PAIR_TEST};

    let mut model = load(520);
    let initial = check_prompts();
    assert!(
        model.bindings.vocab_prune.is_some(),
        "a packed vocabulary must keep its matching output route"
    );

    let check_selection = |token, logits: &[u8]| {
        let scores = logits
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().unwrap()));
        assert!(scores.clone().nth(token as usize).unwrap().is_finite());
        assert_eq!(
            crate::output::reference_greedy(&scores.collect::<Vec<_>>()),
            Some(token)
        );
    };
    for (lengths, plan, counts) in [
        ([62, 63], MatrixReader::Off, [0, 8, 8]),
        ([382, 383], MatrixReader::Off, [8, 0, 0]),
        (
            [62, 64],
            MatrixReader::From(1_u32.try_into().unwrap()),
            [0, 0, 0],
        ),
    ] {
        if cfg!(not(feature = "attention-matrix")) && !matches!(plan, MatrixReader::Off) {
            continue;
        }
        model.set_matrix_reader(plan).unwrap();
        let prompts = [0, 1].map(|s| {
            initial[s]
                .iter()
                .copied()
                .cycle()
                .take(lengths[s])
                .collect::<Vec<_>>()
        });
        let mut results = Vec::new();
        for enabled in [false, true] {
            SHORT_PAIR_TEST.set((enabled, 0));
            let mut first = [0; 2];
            for s in 0..2 {
                model.select(s).unwrap();
                model.reset().unwrap();
                for (offset, len) in ranges(&model, s, 0, model.capacity()) {
                    if len == model.capacity() * KV_SLOT_BYTES {
                        buffer_bytes(&mut model.buffers, offset, len)
                            .unwrap()
                            .fill(0xaa);
                    }
                }
                first[s] = model.greedy(&prompts[s]).unwrap();
                check_selection(first[s], &plain_logits(&mut model));
            }
            let mut next = first;
            let mut previous_count = 0;
            let mut steps = Vec::new();
            for (step, count) in counts.into_iter().enumerate() {
                let order = if step % 2 == 0 { [0, 1] } else { [1, 0] };
                let pair = order.map(|s| (s, next[s]));
                let tokens = model.step_sequences(&pair).unwrap();
                for (&sequence, &token) in order.iter().zip(&tokens) {
                    next[sequence] = token;
                }
                let actual = SHORT_PAIR_TEST.get().1;
                assert_eq!(actual - previous_count, if enabled { count } else { 0 });
                previous_count = actual;
                let logits = [0, 1].map(|i| pass_logits(&model, i));
                let normalized = [0, 1].map(|i| {
                    let row = model.speculation.as_ref().unwrap().scratch.final_row(i);
                    model
                        .speculation_bytes(row, crate::qwen35::WIDTH as usize * 4)
                        .unwrap()
                        .to_vec()
                });
                for (i, &token) in tokens.iter().enumerate() {
                    check_selection(token, &logits[i]);
                }
                steps.push((tokens, logits, normalized));
            }

            // A mixed-width eager pass and a journal staging pass must stay
            // separate even when both sequences are within the short range.
            let mixed = model
                .run_lanes(
                    &[(0, &[next[0]][..]), (1, &[next[1], 123][..])],
                    Pass::Tokens,
                )
                .unwrap();
            assert_eq!(SHORT_PAIR_TEST.get().1, previous_count);
            let one = [mixed[0]];
            let other = [mixed[2], 456];
            let mut journal = None;
            let verdict = model
                .speculate_with_journal(&[(0, &one), (1, &other)], &mut journal)
                .unwrap();
            model.drain_journal(&mut journal).unwrap();
            assert_eq!(SHORT_PAIR_TEST.get().1, previous_count);

            let positions = [0, 1].map(|s| model.position_of(s).unwrap());
            let mut state = Vec::new();
            for s in 0..2 {
                for (offset, len) in ranges(&model, s, 0, model.capacity()) {
                    state.push(
                        buffer_bytes(&mut model.buffers, offset, len)
                            .unwrap()
                            .to_vec(),
                    );
                }
            }
            results.push((first, steps, mixed, verdict, positions, state));
        }
        let a = &results[0];
        let b = &results[1];
        assert_eq!(a.0, b.0);
        for (i, ((a_token, a_logits, a_norm), (b_token, b_logits, b_norm))) in
            a.1.iter().zip(&b.1).enumerate()
        {
            assert_eq!(a_token, b_token);
            assert!(
                a_logits == b_logits,
                "greedy score buffers differ at pass {i}"
            );
            assert!(a_norm == b_norm, "normalized hidden differs at pass {i}");
        }
        assert_eq!((&a.2, &a.3, a.4), (&b.2, &b.3, b.4));
        for (i, (a, b)) in a.5.iter().zip(&b.5).enumerate() {
            assert!(a == b, "persistent range {i} differs");
        }
        let greedy_steps = a.1.iter().map(|(ids, _, _)| ids).collect::<Vec<_>>();
        eprintln!("short paired lengths={lengths:?} route={plan:?} paired_layers={counts:?} prompt_ids={:?} subsequent_ids={greedy_steps:?} score_bytes={} persistent_bytes={}",
                  a.0, 6 * VOCAB_BYTES, a.5.iter().map(Vec::len).sum::<usize>());
    }
    SHORT_PAIR_TEST.set((true, 0));
}

#[cfg(feature = "prefill-fp16")]
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU use"]
fn prepared_pair_reuses_fused_gate_input_without_setup() {
    check_prepared_pair_ffn_input(false);
}

#[cfg(feature = "prefill-fp16")]
#[test]
#[ignore = "loads OmniCoder and requires exclusive GPU use"]
fn prepared_pair_direct_half_rms_keeps_exact_ids_and_setup() {
    check_prepared_pair_ffn_input(true);
}

#[cfg(feature = "prefill-fp16")]
fn check_prepared_pair_ffn_input(direct_norm: bool) {
    use super::super::hybrid;
    fn prompt(key: &str, len: usize) -> Vec<u32> {
        fs::read_to_string(env::var_os(key).expect("point at a pinned ID array"))
            .unwrap()
            .trim()
            .trim_matches(|ch| ch == '[' || ch == ']')
            .split(',')
            .take(len)
            .map(|id| id.trim().parse().unwrap())
            .collect()
    }
    let a = prompt("LWIE_TEST_PROMPT_IDS", 4097);
    let b = prompt("LWIE_TEST_PROMPT_B_IDS", 2113);
    assert_eq!((a.len(), b.len()), (4097, 2113));
    let mut model = load(4224);
    assert!(model.prepare_plain_pair().unwrap());
    let handles = |m: &NativeModel| {
        let plan = m.blocked_prefill.as_ref().unwrap();
        let staging = m.prepared_pair.as_ref().unwrap().staging.as_ref().unwrap();
        (
            plan._buffer.as_ref().unwrap().0,
            plan.working_set_bytes,
            staging.handles.clone(),
            staging.bytes,
        )
    };
    let ready = handles(&model);
    let metal = model.metal_allocated_bytes();
    let setup = model.pipelines.register_setup_attempts;
    let half_rms = model.pipelines.half_ffn_rms_handle();
    assert!(!half_rms.is_null());
    assert_eq!(
        (model.position_of(0), model.position_of(1)),
        (Some(0), Some(0))
    );

    let mut gold: Option<(Vec<Vec<u32>>, Vec<Vec<u8>>)> = None;
    for (visit, enabled) in [false, true, true].into_iter().enumerate() {
        hybrid::FFN_INPUT_STAGING.set((direct_norm || enabled, 0));
        hybrid::FFN_HALF_RMS.set((direct_norm && enabled, 0));
        hybrid::LATE_ATTENTION_TEST_STAGED_BYTES.set(Some(0));
        let result = generate(&mut model, &[&a, &b], &[33, 33], u32::MAX).unwrap();
        let ids = result
            .sequences
            .into_iter()
            .map(|r| r.output)
            .collect::<Vec<_>>();
        assert_eq!(ids.iter().map(Vec::len).collect::<Vec<_>>(), [33, 33]);
        let reuse = hybrid::FFN_INPUT_STAGING.get().1;
        let rms = hybrid::FFN_HALF_RMS.get().1;
        assert_eq!(reuse, if direct_norm || enabled { 93 } else { 0 });
        assert_eq!(rms, if direct_norm && enabled { 93 } else { 0 });
        assert_eq!(model.pipelines.half_ffn_rms_handle(), half_rms);
        assert_eq!(model.pipelines.register_setup_attempts, setup);
        assert_eq!(handles(&model), ready);
        assert_eq!(model.metal_allocated_bytes(), metal);
        // While a prompt with several blocks runs, only their shared workspace is new.
        let shared = hybrid::SHARED_BYTES.take() as u64;
        assert_eq!(
            hybrid::LATE_ATTENTION_TEST_STAGED_BYTES.replace(None),
            Some(metal + shared)
        );
        let active = ranges(&model, 0, 0, a.len() + 32)
            .into_iter()
            .chain(ranges(&model, 1, 0, b.len() + 32))
            .collect::<Vec<_>>();
        if let Some((expected_ids, expected_ranges)) = &gold {
            assert_eq!(expected_ids, &ids);
            for (&(slot, len), bytes) in active.iter().zip(expected_ranges) {
                assert!(&*buffer_bytes(&mut model.buffers, slot, len).unwrap() == bytes.as_slice());
            }
        } else {
            let bytes: Vec<Vec<u8>> = active
                .iter()
                .map(|&(slot, len)| {
                    buffer_bytes(&mut model.buffers, slot, len)
                        .unwrap()
                        .to_vec()
                })
                .collect();
            gold = Some((ids.clone(), bytes));
        }
        println!("FFN_X_READY direct_norm={direct_norm} visit={visit} enabled={enabled} rms_half={rms} first_ids={},{} generates=33,33 live={} reused={reuse} plan={} staging={} metal={metal}",
            ids[0][0], ids[1][0], active.len(), ready.1, ready.3);
    }
    hybrid::FFN_INPUT_STAGING.set((true, 0));
    hybrid::FFN_HALF_RMS.set((true, 0));
}
