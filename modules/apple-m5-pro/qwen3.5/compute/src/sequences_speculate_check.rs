//! Speculation for two sequences in one session against each sequence
//! alone, on the real model: a lane's rollback leaves its sequence as its
//! plain steps and the other sequence as an accepted pass leaves it, bit for
//! bit; the joint speculative loop returns each sequence's own greedy IDs;
//! and its timing, with the pass cost table and the attention reader alone.
//!
//! ```sh
//! LWIE_TEST_GGUF=/path/to/omnicoder-9b-q8_0.gguf LWIE_MTP_GGUF=/path/to/Qwen3.5-9B-Q8_0.gguf \
//!   LWIE_TEST_DUMPS=/path/to/dumps cargo test --release --lib --features prefill-fp16,kv-fp16,kv-shared,\
//!   split-ffn,ffn-down-tile,recurrent-gates-fused,vocab-prune,attention-chunked,speculative,sequences,mtp \
//!   -- --ignored --nocapture --test-threads=1 sequences_speculat
//! ```
use super::sequences_check::{
    alone, check_prompts, differences, digest, int_array, load, median, plain_alone, restore, save,
    tokenizer, Alone, Saved, PYTHON, QUIJOTE_TEXT,
};
use super::*;
use std::{env, fs};

/// Pass `[tokens[done], ...]` of `rows` IDs whose first `keep - 1`
/// proposals are the sequence's own continuation `tokens` and the next differs.
fn lane_ids(tokens: &[u32], done: usize, rows: usize, keep: usize) -> Vec<u32> {
    (0..rows)
        .map(|i| {
            if i < keep {
                tokens[done + i]
            } else if i == keep {
                tokens[done + i] ^ 1
            } else {
                1000 + 7919 * i as u32
            }
        })
        .collect()
}

#[test]
#[ignore = "loads OmniCoder and runs the GPU; requires exclusive machine access"]
fn sequences_speculative_lanes_roll_back_each_sequence_to_its_plain_steps() {
    const STEPS: usize = 24;
    let prompts = check_prompts();
    let mut model = load(prompts.iter().map(Vec::len).max().unwrap() + STEPS + 2 * MAX_WIDTH);
    let mut failures = Vec::new();
    let reference: Vec<Alone> = (0..2)
        .map(|a| alone(&mut model, a, &prompts[a], STEPS + MAX_WIDTH))
        .collect();
    for a in 0..2 {
        model.select(a).unwrap();
        model.reset().unwrap();
        assert_eq!(model.greedy(&prompts[a]).unwrap(), reference[a].tokens[0]);
    }
    // (rows, keep) of sequence 0's lane and of sequence 1's: one lane
    // rejected at its first proposal next to one accepted whole, the other
    // way round, both rejected in part, both accepted, a lone anchor next to
    // a full lane, and the lanes in both orders.
    let schedule: [((usize, usize), (usize, usize), bool); 9] = [
        ((4, 1), (4, 4), false),
        ((4, 4), (4, 1), false),
        ((3, 2), (5, 3), true),
        ((2, 2), (2, 2), false),
        ((1, 1), (7, 7), true),
        ((7, 3), (1, 1), false),
        ((4, 1), (4, 4), true),
        ((2, 1), (3, 1), false),
        ((3, 1), (3, 3), true),
    ];
    let mut done = [0_usize; 2];
    for (pass, &(l0, l1, swapped)) in schedule.iter().enumerate() {
        let shape = [l0, l1];
        let ids: Vec<Vec<u32>> = (0..2)
            .map(|a| lane_ids(&reference[a].tokens, done[a], shape[a].0, shape[a].1))
            .collect();
        let order = if swapped { [1, 0] } else { [0, 1] };
        let lanes: Vec<(usize, &[u32])> = order.iter().map(|&a| (a, &ids[a][..])).collect();
        let verdicts = model.speculate_sequences(&lanes).unwrap();
        for (&a, verdict) in order.iter().zip(&verdicts) {
            let keep = shape[a].1;
            let case = format!("pass {pass} sequence {a} rows {} keep {keep}", shape[a].0);
            let want = crate::agreement::Accepted {
                keep,
                next: reference[a].tokens[done[a] + keep],
            };
            if *verdict != want {
                failures.push(format!("{case}: verdict {verdict:?} against {want:?}"));
            }
            done[a] += keep;
            if model.position_of(a) != Some(prompts[a].len() + done[a]) {
                failures.push(format!("{case}: position"));
            }
            let state = digest(&mut model, a, 0, prompts[a].len() + done[a]);
            failures.extend(differences(&case, &reference[a].states[done[a]], &state));
        }
    }
    // A plain step of each after the last pass gives the plain token and state.
    for a in 0..2 {
        model.select(a).unwrap();
        let next = model.greedy(&[reference[a].tokens[done[a]]]).unwrap();
        if next != reference[a].tokens[done[a] + 1] {
            failures.push(format!("sequence {a}: next plain step"));
        }
        let state = digest(&mut model, a, 0, prompts[a].len() + done[a] + 1);
        failures.extend(differences(
            &format!("sequence {a} after a plain step"),
            &reference[a].states[done[a] + 1],
            &state,
        ));
    }
    println!(
        "SEQ_ROLLBACK passes={} kept={done:?} failures={}",
        schedule.len(),
        failures.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The head named by `LWIE_MTP_GGUF`, with the vocabulary step of
/// `LWIE_MTP_VOCAB` (default `high:131072`), for the model's sequences.
#[cfg(feature = "mtp")]
fn load_head(model: &NativeModel) -> Option<Head> {
    let path = env::var_os("LWIE_MTP_GGUF")?;
    let mut head = Head::load(model, path).unwrap();
    let variant: crate::mtp::DraftVocab = env::var("LWIE_MTP_VOCAB")
        .unwrap_or_else(|_| super::super::mtp::DEFAULT_VOCAB.into())
        .parse()
        .unwrap();
    head.set_variants(&[variant]).unwrap();
    Some(head)
}

/// Speculative modes to run: `LWIE_SEQ_SPECULATE` (`lookup,mtp` by
/// default; `mtp` only in a build with the head and `LWIE_MTP_GGUF` set).
fn modes() -> Vec<String> {
    env::var("LWIE_SEQ_SPECULATE")
        .unwrap_or_else(|_| "lookup,mtp".into())
        .split(',')
        .filter(|m| {
            *m == "lookup"
                || (*m == "mtp" && cfg!(feature = "mtp") && env::var_os("LWIE_MTP_GGUF").is_some())
        })
        .map(String::from)
        .collect()
}

/// The dump pairs, speculating: the joint loop in each mode must give each
/// sequence its own plain greedy IDs alone (after the same prefill call);
/// the second sequence stops at three quarters of `LWIE_SEQ_TOKENS` (512).
#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn sequences_speculative_joint_returns_each_sequence_alone_ids_on_the_dumps() {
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
        let mut model =
            load(dumps.iter().map(|d| d.0.len()).max().unwrap() + tokens + 2 * MAX_WIDTH);
        let prompts: Vec<&[u32]> = dumps.iter().map(|d| &d.0[..]).collect();
        let max = [tokens, tokens - tokens / 4];
        let own: Vec<Vec<u32>> = (0..2)
            .map(|s| plain_alone(&mut model, 0, prompts[s], max[s]))
            .collect();
        #[cfg(feature = "mtp")]
        let mut head = load_head(&model);
        #[cfg(feature = "mtp")]
        println!(
            "SEQ_SPEC_DEFAULTS vocab={:?} prefill={:?}",
            head.as_ref().map(|h| h.variants().to_vec()),
            prompts
                .iter()
                .map(|p| super::super::mtp::PrefillHead::from_env()
                    .unwrap()
                    .for_prompt(p.len()))
                .collect::<Vec<_>>()
        );
        for mode in modes() {
            #[cfg(feature = "mtp")]
            let h = if mode == "mtp" { head.as_mut() } else { None };
            #[cfg(not(feature = "mtp"))]
            let h = None;
            let run = generate_speculative(&mut model, &prompts, &max, u32::MAX, h).unwrap();
            for s in 0..2 {
                let got = &run.joint.sequences[s].output;
                let first = got.iter().zip(&own[s]).position(|(x, y)| x != y);
                let dump = &dumps[s].1[..max[s].min(dumps[s].1.len())];
                println!("SEQ_SPEC_PAIR {pair} mode={mode} sequence={s} case={} same_as_alone={} first_difference={first:?} \
                    same_as_dump={} lookup={:?} head={:?} rows={:?} joint_tps={:.2}", cases[s], got == &own[s], &got[..] == dump,
                    run.lookup[s], run.head[s], run.rows[s],
                    (got.len() - 1) as f64 / run.joint.sequences[s].joint.as_secs_f64());
                if got != &own[s] {
                    failures.push(format!("{pair} {mode} sequence {s}: differs at {first:?}"));
                }
            }
            let generated: usize = run.joint.sequences.iter().map(|g| g.output.len() - 1).sum();
            println!(
                "SEQ_SPEC_PAIR {pair} mode={mode} aggregate_tps={:.2}",
                generated as f64 / run.joint.joint.as_secs_f64()
            );
        }
    }
    println!("SEQ_SPEC_PAIR failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Eight requests over the two fixtures that end one after another, so the
/// wide passes go on with fewer and fewer. They round, so a reply may leave the one its request gets alone:
/// the check prints where, and asks for most replies whole.
#[cfg(feature = "mtp")]
#[test]
#[ignore = "loads OmniCoder and its head and generates on the GPU; requires exclusive machine access"]
fn eight_requests_that_end_at_different_times_keep_their_replies() {
    let texts = [PYTHON, QUIJOTE_TEXT].map(|text| crate::text::encode(&tokenizer(), text).unwrap());
    let prompts: Vec<&[u32]> = (0..8)
        .map(|s| &texts[s % 2][s / 2 * 200..][..400])
        .collect();
    let max: Vec<usize> = (0..8).map(|s| 40 + 24 * s).collect();
    let file =
        fs::File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model =
        NativeModel::load_sequences(io::BufReader::new(file), len, 400 + 208 + 2 * MAX_WIDTH, 8)
            .unwrap();
    model.enable_speculation().unwrap();
    model.set_fp16_prefill(true).unwrap();
    let own: Vec<Vec<u32>> = (0..8)
        .map(|s| plain_alone(&mut model, s, prompts[s], max[s]))
        .collect();
    model.set_matrix_products(true).unwrap();
    let mut head = load_head(&model).expect("point LWIE_MTP_GGUF at the head");
    let run = generate_speculative(&mut model, &prompts, &max, u32::MAX, Some(&mut head)).unwrap();
    let mut whole = 0;
    for s in 0..8 {
        let got = &run.joint.sequences[s].output;
        let first = got.iter().zip(&own[s]).position(|(x, y)| x != y);
        println!("SEQ_STAGGERED sequence={s} tokens={} first_difference={first:?} rows={:?} head={:?} lookup={:?}",
            got.len(), run.rows[s], run.head[s], run.lookup[s]);
        assert_eq!(got.len(), max[s]);
        whole += usize::from(first.is_none());
    }
    println!(
        "SEQ_STAGGERED whole={whole} steps_by_live={:?}",
        run.joint.steps_by_live
    );
    assert!(
        run.joint.steps_by_live[8] > 0
            && run.joint.steps_by_live[1..8].iter().any(|&steps| steps > 0)
    );
    assert!(
        whole >= 6,
        "{whole} of 8 replies are those of the request alone"
    );
}

/// Two, four and eight requests of code and of prose with the head, by the most
/// columns of a joint pass: 8 is the exact products, 16 and 32 the matrix units.
/// Prints the rate, the shape of the work and how many replies are those of the request alone.
#[cfg(feature = "mtp")]
#[test]
#[ignore = "loads OmniCoder and its head and generates on the GPU; requires exclusive machine access"]
fn wide_passes_pay_for_two_and_four_requests_of_code_and_prose() {
    let tokens = 160;
    let texts = [PYTHON, QUIJOTE_TEXT].map(|text| crate::text::encode(&tokenizer(), text).unwrap());
    let file =
        fs::File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut model = NativeModel::load_sequences(
        io::BufReader::new(file),
        len,
        400 + tokens + 2 * MAX_WIDTH,
        8,
    )
    .unwrap();
    model.enable_speculation().unwrap();
    model.set_fp16_prefill(true).unwrap();
    let mut head = load_head(&model).expect("point LWIE_MTP_GGUF at the head");
    let mut widths = Vec::new();
    for (name, text) in ["code", "prose"].into_iter().zip(&texts) {
        let prompts: Vec<&[u32]> = (0..8).map(|s| &text[s * 200..][..400]).collect();
        let own: Vec<Vec<u32>> = (0..8)
            .map(|s| plain_alone(&mut model, s, prompts[s], tokens))
            .collect();
        for requests in [2, 4, 8] {
            let mut rates = [0.0; 3];
            for arm in [0, 1, 2, 2, 1, 0] {
                let columns = [8, 16, 32][arm];
                model.set_matrix_products(columns > 8).unwrap();
                model.set_joint_columns(columns);
                let run = generate_speculative(
                    &mut model,
                    &prompts[..requests],
                    &vec![tokens; requests],
                    u32::MAX,
                    Some(&mut head),
                )
                .unwrap();
                let whole = run
                    .joint
                    .sequences
                    .iter()
                    .zip(&own)
                    .filter(|(got, own)| got.output == **own)
                    .count();
                let rate = (requests * (tokens - 1)) as f64 / run.joint.joint.as_secs_f64();
                rates[arm] += rate / 2.0;
                widths.push((columns, whole, requests));
                println!("SEQ_WIDTH text={name} requests={requests} columns={columns} tokens_s={rate:.1} whole={whole} rows={:?} head={:?}",
                    run.rows, run.head);
            }
            println!("SEQ_WIDTH_MEAN text={name} requests={requests} tokens_s_8_16_32={rates:.1?}");
        }
    }
    let share = |least: usize| {
        let rounded = widths.iter().filter(|w| w.0 >= least);
        let (whole, all) = rounded.fold((0, 0), |(a, b), w| (a + w.1, b + w.2));
        whole as f64 / all as f64
    };
    println!("SEQ_WIDTH_WHOLE rounded={:.3}", share(16));
    assert!(
        widths.iter().filter(|w| w.0 == 8).all(|w| w.1 == w.2),
        "the exact products keep every reply"
    );
}

/// IDs of a prompt named in `LWIE_SEQ_PROMPTS`: `python` (the 3,000-ID
/// fixture), `quijote` (the first 3,000 IDs of the Don Quixote fixture), a
/// dump name in `LWIE_TEST_DUMPS`, or a path to an IDs file.
fn named_prompt(name: &str) -> Vec<u32> {
    match name {
        "python" => crate::text::encode(&tokenizer(), PYTHON).unwrap(),
        "quijote" => crate::text::encode(&tokenizer(), QUIJOTE_TEXT).unwrap()[..3000].to_vec(),
        _ if !name.contains('/') => int_array(
            &fs::read_to_string(
                std::path::Path::new(&env::var_os("LWIE_TEST_DUMPS").expect("dump directory"))
                    .join(format!("{name}.json")),
            )
            .unwrap(),
            "prompt_ids",
        ),
        _ => fs::read_to_string(name)
            .unwrap()
            .split(|c: char| !c.is_ascii_digit())
            .filter(|p| !p.is_empty())
            .map(|p| p.parse().unwrap())
            .collect(),
    }
}

/// Two prompts (`LWIE_SEQ_PROMPTS`, default `python,code-edit-store`), each
/// processed once (feeding the head when it is loaded); then from that exact
/// state, restored before every run:
/// - the time of passes with lanes of 1, 2 and 4 rows in each sequence, and
///   of one sequence's lane of 1, 2, 4 and 8 rows (1: a plain step);
/// - the chunked attention reader alone at each sequence's context, 1, 2, 4
///   and 8 rows, and its chunk kernel and merge apart (GPU time per layer);
/// - generation of `LWIE_SEQ_TOKENS` (512) tokens each: plain one after the
///   other (the reference IDs), plain in parallel, and per speculative mode
///   both in parallel and each alone, `LWIE_SEQ_ROUNDS` (1) rounds. Every
///   run must return the reference IDs.
#[test]
#[ignore = "loads OmniCoder and generates thousands of tokens; requires exclusive machine access"]
fn sequences_speculation_measure() {
    let tokens: usize = env::var("LWIE_SEQ_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(512);
    let rounds: usize = env::var("LWIE_SEQ_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let names = env::var("LWIE_SEQ_PROMPTS").unwrap_or("python,code-edit-store".into());
    let prompts: Vec<Vec<u32>> = names.split(',').map(named_prompt).collect();
    assert_eq!(prompts.len(), 2);
    let longest = prompts.iter().map(Vec::len).max().unwrap();
    let mut model = load(longest + tokens + 2 * MAX_WIDTH + 16);
    #[cfg(feature = "mtp")]
    let mut head = if modes().iter().any(|m| m == "mtp") {
        load_head(&model)
    } else {
        None
    };
    let mut firsts = [0; 2];
    for a in 0..2 {
        model.select(a).unwrap();
        model.reset().unwrap();
        let t = Instant::now();
        #[cfg(feature = "mtp")]
        {
            firsts[a] = match head.as_mut() {
                Some(h) => {
                    h.select(a).unwrap();
                    super::super::mtp::prefill_with_head(&mut model, h, &prompts[a]).unwrap()
                }
                None => model.greedy(&prompts[a]).unwrap(),
            };
        }
        #[cfg(not(feature = "mtp"))]
        {
            firsts[a] = model.greedy(&prompts[a]).unwrap();
        }
        println!(
            "SEQ_MEASURE prompt {a} ids={} first_token_ms={:.0}",
            prompts[a].len(),
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    let saved: Vec<Saved> = (0..2).map(|a| save(&mut model, a)).collect();
    #[cfg(feature = "mtp")]
    let pending: Vec<Vec<u8>> = match head.as_mut() {
        Some(h) => (0..2)
            .map(|a| {
                h.select(a).unwrap();
                h.pending_row().unwrap()
            })
            .collect(),
        None => Vec::new(),
    };
    let lens = [prompts[0].len(), prompts[1].len()];
    macro_rules! back {
        () => {{
            for a in 0..2 {
                restore(&mut model, a, &saved[a], lens[a]);
            }
            #[cfg(feature = "mtp")]
            if let Some(h) = head.as_mut() {
                for a in 0..2 {
                    h.select(a).unwrap();
                    h.set_pending_row(&pending[a]).unwrap();
                }
            }
        }};
    }

    // `LWIE_SEQ_QUICK`: generation only, against the plain parallel run.
    let quick = env::var_os("LWIE_SEQ_QUICK").is_some();
    // Pass times, wall clock, median of 7; a lone row is a plain step.
    let ids = |a: usize, rows: usize| -> Vec<u32> {
        std::iter::once(firsts[a])
            .chain((1..rows as u32).map(|i| 1000 + 7919 * i))
            .collect()
    };
    let time = |model: &mut NativeModel, shape: &[(usize, usize)]| -> f64 {
        let lane_ids: Vec<Vec<u32>> = shape.iter().map(|&(a, rows)| ids(a, rows)).collect();
        let lanes: Vec<(usize, &[u32])> = shape
            .iter()
            .zip(&lane_ids)
            .map(|(&(a, _), i)| (a, &i[..]))
            .collect();
        let mut v = Vec::new();
        for _ in 0..7 {
            let t = Instant::now();
            if lanes.len() == 1 && lanes[0].1.len() == 1 {
                model.select(lanes[0].0).unwrap();
                model.greedy(lanes[0].1).unwrap();
            } else {
                model.pass_lanes(&lanes, Pass::Archive).unwrap();
            }
            v.push(t.elapsed().as_secs_f64() * 1e3);
            for a in 0..2 {
                model.set_position_of(a, lens[a]);
            }
        }
        median(&v).0
    };
    back!();
    for a in (0..2).filter(|_| !quick) {
        let row: Vec<String> = [1, 2, 4, 8]
            .iter()
            .map(|&r| format!("{r}:{:.2}", time(&mut model, &[(a, r)])))
            .collect();
        println!(
            "SEQ_PASS_ONE sequence={a} context={} ms_by_rows={}",
            lens[a],
            row.join(",")
        );
    }
    for (r0, r1) in [(1, 1), (2, 2), (4, 4), (1, 4), (4, 1), (2, 1), (1, 2)]
        .into_iter()
        .filter(|_| !quick)
    {
        println!(
            "SEQ_PASS_TWO contexts={lens:?} rows=({r0},{r1}) ms={:.2}",
            time(&mut model, &[(0, r0), (1, r1)])
        );
    }

    // The chunked reader alone at each sequence's context, the same layer
    // eight times, GPU time per layer; its two kernels apart.
    #[cfg(feature = "attention-chunked")]
    for a in (0..2).filter(|_| !quick) {
        use crate::metal::{Encoder, Kernel};
        let start = lens[a] - 8;
        let work = model.bindings.workspace.attention_of(3, a).unwrap();
        let spec = &model.speculation.as_ref().unwrap().scratch;
        let (queries, outputs) = (spec.queries(), spec.outputs());
        for rows in [1, 2, 4, 8] {
            let end = (start + rows) as u32;
            let mut params = [0_u8; 8];
            params[..4].copy_from_slice(&((start + 1) as u32).to_le_bytes());
            params[4..].copy_from_slice(&(rows as u32).to_le_bytes());
            let mut parts = Vec::new();
            for part in 0..3 {
                let mut v = Vec::new();
                for _ in 0..5 {
                    let command = Pending::begin(&model.queue).unwrap();
                    {
                        let mut e = unsafe {
                            MetalEncoder::new(command.encoder.0, &model.pipelines, &model.handles)
                                .unwrap()
                        };
                        for _ in 0..8 {
                            match part {
                                0 => model
                                    .dispatch
                                    .attention()
                                    .encode_chunked_rows(
                                        &mut e, &work, queries, outputs, start, rows,
                                    )
                                    .unwrap(),
                                1 => {
                                    let kernel = if crate::attention_inputs::KV_FP16_ENABLED {
                                        Kernel::AttentionChunksF16
                                    } else {
                                        Kernel::AttentionChunks
                                    };
                                    e.dispatch(
                                        kernel,
                                        rows as u32
                                            * crate::attention_dispatch::attention_chunks(end)
                                            * 4,
                                        128,
                                        &[
                                            queries,
                                            work.key_cache,
                                            work.value_cache,
                                            outputs,
                                            work.partials,
                                        ],
                                        Some((5, &params)),
                                    )
                                    .unwrap();
                                    e.buffer_barrier().unwrap();
                                }
                                _ => {
                                    e.dispatch(
                                        Kernel::AttentionMerge,
                                        rows as u32 * 16,
                                        64,
                                        &[queries, work.partials, outputs],
                                        Some((3, &params)),
                                    )
                                    .unwrap();
                                    e.buffer_barrier().unwrap();
                                }
                            }
                        }
                    }
                    v.push(command.finish_timed().unwrap() * 1e6 / 8.0);
                }
                parts.push(median(&v).0);
            }
            let bytes = end as f64 * crate::attention_inputs::KV_SLOT_BYTES as f64 * 2.0;
            println!("SEQ_ATTENTION context={start} rows={rows} us_per_layer={:.1} chunks_us={:.1} merge_us={:.1} kv_read_gb_s={:.0}",
                parts[0], parts[1], parts[2], bytes / (parts[1] * 1e-6) / 1e9);
        }
    }

    // Generation from the restored state.
    let generated = (tokens - 1) as f64;
    let mut reference = Vec::new();
    let mut alone_plain = [0.0; 2];
    back!();
    for a in (0..2).filter(|_| !quick) {
        model.select(a).unwrap();
        let t = Instant::now();
        let mut out = vec![firsts[a]];
        while out.len() < tokens {
            let next = model.greedy(&[*out.last().unwrap()]).unwrap();
            out.push(next);
        }
        alone_plain[a] = t.elapsed().as_secs_f64();
        reference.push(out);
    }
    if !quick {
        println!(
            "SEQ_RUN plain_alone tps=[{:.2},{:.2}] one_after_the_other_tps={:.2}",
            generated / alone_plain[0],
            generated / alone_plain[1],
            2.0 * generated / (alone_plain[0] + alone_plain[1])
        );
    }
    let mut failures = Vec::new();
    let prompt_refs: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    for round in 0..rounds {
        back!();
        let t = Instant::now();
        let mut out = [vec![firsts[0]], vec![firsts[1]]];
        while out[0].len() < tokens {
            let next = model
                .step_sequences(&[(0, *out[0].last().unwrap()), (1, *out[1].last().unwrap())])
                .unwrap();
            out[0].push(next[0]);
            out[1].push(next[1]);
        }
        let seconds = t.elapsed().as_secs_f64();
        // Quick: the plain parallel run is the reference (it equals each alone, checked elsewhere).
        if reference.is_empty() {
            reference = out.to_vec();
        }
        if out[..] != reference[..] {
            failures.push(format!("round {round}: plain parallel IDs differ"));
        }
        println!(
            "SEQ_RUN round={round} plain_parallel aggregate_tps={:.2}",
            2.0 * generated / seconds
        );
        // Each mode; the head once per draft vocabulary of `LWIE_SEQ_VOCABS`.
        let mut runs: Vec<(String, Option<String>)> = Vec::new();
        for mode in modes() {
            if mode == "mtp" {
                match env::var("LWIE_SEQ_VOCABS") {
                    Ok(list) => {
                        runs.extend(list.split(',').map(|v| (mode.clone(), Some(v.to_string()))))
                    }
                    Err(_) => runs.push((mode, None)),
                }
            } else {
                runs.push((mode, None));
            }
        }
        for (mode, vocab) in runs {
            #[cfg(feature = "mtp")]
            if let (Some(v), Some(h)) = (vocab.as_ref(), head.as_mut()) {
                use super::super::mtp::Part;
                h.set_variants(&[v.parse().unwrap()]).unwrap();
                // Time of one drafted token's parts, each sequence from its restored state.
                for a in 0..2 {
                    back!();
                    model.select(a).unwrap();
                    let h = head.as_mut().unwrap();
                    h.select(a).unwrap();
                    let t = Instant::now();
                    h.start_vocab(&mut model, &prompts[a]).unwrap();
                    h.observe_vocab(&mut model, &[firsts[a]]).unwrap();
                    let build_ms = t.elapsed().as_secs_f64() * 1e3;
                    let mut part = |p: Part| {
                        let v: Vec<f64> = (0..5).map(|_| h.time(&mut model, p).unwrap()).collect();
                        median(&v).0
                    };
                    let (vocab_ms, layer_ms, chain) = (
                        part(Part::Vocab { variant: 0 }),
                        part(Part::Layer),
                        part(Part::Chain { variant: 0, k: 4 }),
                    );
                    println!("SEQ_DRAFT vocab={v} sequence={a} context={} subset={:?} build_ms={build_ms:.1} vocab_ms={vocab_ms:.3} \
                        layer_ms={layer_ms:.3} chain4_ms_per_token={:.3}", lens[a], head.as_ref().unwrap().vocab_state(), chain / 4.0);
                }
            }
            let mode = match &vocab {
                Some(v) => format!("{mode}[{v}]"),
                None => mode,
            };
            back!();
            let now = (Duration::ZERO, Instant::now());
            #[cfg(feature = "mtp")]
            let h = if mode.starts_with("mtp") {
                head.as_mut()
            } else {
                None
            };
            #[cfg(not(feature = "mtp"))]
            let h = None;
            let run = speculate_from(
                &mut model,
                &prompt_refs,
                &firsts,
                &[now, now],
                &[tokens, tokens],
                u32::MAX,
                h,
            )
            .unwrap();
            for a in 0..2 {
                if run.joint.sequences[a].output != reference[a] {
                    failures.push(format!("round {round} {mode} joint: sequence {a} differs"));
                }
            }
            println!("SEQ_RUN round={round} {mode}_parallel aggregate_tps={:.2} per_sequence_tps=[{:.2},{:.2}] lookup={:?} head={:?} \
                rows={:?} drafted={:?} vocab={:?} vocab_build_ms={:.1}", 2.0 * generated / run.joint.joint.as_secs_f64(),
                generated / run.joint.sequences[0].joint.as_secs_f64(), generated / run.joint.sequences[1].joint.as_secs_f64(),
                run.lookup, run.head, run.rows, run.drafted, run.vocab, run.vocab_build.as_secs_f64() * 1e3);
            if quick {
                continue;
            }
            // Each alone, through the one-sequence loop.
            let mut seconds = [0.0; 2];
            for a in 0..2 {
                back!();
                model.select(a).unwrap();
                let t = Instant::now();
                let got = if mode == "lookup" {
                    use crate::propose::{Proposer, SuffixConfig, SuffixLookup};
                    let mut p = SuffixLookup::new(SuffixConfig::default());
                    p.reserve(model.capacity());
                    p.observe(&prompts[a]);
                    p.observe(&[firsts[a]]);
                    crate::speculate::generate(&mut model, &mut p, firsts[a], tokens, u32::MAX)
                        .unwrap()
                        .0
                } else {
                    #[cfg(feature = "mtp")]
                    {
                        let h = head.as_mut().unwrap();
                        h.select(a).unwrap();
                        super::super::mtp::generate_mtp(
                            &mut model,
                            h,
                            &prompts[a],
                            firsts[a],
                            tokens,
                            u32::MAX,
                            super::super::mtp::CatchUp::from_env().unwrap(),
                        )
                        .unwrap()
                        .0
                    }
                    #[cfg(not(feature = "mtp"))]
                    unreachable!()
                };
                seconds[a] = t.elapsed().as_secs_f64();
                if got != reference[a] {
                    failures.push(format!("round {round} {mode} alone: sequence {a} differs"));
                }
            }
            println!("SEQ_RUN round={round} {mode}_alone tps=[{:.2},{:.2}] one_after_the_other_tps={:.2}",
                generated / seconds[0], generated / seconds[1], 2.0 * generated / (seconds[0] + seconds[1]));
        }
    }
    println!("SEQ_MEASURE failures={}", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Only proposals that will reach the verifier need to be drafted. Exercise
/// a short shared pass, both orders of early completion and a stop inside
/// the generated suffix. Exact output must be independent of speculation.
#[cfg(all(feature = "mtp", feature = "prefill-fp16"))]
#[test]
#[ignore = "loads OmniCoder and its prediction head, requires exclusive GPU access"]
fn speculative_head_only_drafts_the_prefix_carried_by_each_lane() {
    let bpe = tokenizer();
    let code = crate::text::encode(&bpe, PYTHON).unwrap();
    let prose = crate::text::encode(&bpe, QUIJOTE_TEXT).unwrap();
    let prompts = [&code[..321], &prose[..477]];
    let mut model = load(501);
    let mut head = load_head(&model).expect("set LWIE_MTP_GGUF to the Q8_0 head");
    let plain = generate(&mut model, &prompts, &[32, 24], u32::MAX).unwrap();
    let stop = plain.sequences[0].output[8];
    let mut carried = 0;
    for (limits, eos) in [
        ([32, 24], u32::MAX),
        ([1, 13], u32::MAX),
        ([19, 1], u32::MAX),
        ([32, 24], stop),
        ([1, 1], u32::MAX),
    ] {
        let run =
            generate_speculative(&mut model, &prompts, &limits, eos, Some(&mut head)).unwrap();
        for s in 0..2 {
            let ids = &plain.sequences[s].output[..limits[s]];
            let n = ids
                .iter()
                .position(|&id| crate::qwen35::ends_generation(id, eos))
                .map_or(ids.len(), |i| i + 1);
            assert_eq!(
                run.joint.sequences[s].output,
                &ids[..n],
                "lane {s}, limits {limits:?}"
            );
            assert_eq!(
                run.drafted[s], run.head[s].1,
                "unoffered drafts in lane {s}, limits {limits:?}"
            );
            carried += run.head[s].1;
        }
    }
    assert!(carried > 0);
    let lookup = generate_speculative(&mut model, &prompts, &[15, 11], u32::MAX, None).unwrap();
    assert_eq!(lookup.drafted, [0, 0]);
    for (s, n) in [15, 11].into_iter().enumerate() {
        assert_eq!(
            lookup.joint.sequences[s].output,
            &plain.sequences[s].output[..n]
        );
    }
}

/// Two lanes that draft the same tokens, after other requests' trim dropped
/// the rows of all of them: each lane repeats its own drafts, whichever lane
/// holds a row first, and with either scoring of the pair.
#[cfg(all(feature = "mtp", feature = "kv-fp16"))]
#[test]
#[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
fn drafts_of_two_lanes_without_rows_are_repeated_in_both() {
    let prompt = &check_prompts()[0];
    for prepare in [false, true] {
        let mut model = load(prompt.len() + 64);
        let mut head = Head::load(
            &model,
            env::var_os("LWIE_MTP_GGUF").expect("point at the prediction head"),
        )
        .unwrap();
        head.set_variants(&[crate::mtp::DraftVocab::Context(16_384)])
            .unwrap();
        for s in 0..2 {
            model.select(s).unwrap();
            model.reset().unwrap();
        }
        if prepare {
            assert!(head.prepare_vocab_scoring(&mut model));
        }
        let anchor = [0, 1].map(|s| {
            model.select(s).unwrap();
            head.select(s).unwrap();
            super::super::mtp::prefill_with_head(&mut model, &mut head, prompt).unwrap()
        });
        assert_eq!(anchor[0], anchor[1]);
        for depths in [[4, 4], [2, 4], [4, 3]] {
            for s in 0..2 {
                head_vocab(&mut model, &mut head, s, prompt, None, true).unwrap();
            }
            let tails = [0, 1].map(|lane| HeadTail {
                lane,
                start: prompt.len(),
                column: 0,
                kept: &[],
                anchor: anchor[lane],
                depth: depths[lane],
                reuse_anchor: false,
            });
            let mut run = |model: &mut NativeModel| {
                let before = head.clock.repeats;
                let drafts = head_tails(model, &mut head, &tails, &mut [None; MAX_WIDTH]).unwrap();
                (drafts, head.clock.repeats - before)
            };
            let (listed, none) = run(&mut model);
            assert_eq!(none, 0, "every listed token has its row");
            let ids: Vec<u32> = listed
                .iter()
                .flat_map(|(_, ids)| ids.iter().copied())
                .collect();
            model.bindings.embedding.forget(&ids);
            let (repeated, repeats) = run(&mut model);
            println!(
                "SEQ_REPEATS prepared={prepare} depths={depths:?} repeats={repeats} drafts={ids:?}"
            );
            assert_eq!(repeated, listed);
            assert!(repeats >= 2, "both lanes repeat");
        }
    }
}
