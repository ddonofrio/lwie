//! Device checks of the prompt forms (`crate::prompt_forms`): the bits that each
//! one leaves, and its time beside the usual pass in one process.
use super::{prompt_space_check::{live, load}, *};
use crate::{attention_dispatch::MatrixReader, prompt_forms::PromptForms};
use std::{env, time::Instant};

/// The forms that keep every bit, alone and together.
const EXACT: [&str; 8] = ["tail_kernels", "last_pass", "device_queries", "recurrent_inputs", "staged_inputs",
    "tail_kernels,staged_inputs,added_residuals",
    "tail_kernels,last_pass,device_queries,recurrent_inputs,staged_inputs,added_residuals",
    "tail_kernels,last_pass,device_queries,narrow_queries,recurrent_inputs,staged_inputs,added_residuals"];

/// Take the forms `names`, `all` for the served ones. After an `@` come the MiB that the
/// work space of a long prompt may take outside the caches, and after an `x` the blocks
/// that share an expansion: `all@1000x4`. Both go back to the choice of the engine.
fn choose(model: &mut NativeModel, names: &str) {
    let (names, spill) = names.split_once('@').map_or((names, None), |(names, spill)| (names, Some(spill)));
    let (mib, blocks) = spill.map_or((None, None), |spill| match spill.split_once('x') {
        Some((mib, blocks)) => (Some(mib), Some(blocks)),
        None => (Some(spill), None),
    });
    match mib { Some(mib) => env::set_var("LWIE_PROMPT_SPILL", mib), None => env::remove_var("LWIE_PROMPT_SPILL") }
    if spill.is_some() || env::var_os("LWIE_FORMS_BLOCKS").is_none() {
        model.set_shared_prompt_blocks(blocks.map_or(0, |n| n.parse().unwrap())).unwrap();
    }
    model.set_prompt_forms(if names == "all" { PromptForms::SERVED } else { names.parse().unwrap() });
}

/// The state, caches and scores after `ids`, and the first 16 tokens.
fn answer(model: &mut NativeModel, ids: &[u32], names: &str) -> (Vec<Vec<u8>>, Vec<u32>) {
    choose(model, names);
    model.reset().unwrap();
    let mut reply = vec![model.greedy(ids).unwrap()];
    let state = live(model, ids.len());
    while reply.len() < 16 { reply.push(model.greedy(&reply[reply.len() - 1..]).unwrap()); }
    (state, reply)
}

fn differing(a: &[Vec<u8>], b: &[Vec<u8>]) -> Vec<usize> {
    a.iter().zip(b).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect()
}

/// A digest of each range, because two states of a long prompt take several GB.
fn digests(state: &[Vec<u8>]) -> Vec<u64> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    state.iter().map(|bytes| { let mut hasher = DefaultHasher::new(); bytes.hash(&mut hasher); hasher.finish() }).collect()
}

/// Remainders of 0, 1, 15, 16 and 31 after the tiles, tails with an even and an
/// odd number of tiles, and the readers of a session without and with a head.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn exact_prompt_forms_leave_the_same_bits() {
    let (mut model, ids) = load(65_536);
    let mut failures = Vec::new();
    for reader in [MatrixReader::auto(), MatrixReader::drafted()] {
        model.set_matrix_reader(reader).unwrap();
        for n in [300, 1_100, 2_049, 2_500, 4_161, 6_176, 9_985, 9_986, 10_000, 10_001, 10_016] {
            let usual = answer(&mut model, &ids[..n], "none");
            for names in EXACT {
                let form = answer(&mut model, &ids[..n], names);
                let differ = differing(&usual.0, &form.0);
                println!("PROMPT_FORM {reader:?} n={n} forms={names} differ={differ:?} reply_equal={}", usual.1 == form.1);
                if !differ.is_empty() || usual.1 != form.1 { failures.push(format!("{reader:?} {n} {names}")); }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same past the 49,152 positions where two sequences stop packing their
/// queries, past the 98,304 where the register reader ends, and with sampling.
#[test]
#[cfg(feature = "sampling")]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn exact_prompt_forms_leave_the_same_bits_in_long_prompts() {
    let (mut model, ids) = load(131_072);
    let mut failures = Vec::new();
    for (n, sampled) in [(51_201, false), (51_210, true), (100_000, false), (110_600, false)] {
        let ids: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        let params = crate::sample::Params::recommended(7);
        let mut digest = |names: &str| {
            model.set_sampling(sampled.then_some(params)).unwrap();
            let (state, reply) = answer(&mut model, &ids, names);
            (digests(&state), reply)
        };
        let usual = digest("none");
        for names in ["device_queries", EXACT[EXACT.len() - 1]] {
            let form = digest(names);
            let differ: Vec<_> = usual.0.iter().zip(&form.0).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
            println!("PROMPT_FORM_LONG n={n} sampled={sampled} forms={names} differ={differ:?} reply_equal={}", usual.1 == form.1);
            if usual != form { failures.push(format!("{n} {names}")); }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same where more of the work space of a long prompt may leave the caches.
#[test]
#[ignore = "loads OmniCoder twice; requires exclusive machine access"]
fn a_long_prompt_leaves_the_same_bits_with_more_work_space() {
    let mut failures = Vec::new();
    for (capacity, n) in [(102_400, 100_000), (131_072, 130_000)] {
        let (mut model, ids) = load(capacity);
        let ids: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        let mut usual = None;
        for names in ["none", "all", "all@640", "all@900", "all@1000x4", "all@1300"] {
            choose(&mut model, names);
            model.reset().unwrap();
            let first = model.greedy(&ids).unwrap();
            let form = (digests(&live(&mut model, n)), first);
            let usual = usual.get_or_insert(form.clone());
            let equal = *usual == form;
            println!("PROMPT_SPILL capacity={capacity} n={n} forms={names} equal={equal}");
            if !equal { failures.push(format!("{capacity} {names}")); }
        }
    }
    env::remove_var("LWIE_PROMPT_SPILL");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same before a draw and under a rule, which take other routes to the first
/// token, after a last pass of 2 rows and of 16.
#[test]
#[cfg(feature = "sampling")]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn exact_prompt_forms_leave_the_same_bits_before_a_draw_and_under_a_rule() {
    use crate::sample::{Params, Rule};
    /// Every other token can come.
    struct Even;
    impl Rule for Even {
        fn admitted(&mut self, _reply: &[u32]) -> io::Result<Option<Vec<u32>>> {
            Ok(Some(vec![0x5555_5555; (VOCABULARY as usize).div_ceil(32)]))
        }
    }
    let (mut model, ids) = load(65_536);
    let mut failures = Vec::new();
    for ruled in [false, true] {
        let drawn = Params::recommended(7);
        let params = if ruled { Params { temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, ..drawn } } else { drawn };
        for (n, rows) in [(4_162, 2), (4_176, 16)] {
            let mut run = |names: &str| {
                model.set_sampling(Some(params)).unwrap();
                if ruled { model.set_rule(Box::new(Even), n).unwrap(); }
                answer(&mut model, &ids[..n], names)
            };
            let usual = run("none");
            assert!(!ruled || usual.1.iter().all(|id| id % 2 == 0), "the rule did not hold");
            for names in ["last_pass", EXACT[EXACT.len() - 1]] {
                let form = run(names);
                let differ = differing(&usual.0, &form.0);
                println!("PROMPT_FORM_DRAWN ruled={ruled} n={n} rows={rows} forms={names} differ={differ:?} reply_equal={}", usual.1 == form.1);
                if !differ.is_empty() || usual.1 != form.1 { failures.push(format!("{ruled} {n} {names}")); }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The same where the prompt and its reply fill the context, so that the ends of the
/// caches have no room: a small context, and the longest one.
#[test]
#[ignore = "loads OmniCoder twice; requires exclusive machine access"]
fn exact_prompt_forms_leave_the_same_bits_in_a_full_context() {
    let mut failures = Vec::new();
    for capacity in [10_240, 131_072] {
        let (mut model, ids) = load(capacity);
        let ids: Vec<u32> = ids.iter().copied().cycle().take(capacity - 16).collect();
        let mut run = |names: &str| {
            let (state, reply) = answer(&mut model, &ids, names);
            (digests(&state), reply, model.metal_allocated_bytes())
        };
        let usual = run("none");
        let form = run(EXACT[EXACT.len() - 1]);
        let differ: Vec<_> = (0..usual.0.len()).filter(|&i| usual.0[i] != form.0[i]).collect();
        println!("PROMPT_FORM_FULL n={} differ={differ:?} reply_equal={} bytes={} usual_bytes={}",
            ids.len(), usual.1 == form.1, form.2, usual.2);
        if !differ.is_empty() || usual.1 != form.1 { failures.push(capacity.to_string()); }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// One padded block in place of the tiles and a padded rest of 16 to 31
/// positions leaves the same bits. Shorter rests change arithmetic, so the
/// check only prints what they change.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn a_padded_tail_keeps_the_bits_of_a_padded_rest() {
    let (mut model, ids) = load(65_536);
    let mut failures = Vec::new();
    for rest in [0, 1, 4, 8, 15, 16, 17, 24, 31] {
        for tiles in [2, 9, 56, 63] {
            let n = 2 * 2_048 + tiles * 32 + rest + 1;
            let usual = answer(&mut model, &ids[..n], "none");
            for names in ["end_pass", "padded_tail", "padded_tail,tail_kernels"] {
                let form = answer(&mut model, &ids[..n], names);
                let differ = differing(&usual.0, &form.0);
                println!("PADDED_TAIL n={n} rest={rest} tiles={tiles} forms={names} differ={} reply_equal={}",
                    differ.len(), usual.1 == form.1);
                if (rest == 0 || rest >= 16) && (!differ.is_empty() || usual.1 != form.1) { failures.push(format!("{n} {names}")); }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// How far the recurrent state after a prompt is from that of plain steps, with the
/// recurrence in blocks of positions and without, as a share of its root mean square.
/// The distance is mostly that of the FP16 operands, and one length moves it either way,
/// so the lengths decide together.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn the_recurrence_in_blocks_is_as_near_to_plain_steps() {
    const LENGTHS: [usize; 12] = [2_500, 3_000, 4_161, 5_000, 6_176, 8_000, 10_000, 12_000, 16_000, 20_000, 30_000, 50_000];
    const USUAL: &str = "tail_kernels,staged_inputs";
    const BLOCKS: &str = "tail_kernels,staged_inputs,recurrent_blocks";
    let (mut model, ids) = load(65_536);
    let ids: Vec<u32> = ids.iter().copied().cycle().take(LENGTHS[LENGTHS.len() - 1]).collect();
    let ranges: Vec<_> = model.bindings.workspace.persistent().iter().filter_map(|p| match *p {
        crate::decode_workspace::Persistent::Recurrent { state, .. } => Some(state),
        _ => None,
    }).collect();
    let states = |model: &mut NativeModel| -> Vec<Vec<u8>> {
        ranges.iter().map(|r| buffer_bytes(&mut model.buffers, r.start, r.byte_len).unwrap().to_vec()).collect()
    };
    // Every prompt starts as the longest one does, so its plain steps pass each length.
    model.set_blocked_prefill(false).unwrap();
    model.reset().unwrap();
    let mut from = 0;
    let steps = LENGTHS.map(|n| {
        model.greedy(&ids[from..n]).unwrap();
        from = n;
        states(&mut model)
    });
    model.set_blocked_prefill(true).unwrap();
    model.set_fp16_prefill(true).unwrap();
    let mut run = |n: usize, names: &str| {
        choose(&mut model, names);
        model.reset().unwrap();
        model.greedy(&ids[..n]).unwrap();
        states(&mut model)
    };
    let error = |exact: &[u8], state: &[u8]| {
        let values = |bytes: &[u8]| bytes.chunks_exact(4).map(|v| f64::from(f32::from_le_bytes(v.try_into().unwrap()))).collect::<Vec<_>>();
        let (exact, state) = (values(exact), values(state));
        let apart: f64 = exact.iter().zip(&state).map(|(a, b)| (a - b) * (a - b)).sum();
        let error = (apart / exact.iter().map(|v| v * v).sum::<f64>()).sqrt();
        assert!(error.is_finite() && error > 0.0);
        error
    };
    let (mut worst, mut pairs) = (Vec::new(), Vec::new());
    for (n, steps) in LENGTHS.into_iter().zip(&steps) {
        let (usual, blocks) = (run(n, USUAL), run(n, BLOCKS));
        // Where the residuals are added does not change a bit.
        if n <= 10_000 { assert!(blocks == run(n, "tail_kernels,staged_inputs,added_residuals,recurrent_blocks"), "{n}"); }
        let mut largest = [0.0_f64; 2];
        for (layer, exact) in steps.iter().enumerate() {
            let errors = [error(exact, &usual[layer]), error(exact, &blocks[layer])];
            let ratio = errors[1] / errors[0];
            println!("RECURRENT_BLOCKS_LAYER n={n} recurrent_layer={layer} usual={:.3e} blocks={:.3e} ratio={ratio:.3}", errors[0], errors[1]);
            pairs.push(ratio);
            for (largest, error) in largest.iter_mut().zip(errors) { *largest = largest.max(error); }
        }
        let ratio = largest[1] / largest[0];
        println!("RECURRENT_BLOCKS n={n} worst_usual={:.3e} worst_blocks={:.3e} ratio={ratio:.3}", largest[0], largest[1]);
        worst.push(ratio);
    }
    let mean = (worst.iter().map(|r| r.ln()).sum::<f64>() / worst.len() as f64).exp();
    pairs.sort_by(f64::total_cmp);
    let median = (pairs[pairs.len() / 2 - 1] + pairs[pairs.len() / 2]) / 2.0;
    let largest = worst.iter().copied().fold(0.0, f64::max);
    println!("RECURRENT_BLOCKS_TOTAL mean_of_worst={mean:.3} median_of_pairs={median:.3} largest_of_worst={largest:.3}");
    assert!(mean <= 1.10 && median <= 1.05 && largest <= 1.5);
}

/// Milliseconds to the first token with each form, in alternating order.
/// `LWIE_FORMS_TOKENS`, `LWIE_FORMS_ARMS` (with `;` between arms) and
/// `LWIE_FORMS_VISITS` replace the defaults. `LWIE_FORMS_BLOCKS` sets the blocks
/// that share an expansion, for every arm. The first visit warms up.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn prompt_forms_measure() {
    let text = |name, or: &str| env::var(name).unwrap_or_else(|_| or.into());
    let lengths: Vec<usize> = text("LWIE_FORMS_TOKENS", "10000,20000,50000").split(',').map(|n| n.parse().unwrap()).collect();
    let all = "tail_kernels,device_queries,narrow_queries,recurrent_inputs,staged_inputs,added_residuals,padded_tail";
    let blocks = "tail_kernels,device_queries,narrow_queries,staged_inputs,added_residuals,recurrent_blocks,padded_tail";
    let arms = text("LWIE_FORMS_ARMS", &format!("none;{};{all};{blocks};none", EXACT.join(";")));
    let arms: Vec<&str> = arms.split(';').collect();
    let visits: usize = text("LWIE_FORMS_VISITS", "6").parse().unwrap();
    let (mut model, ids) = load(text("LWIE_FORMS_CONTEXT", "131072").parse().unwrap());
    model.set_shared_prompt_blocks(text("LWIE_FORMS_BLOCKS", "0").parse().unwrap()).unwrap();
    for n in lengths {
        let ids: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        let mut times = vec![Vec::new(); arms.len()];
        for visit in 0..=visits {
            let mut order: Vec<usize> = (0..arms.len()).collect();
            if visit % 2 == 1 { order.reverse(); }
            for arm in order {
                choose(&mut model, arms[arm]);
                model.reset().unwrap();
                let begin = Instant::now();
                let first = model.greedy(&ids).unwrap();
                let ms = begin.elapsed().as_secs_f64() * 1e3;
                println!("PROMPT_FORMS_VISIT n={n} visit={visit} forms={} ms={ms:.2} first={first} bytes={}", arms[arm],
                    model.metal_allocated_bytes());
                if visit > 0 { times[arm].push(ms); }
            }
        }
        for (names, mut times) in arms.iter().zip(times) {
            times.sort_by(f64::total_cmp);
            println!("PROMPT_FORMS n={n} forms={names} median_ms={:.2} min_ms={:.2} max_ms={:.2}",
                times[times.len() / 2], times[0], times[times.len() - 1]);
        }
    }
}

/// Milliseconds of the first request of a loaded model, of the next one, of one after a
/// pause and of one plain step after each, in a new load for every visit: as loaded, with
/// the work space backed at load, and with it kept resident. `LWIE_FIRST_TOKENS`,
/// `LWIE_FIRST_ARMS`, `LWIE_FIRST_VISITS`, `LWIE_FIRST_CONTEXT` and `LWIE_FIRST_PAUSE`
/// (seconds) replace the defaults. The first visit warms the file cache.
#[test]
#[ignore = "loads OmniCoder many times; requires exclusive machine access"]
fn first_request_measure() {
    let text = |name, or: &str| env::var(name).unwrap_or_else(|_| or.into());
    let lengths: Vec<usize> = text("LWIE_FIRST_TOKENS", "300,2000,10000").split(',').map(|n| n.parse().unwrap()).collect();
    let arms = text("LWIE_FIRST_ARMS", "loaded,backed,kept");
    let arms: Vec<&str> = arms.split(',').collect();
    let visits: usize = text("LWIE_FIRST_VISITS", "4").parse().unwrap();
    let context = text("LWIE_FIRST_CONTEXT", "131072").parse().unwrap();
    let pause = std::time::Duration::from_secs_f64(text("LWIE_FIRST_PAUSE", "10").parse().unwrap());
    let elapsed = |begin: Instant| begin.elapsed().as_secs_f64() * 1e3;
    for n in lengths {
        let mut times = vec![[const { Vec::new() }; 7]; arms.len()];
        let mut expected = None;
        for visit in 0..=visits {
            let mut order: Vec<usize> = (0..arms.len()).collect();
            if visit % 2 == 1 { order.reverse(); }
            for arm in order {
                let begin = Instant::now();
                let (mut model, ids) = load(context);
                let load_ms = elapsed(begin);
                let ids: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
                let begin = Instant::now();
                match arms[arm] {
                    "loaded" => {}
                    "backed" => assert!(model.ready_workspace(false)),
                    "kept" => assert!(model.ready_workspace(true)),
                    name => panic!("no arm {name}"),
                }
                let ready_ms = elapsed(begin);
                let mut row = vec![load_ms + ready_ms];
                for (request, idle) in [("first", false), ("second", false), ("idle", true)] {
                    if idle { std::thread::sleep(pause); }
                    model.reset().unwrap();
                    let begin = Instant::now();
                    let token = model.greedy(&ids).unwrap();
                    let prompt_ms = elapsed(begin);
                    let begin = Instant::now();
                    let next = model.greedy(&[token]).unwrap();
                    let step_ms = elapsed(begin);
                    println!("FIRST_VISIT n={n} visit={visit} arm={} request={request} load_ms={load_ms:.1} ready_ms={ready_ms:.1} \
                        prompt_ms={prompt_ms:.2} step_ms={step_ms:.2} bytes={}", arms[arm], model.metal_allocated_bytes());
                    assert_eq!(*expected.get_or_insert((token, next)), (token, next));
                    row.extend([prompt_ms, step_ms]);
                }
                if visit > 0 { for (all, ms) in times[arm].iter_mut().zip(row) { all.push(ms); } }
            }
        }
        for (arm, times) in arms.iter().zip(times) {
            let medians = times.map(|mut t| { t.sort_by(f64::total_cmp); t[t.len() / 2] });
            println!("FIRST n={n} arm={arm} load={:.1} first={:.2} step={:.2} second={:.2} step={:.2} idle={:.2} step={:.2}",
                medians[0], medians[1], medians[2], medians[3], medians[4], medians[5], medians[6]);
        }
    }
}

/// Milliseconds of the last 16 positions of a prompt by the passes that they run in, each
/// from a session that holds the positions before them, and of one plain step. A pass that
/// the reader does not admit falls back to plain steps, so the reader is off.
/// `LWIE_END_TOKENS` and `LWIE_END_VISITS` replace the defaults.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn prompt_end_measure() {
    let text = |name, or: &str| env::var(name).unwrap_or_else(|_| or.into());
    let lengths: Vec<usize> = text("LWIE_END_TOKENS", "0,1984,9984,49984").split(',').map(|n| n.parse().unwrap()).collect();
    let visits: usize = text("LWIE_END_VISITS", "9").parse().unwrap();
    let (mut model, ids) = load(65_536);
    model.set_matrix_reader(MatrixReader::Off).unwrap();
    let cuts: [&[usize]; 8] = [&[16], &[15, 1], &[8, 8], &[12, 4], &[4; 4], &[2; 8], &[8], &[1]];
    for n in lengths {
        let ids: Vec<u32> = ids.iter().copied().cycle().take(n + 16 * cuts.len() * (visits + 1)).collect();
        model.reset().unwrap();
        if n > 0 { model.greedy(&ids[..n]).unwrap(); }
        let mut times = [const { Vec::new() }; 8];
        for visit in 0..=visits {
            for (cut, times) in cuts.iter().zip(&mut times) {
                let begin = Instant::now();
                for &rows in *cut {
                    let at = model.position();
                    model.greedy(&ids[at..at + rows]).unwrap();
                }
                if visit > 0 { times.push(begin.elapsed().as_secs_f64() * 1e3); }
            }
        }
        for (cut, mut times) in cuts.iter().zip(times) {
            times.sort_by(f64::total_cmp);
            println!("PROMPT_END n={n} passes={cut:?} median_ms={:.2} min_ms={:.2} max_ms={:.2}",
                times[times.len() / 2], times[0], times[times.len() - 1]);
        }
    }
}
