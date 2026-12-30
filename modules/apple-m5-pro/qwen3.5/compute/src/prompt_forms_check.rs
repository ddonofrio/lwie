//! Device checks of the prompt forms (`crate::prompt_forms`): the bits that each
//! one leaves, and its time beside the usual pass in one process.
use super::{prompt_space_check::{live, load}, *};
use crate::{attention_dispatch::MatrixReader, prompt_forms::PromptForms};
use std::{env, time::Instant};

/// The forms that keep every bit, alone and together.
const EXACT: [&str; 7] = ["tail_kernels", "last_pass", "device_queries", "recurrent_inputs", "staged_inputs",
    "tail_kernels,staged_inputs,added_residuals",
    "tail_kernels,last_pass,device_queries,recurrent_inputs,staged_inputs,added_residuals"];

fn choose(model: &mut NativeModel, names: &str) { model.set_prompt_forms(names.parse::<PromptForms>().unwrap()); }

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
    use std::hash::{DefaultHasher, Hash, Hasher};
    let (mut model, ids) = load(131_072);
    let mut failures = Vec::new();
    for (n, sampled) in [(51_201, false), (51_210, true), (100_000, false), (110_600, false)] {
        let ids: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        let params = crate::sample::Params::recommended(7);
        // Digests, because two states of this length take several GB.
        let mut digest = |names: &str| {
            model.set_sampling(sampled.then_some(params)).unwrap();
            let (state, reply) = answer(&mut model, &ids, names);
            let state = state.iter().map(|bytes| { let mut h = DefaultHasher::new(); bytes.hash(&mut h); h.finish() }).collect::<Vec<_>>();
            (state, reply)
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
    let all = "tail_kernels,device_queries,recurrent_inputs,staged_inputs,added_residuals,padded_tail";
    let blocks = "tail_kernels,device_queries,staged_inputs,added_residuals,recurrent_blocks,padded_tail";
    let arms = text("LWIE_FORMS_ARMS", &format!("none;{};{all};{blocks};none", EXACT.join(";")));
    let arms: Vec<&str> = arms.split(';').collect();
    let visits: usize = text("LWIE_FORMS_VISITS", "6").parse().unwrap();
    let (mut model, ids) = load(131_072);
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
                println!("PROMPT_FORMS_VISIT n={n} visit={visit} forms={} ms={ms:.2} first={first}", arms[arm]);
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
