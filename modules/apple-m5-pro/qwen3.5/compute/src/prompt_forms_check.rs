//! Device checks of the prompt forms (`crate::prompt_forms`): the bits that each
//! one leaves, and its time beside the usual pass in one process.
use super::{prompt_space_check::{live, load}, *};
use crate::{attention_dispatch::MatrixReader, prompt_forms::PromptForms};
use std::{env, time::Instant};

/// The forms that keep every bit, alone and together.
const EXACT: [&str; 15] = ["tail_kernels", "last_pass", "device_queries", "recurrent_inputs", "staged_inputs",
    "tail_kernels,staged_inputs,added_residuals",
    "tail_kernels,last_pass,device_queries,recurrent_inputs,staged_inputs,added_residuals",
    "recurrent_inputs,packed_recurrence",
    "tail_kernels,last_pass,device_queries,narrow_queries,recurrent_inputs,staged_inputs,added_residuals",
    "tail_kernels,recurrent_inputs,narrow_inputs",
    "tail_kernels,padded_tiles",
    "tail_kernels,last_pass,device_queries,narrow_queries,recurrent_inputs,packed_recurrence,narrow_inputs,staged_inputs,added_residuals",
    "tail_kernels,padded_tiles,last_pass,device_queries,narrow_queries,recurrent_inputs,packed_recurrence,narrow_inputs,staged_inputs,added_residuals",
    "panel_inputs",
    "tail_kernels,padded_tiles,last_pass,device_queries,narrow_queries,recurrent_inputs,packed_recurrence,narrow_inputs,staged_inputs,added_residuals,panel_inputs"];

/// Take the forms `names`, `all` for the served ones and `exact` for those that keep the bits.
fn choose(model: &mut NativeModel, names: &str) {
    model.set_prompt_forms(match names {
        "all" => PromptForms::SERVED,
        "exact" => PromptForms::EXACT,
        names => names.parse().unwrap(),
    });
    if model.prompt_forms.recurrent_blocks && !model.prompt_forms().recurrent_blocks {
        // SAFETY: the model holds its device.
        panic!("`recurrent_blocks` is not in force: {:?}", unsafe { model.pipelines.try_enable_recurrent_blocks(model.device.0) });
    }
    if model.prompt_forms.panel_inputs && !model.prompt_forms().panel_inputs {
        for name in ["lwie_prefill_panel_up", "lwie_prefill_panel_down", "lwie_prefill_panel_down_added"] {
            // SAFETY: the model holds its device.
            let built = unsafe { crate::native_encoder::trial_pipeline(model.device.0, include_str!("prefill_panel_inputs.metal"), name, 64) };
            println!("{name}: {:?}", built.err());
        }
        panic!("`panel_inputs` is not in force");
    }
}

/// The lists that the bit checks compare with `none`: `LWIE_FORMS_BITS`, with `;` between
/// them, such as `exact` for a short run, or else `usual`.
fn compared(usual: &[&str]) -> Vec<String> {
    env::var("LWIE_FORMS_BITS").map_or_else(|_| usual.iter().map(|&names| names.into()).collect(),
        |lists| lists.split(';').map(str::to_owned).collect())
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

/// Remainders of 0, 1, 15, 16, 25 and 31 after the tiles, tails of 1, 3 and 41 tiles, with an even and an
/// odd number of tiles, and the readers of a session without and with a head.
#[test]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn exact_prompt_forms_leave_the_same_bits() {
    let (mut model, ids) = load(65_536);
    let mut failures = Vec::new();
    for reader in [MatrixReader::auto(), MatrixReader::drafted()] {
        model.set_matrix_reader(reader).unwrap();
        for n in [300, 1_100, 2_049, 2_500, 4_161, 6_176, 8_225, 8_240, 8_289, 8_304, 9_505, 9_520, 9_530, 9_985, 9_986, 10_000, 10_001, 10_016] {
            let usual = answer(&mut model, &ids[..n], "none");
            for names in &compared(&EXACT) {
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
        for names in &compared(&["device_queries", EXACT[EXACT.len() - 1]]) {
            let form = digest(names);
            let differ: Vec<_> = usual.0.iter().zip(&form.0).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| i).collect();
            println!("PROMPT_FORM_LONG n={n} sampled={sampled} forms={names} differ={differ:?} reply_equal={}", usual.1 == form.1);
            if usual != form { failures.push(format!("{n} {names}")); }
        }
    }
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
/// caches have no room: a small context, and the longest one. Both leave 63 tiles and 15
/// positions after the full blocks, so `padded_tiles` pads up to the end of the context.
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

/// The scores after a prompt whose last positions run in one exact pass (`end_pass`) are
/// as near to those of plain steps as with blocks of four, over every remainder that it
/// takes. The blocks before them bring most of the distance, and one length moves it
/// either way, so the lengths decide together. `LWIE_END_PASS_TILES` replaces the whole
/// tiles before the remainders, in ascending order. The distance may be up to 2% larger at the
/// upper end of the 95% interval of its geometric mean (Student's t on the logarithms).
#[test]
#[cfg(feature = "sampling")]
#[ignore = "loads OmniCoder; requires exclusive machine access"]
fn an_exact_end_is_as_near_to_plain_steps() {
    let (mut model, ids) = load(65_536);
    let tiles = env::var("LWIE_END_PASS_TILES").unwrap_or_else(|_| "63,141,203,251".into());
    let lengths: Vec<usize> = tiles.split(',').map(|n| n.parse::<usize>().unwrap())
        .flat_map(|tiles| (1..=15).map(move |rest| tiles * 32 + rest + 1)).collect();
    let ids: Vec<u32> = ids.iter().copied().cycle().take(*lengths.last().unwrap()).collect();
    let scores = |model: &mut NativeModel| {
        let ranked = model.every_score().unwrap();
        let mut scores = vec![0.0_f32; ranked.len()];
        for &(id, score) in &ranked { scores[id as usize] = score; }
        (ranked[0].0, scores)
    };
    // Every prompt starts as the longest one does, so its plain steps pass each length.
    model.set_blocked_prefill(false).unwrap();
    model.reset().unwrap();
    let mut from = 0;
    let steps: Vec<_> = lengths.iter().map(|&n| {
        model.greedy(&ids[from..n]).unwrap();
        from = n;
        scores(&mut model)
    }).collect();
    model.set_blocked_prefill(true).unwrap();
    model.set_fp16_prefill(true).unwrap();
    let served = EXACT[EXACT.len() - 1];
    let (mut ratios, mut agree) = (Vec::new(), [0; 2]);
    for (&n, (token, exact)) in lengths.iter().zip(&steps) {
        let mut largest = [0.0_f32; 2];
        for (arm, names) in [served.to_owned(), format!("{served},end_pass")].iter().enumerate() {
            choose(&mut model, names);
            model.reset().unwrap();
            model.greedy(&ids[..n]).unwrap();
            let (first, form) = scores(&mut model);
            largest[arm] = exact.iter().zip(&form).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            agree[arm] += usize::from(first == *token);
        }
        println!("END_PASS n={n} rest={} usual={:.4} end_pass={:.4}", (n - 1) % 32, largest[0], largest[1]);
        assert!(largest.iter().all(|d| d.is_finite() && *d > 0.0));
        ratios.push(f64::from(largest[1] / largest[0]));
    }
    let count = ratios.len() as f64;
    let mean = ratios.iter().map(|r| r.ln()).sum::<f64>() / count;
    let variance = ratios.iter().map(|r| (r.ln() - mean).powi(2)).sum::<f64>() / (count - 1.0);
    // The quantile of Student's t from that of the normal distribution (Cornish and Fisher).
    let (z, free) = (1.959_964_f64, count - 1.0);
    let t = z + (z.powi(3) + z) / (4.0 * free) + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * free * free);
    let half = t * (variance / count).sqrt();
    let [low, mean, high] = [mean - half, mean, mean + half].map(f64::exp);
    let most = ratios.iter().copied().fold(0.0, f64::max);
    println!("END_PASS mean_ratio={mean:.4} low={low:.4} high={high:.4} largest_ratio={most:.3} first_choice usual={} end_pass={} of {}", agree[0], agree[1], ratios.len());
    assert!(high <= 1.02 && most <= 1.5 && agree[1] >= agree[0]);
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
    let arms = text("LWIE_FORMS_ARMS", &format!("none;{};none", EXACT.join(";")));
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
