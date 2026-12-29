//! Outputs, memory and prompt time with and without shared weight expansions
//! (SPLASH-02) on the loaded model.
use super::*;

#[cfg(feature = "sampling")]
fn live_state(model: &mut NativeModel, kept: usize) -> Vec<Vec<u8>> {
    use crate::{attention_inputs::KV_SLOT_BYTES, decode_workspace::Persistent};
    let mut ranges = Vec::new();
    for stored in model.bindings.workspace.persistent() {
        match stored {
            Persistent::Recurrent { history, state } => ranges.extend([
                (history.start, history.byte_len),
                (state.start, state.byte_len),
            ]),
            Persistent::Attention { key, value } => ranges.extend([
                (key.start, kept * KV_SLOT_BYTES),
                (value.start, kept * KV_SLOT_BYTES),
            ]),
        }
    }
    ranges.push((
        model.bindings.workspace.output().logits,
        VOCABULARY as usize * 4,
    ));
    ranges
        .into_iter()
        .map(|(start, len)| {
            buffer_bytes(&mut model.buffers, start, len)
                .unwrap()
                .to_vec()
        })
        .collect()
}

/// Outputs, memory and prompt time on one loaded model. `staged` expands the
/// weights for every block. It runs as two arms, whose difference is the noise of the instrument.
/// LWIE_TEST_ARMS names the others: shared and a number of blocks per
/// expansion (default shared0, the count that the engine selects), and wide (blocks of 4,096).
/// LWIE_TEST_LONG_IDS adds prompts from comma-separated files of IDs, and
/// LWIE_TEST_PREFIXES adds the first tokens of the code prompt at each length.
/// LWIE_TEST_FIXTURES=0 leaves out the 3K code and prose prompts.
/// LWIE_TEST_OUTPUTS sets the compared output tokens (0 only times) and
/// LWIE_TEST_ROUNDS the timed rounds (0 only compares). Time in a process of its
/// own: a prompt that follows a long generation gives a biased time. Every timed
/// prompt also follows the same untimed one.
#[test]
#[cfg(feature = "sampling")]
#[ignore = "loads the 9B model and requires exclusive GPU access"]
fn shared_prompt_blocks_report_outputs_and_prompt_time() {
    use crate::sample::Params;
    use std::{
        env,
        fs::{self, File},
        io::BufReader,
        time::Instant,
    };
    let mut arms = vec![("staged", 1), ("staged_again", 1)];
    let names = env::var("LWIE_TEST_ARMS").unwrap_or("shared0".to_string());
    for name in names.split(',') {
        arms.push(match name {
            "wide" => (name, 1),
            _ => (
                name,
                name.strip_prefix("shared")
                    .and_then(|n| n.parse().ok())
                    .unwrap_or_else(|| panic!("unknown arm {name}")),
            ),
        });
    }
    let width = |arm: &str| if arm == "wide" { 4096 } else { 0 };
    let count = |name: &str, default: usize| env::var(name).map_or(default, |v| v.parse().unwrap());
    let (outputs, rounds) = (
        count("LWIE_TEST_OUTPUTS", 1024),
        count("LWIE_TEST_ROUNDS", 0),
    );
    let file = File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
    let size = file.metadata().unwrap().len();
    let mut reader = BufReader::new(file);
    let tokenizer =
        crate::bpe::ByteBpe::from_gguf(gguf::read_tokenizer(&mut reader, size).unwrap()).unwrap();
    let code = crate::text::encode(
        &tokenizer,
        include_str!("../tests/fixtures/python_decode_3000.py"),
    )
    .unwrap();
    let prose = crate::text::encode(
        &tokenizer,
        include_str!("../tests/fixtures/quijote_3000.txt"),
    )
    .unwrap();
    let mut prompts = env::var("LWIE_TEST_PREFIXES")
        .iter()
        .flat_map(|list| list.split(','))
        .filter(|n| !n.is_empty())
        .map(|n| {
            (
                "code_prefix".to_string(),
                code[..n.trim().parse().unwrap()].to_vec(),
            )
        })
        .collect::<Vec<_>>();
    let before = code.clone();
    if count("LWIE_TEST_FIXTURES", 1) != 0 {
        prompts.extend([("code".to_string(), code), ("prose".to_string(), prose)]);
    }
    for path in env::var("LWIE_TEST_LONG_IDS")
        .iter()
        .flat_map(|list| list.split(','))
        .filter(|p| !p.is_empty())
    {
        let text = fs::read_to_string(path).unwrap();
        let ids = text
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .split(',')
            .map(|id| id.trim().parse().unwrap())
            .collect();
        prompts.push((path.to_string(), ids));
    }
    let longest = prompts
        .iter()
        .map(|(_, ids)| ids.len())
        .max()
        .unwrap()
        .max(before.len());
    let mut model = NativeModel::load(reader, size, longest + outputs + 1).unwrap();
    model.set_fp16_prefill(true).unwrap();
    for (name, prompt) in &prompts {
        let n = prompt.len();
        for (policy, params) in [
            ("greedy", None),
            ("sampled", Some(Params::recommended(20261223))),
        ] {
            if outputs == 0 {
                break;
            }
            let mut reference: Option<(Vec<u32>, Vec<Vec<u8>>)> = None;
            for &(arm, choice) in &arms {
                model.set_shared_prompt_blocks(choice).unwrap();
                model.set_prefill_width(width(arm)).unwrap();
                model.reset().unwrap();
                model.set_sampling(params).unwrap();
                let mut ids = vec![model.greedy(prompt).unwrap()];
                let state = live_state(&mut model, n);
                while ids.len() < outputs {
                    ids.push(model.greedy(&[*ids.last().unwrap()]).unwrap());
                }
                let metal = model.metal_allocated_bytes();
                let extra = super::hybrid::SHARED_BYTES.take();
                let (want, exact) = reference.get_or_insert_with(|| (ids.clone(), state.clone()));
                let differs = ids.iter().zip(want.iter()).position(|(a, b)| a != b);
                println!("PREFILL_OUTPUT prompt={name} n={n} policy={policy} arm={arm} first_different_output={differs:?} \
                    of={outputs} state_bit_equal={} metal_bytes={metal} shared_bytes={extra}", &state == exact);
            }
        }
        model.set_sampling(None).unwrap();
        if rounds == 0 {
            continue;
        }
        let mut times = vec![Vec::new(); arms.len()];
        for round in 0..=rounds {
            // The first round warms up. The order is mirrored in the others.
            let mut order = (0..arms.len()).collect::<Vec<_>>();
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                // The same run precedes every sample, whatever its arm.
                model.set_shared_prompt_blocks(1).unwrap();
                model.set_prefill_width(width(arms[arm].0)).unwrap();
                model.reset().unwrap();
                model.greedy(&before).unwrap();
                model.set_shared_prompt_blocks(arms[arm].1).unwrap();
                model.reset().unwrap();
                let start = Instant::now();
                model.greedy(prompt).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1e3;
                if round > 0 {
                    times[arm].push(ms);
                }
            }
        }
        for ((arm, _), all) in arms.iter().zip(&times) {
            println!("PREFILL_TIME prompt={name} n={n} arm={arm} samples_ms={all:.2?}");
            let saved = all
                .iter()
                .zip(&times[0])
                .map(|(candidate, control)| control - candidate)
                .collect();
            let (time, saving) = (spread(all.clone()), spread(saved));
            println!("PREFILL_TIME prompt={name} n={n} arm={arm} median_ms={:.2} min={:.2} max={:.2} tokens_s={:.1} \
                saving_ms={:.2} saving_min={:.2} saving_max={:.2}", time[1], time[0], time[2],
                n as f64 * 1e3 / time[1], saving[1], saving[0], saving[2]);
        }
    }
    model.set_shared_prompt_blocks(1).unwrap();
}

/// Minimum, median and maximum.
#[cfg(feature = "sampling")]
fn spread(mut all: Vec<f64>) -> [f64; 3] {
    all.sort_by(f64::total_cmp);
    [
        all[0],
        (all[(all.len() - 1) / 2] + all[all.len() / 2]) / 2.0,
        all[all.len() - 1],
    ]
}
