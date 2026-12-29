//! Compares the scalar reference with llama.cpp on a tiny model.
//! `fixtures/reference/generate.cpp` writes the files and states the pinned revision.

#[path = "fixtures/reference.rs"]
mod fixtures;

use fixtures::{Tiny, ATTENTION_BLOCK, BLOCKS, MULTIPLIERS, OFFSETS, SIZES};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::reference::{
    ngram_rows,
    record::{Options, Recorder},
    round_to_q4, DraftStep, Form, KeyValues, Rule, Run, Weakest, NO_EXPERT,
};

const TOKENS: &[u8] = include_bytes!("fixtures/reference/tokens.u8");

macro_rules! expected {
    ($name:literal) => {
        include_bytes!(concat!("fixtures/reference/", $name))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<_>>()
    };
}

fn tokens() -> Vec<u32> {
    TOKENS.iter().map(|&token| token.into()).collect()
}

/// The largest difference over the root mean square of the expected values.
/// llama.cpp adds in another order and approximates the exponential, so equal
/// formulas differ by rounding only.
fn difference(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let square: f32 = expected.iter().map(|value| value * value).sum();
    let highest = actual
        .iter()
        .zip(expected)
        .fold(0.0_f32, |highest, (a, b)| highest.max((a - b).abs()));
    assert!(actual.iter().all(|value| value.is_finite()));
    highest / (square / expected.len() as f32).sqrt()
}

#[track_caller]
fn close(what: &str, actual: &[f32], expected: &[f32], limit: f32) {
    let difference = difference(actual, expected);
    println!("{what}: {difference:.1e}");
    assert!(
        difference < limit,
        "{what} differs by {difference:e}; the limit is {limit:e}"
    );
}

fn integers(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn block(values: &[f32], block: usize) -> &[f32] {
    let size = values.len() / BLOCKS;
    &values[block * size..][..size]
}

/// One stage computed from llama.cpp's input of that stage.
const STAGE: f32 = 1e-5;
/// The whole pass, where the differences of every block add up.
const PASS: f32 = 1e-4;

#[test]
fn recurrent_mixer_and_attention_match() {
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let (inputs, outputs) = (expected!("mixer_in.f32"), expected!("mixer_out.f32"));
    for index in 0..BLOCKS {
        let actual = reference
            .mixer(index, block(&inputs, index), KeyValues::F32)
            .unwrap();
        close(
            &format!("mixer {index}"),
            &actual,
            block(&outputs, index),
            STAGE,
        );
    }
}

#[test]
fn sparse_selection_matches() {
    let tiny = Tiny::new();
    let inputs = expected!("mixer_in.f32");
    let input = block(&inputs, ATTENTION_BLOCK);
    let output = tiny
        .reference()
        .attention(ATTENTION_BLOCK, input, KeyValues::F32)
        .unwrap()
        .unwrap();
    let expected: &[u8] = include_bytes!("fixtures/reference/selected.u8");
    let mut dropped = 0;
    for (token, row) in expected
        .as_chunks::<{ TOKENS.len() }>()
        .0
        .iter()
        .enumerate()
    {
        let positions: Vec<_> = (0..row.len())
            .filter(|&position| row[position] == 1)
            .collect();
        assert_eq!(output.selected[token], positions, "token {token}");
        dropped += usize::from(positions.len() <= token);
    }
    // The first 11 tokens have no more than the two blocks that fit.
    assert_eq!(dropped, TOKENS.len() - 11);
}

#[test]
fn experts_match() {
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let (inputs, outputs) = (expected!("experts_in.f32"), expected!("experts_out.f32"));
    for index in 0..BLOCKS {
        let actual = reference.experts(index, block(&inputs, index)).unwrap();
        close(
            &format!("experts {index}"),
            &actual.output,
            block(&outputs, index),
            STAGE,
        );
    }
}

#[test]
fn stream_mixes_and_ngrams_match() {
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let (streams, mixer_out) = (expected!("streams.f32"), expected!("mixer_out.f32"));
    let (mixer_in, experts_in) = (expected!("mixer_in.f32"), expected!("experts_in.f32"));
    let experts_out = expected!("experts_out.f32");
    for index in 1..BLOCKS {
        let mut current = block(&streams, index - 1).to_vec();
        if index == 1 {
            // The mix after it is the first value that shows the n-gram embedding.
            reference.add_ngrams(&tokens(), &mut current).unwrap();
        }
        let mixed = reference.mixer_mix(index, &current).unwrap();
        close(
            &format!("mixer mix {index}"),
            &mixed.output,
            block(&mixer_in, index),
            STAGE,
        );
        reference.combine(&mut current, &mixed, block(&mixer_out, index));
        let mixed = reference.expert_mix(index, &current).unwrap();
        close(
            &format!("expert mix {index}"),
            &mixed.output,
            block(&experts_in, index),
            STAGE,
        );
        reference.combine(&mut current, &mixed, block(&experts_out, index));
        close(
            &format!("streams {index}"),
            &current,
            block(&streams, index),
            STAGE,
        );
    }
}

fn run(tiny: &Tiny, tokens: &[u32], key_values: KeyValues) -> Run {
    tiny.reference()
        .run(tokens, key_values, &[0, 1, 2])
        .unwrap()
}

#[test]
fn whole_pass_matches() {
    let tiny = Tiny::new();
    let actual = run(&tiny, &tokens(), KeyValues::F32);
    let mixer_in = expected!("mixer_in.f32");
    for (index, capture) in actual.captures.iter().enumerate() {
        close(
            &format!("capture {index}"),
            capture,
            block(&mixer_in, index + 1),
            PASS,
        );
    }
    close(
        "residual",
        &actual.residual,
        block(&expected!("streams.f32"), BLOCKS - 1),
        PASS,
    );
    close("hidden", &actual.hidden, &expected!("final.f32"), PASS);
    close(
        "logits",
        &tiny.reference().logits(&actual.hidden).unwrap(),
        &expected!("logits.f32"),
        PASS,
    );
    close(
        "expert weights",
        &actual.expert_weights.concat(),
        &expected!("expert_weights.f32"),
        PASS,
    );
    assert_eq!(
        actual.experts.concat(),
        integers(include_bytes!("fixtures/reference/experts.i32"))
    );
}

#[test]
fn prediction_block_matches_over_the_text() {
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let streams = expected!("streams.f32");
    let steps = reference
        .draft(&tokens(), block(&streams, BLOCKS - 1), KeyValues::F32, 1, 1)
        .unwrap();
    assert_eq!(steps[0].starts, (1..=TOKENS.len()).collect::<Vec<_>>());
    close(
        "draft streams",
        &steps[0].residual,
        &expected!("draft_streams.f32"),
        PASS,
    );
    close(
        "draft logits",
        &reference.logits(&steps[0].hidden).unwrap(),
        &expected!("draft_logits.f32"),
        PASS,
    );
}

#[test]
fn drafts_match_at_every_depth() {
    const DEPTH: usize = 6;
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let streams = expected!("streams.f32");
    let residual = block(&streams, BLOCKS - 1);
    let steps = reference
        .draft(&tokens(), residual, KeyValues::F32, 1, DEPTH)
        .unwrap();
    let (hidden, experts) = (
        expected!("draft_hidden.f32"),
        integers(include_bytes!("fixtures/reference/draft_experts.i32")),
    );
    let starts = TOKENS.len() - DEPTH;
    assert_eq!(hidden.len(), starts * DEPTH * 16);
    for (step, rows) in steps.iter().enumerate() {
        assert_eq!(rows.starts[..starts], (1..=starts).collect::<Vec<_>>());
        let of_step = |row: usize| row * DEPTH + step;
        let expected: Vec<_> = (0..starts)
            .flat_map(|row| &hidden[of_step(row) * 16..][..16])
            .copied()
            .collect();
        close(
            &format!("draft depth {}", step + 1),
            &rows.hidden[..starts * 16],
            &expected,
            PASS,
        );
        let expected: Vec<_> = (0..starts)
            .flat_map(|row| &experts[of_step(row) * 3..][..3])
            .copied()
            .collect();
        assert_eq!(rows.experts[..starts * 3], expected);
    }

    // A later first start gives the same rows. The last depth has none left.
    let later = reference
        .draft(&tokens(), residual, KeyValues::F32, 39, DEPTH)
        .unwrap();
    assert_eq!(
        later
            .iter()
            .map(|rows| rows.starts.len())
            .collect::<Vec<_>>(),
        [43, 3, 2, 1]
    );
    assert_eq!(later[3].starts, [39]);
    assert_eq!(
        bits(&later[3].hidden),
        bits(&steps[3].hidden[38 * 16..39 * 16])
    );
}

#[test]
fn next_experts_come_from_the_next_router() {
    let tiny = Tiny::new();
    let run = run(&tiny, &tokens(), KeyValues::F32);
    let inputs = expected!("experts_in.f32");
    assert_eq!(
        (run.next_experts.len(), run.next_scores.len()),
        (BLOCKS - 1, BLOCKS - 1)
    );
    for index in 0..BLOCKS - 1 {
        let router = tiny.values(&format!("blk.{}.ffn_gate_inp.weight", index + 1));
        for (token, input) in block(&inputs, index).as_chunks::<16>().0.iter().enumerate() {
            let scores: Vec<f32> = router
                .as_chunks::<16>()
                .0
                .iter()
                .map(|row| row.iter().zip(input).map(|(a, b)| a * b).sum())
                .collect();
            // The tiny model has 8 experts, fewer than a row holds.
            let chosen = &run.next_experts[index][token * 8..][..8];
            let expected: Vec<_> = chosen
                .iter()
                .map(|&expert| scores[expert as usize])
                .collect();
            assert!(
                expected.is_sorted_by(|a, b| a > b),
                "block {index}, token {token}"
            );
            assert!(difference(&run.next_scores[index][token * 8..][..8], &expected) < PASS);
        }
    }
}

#[test]
fn later_tokens_change_no_earlier_row() {
    let tiny = Tiny::new();
    let tokens = tokens();
    let whole = run(&tiny, &tokens, KeyValues::F32);
    for length in [1, 3, 4, 13, 42] {
        let prefix = run(&tiny, &tokens[..length], KeyValues::F32);
        assert_eq!(
            bits(&prefix.residual),
            bits(&whole.residual[..prefix.residual.len()]),
            "{length} tokens"
        );
        assert_eq!(
            bits(&prefix.hidden),
            bits(&whole.hidden[..prefix.hidden.len()]),
            "{length} tokens"
        );
    }
}

#[test]
fn int8_keys_and_values_change_little() {
    let tiny = Tiny::new();
    let inputs = expected!("mixer_in.f32");
    let input = block(&inputs, ATTENTION_BLOCK);
    let reference = tiny.reference();
    let exact = reference
        .attention(ATTENTION_BLOCK, input, KeyValues::F32)
        .unwrap()
        .unwrap();
    let int8 = reference
        .attention(ATTENTION_BLOCK, input, KeyValues::Int8)
        .unwrap()
        .unwrap();
    let difference = difference(&int8.output, &exact.output);
    println!("int8: {difference:.1e}");
    // Half a step of 1/127 on keys and values.
    assert!((1e-4..5e-2).contains(&difference), "{difference:e}");
    assert_eq!(int8.selected, exact.selected);
}

/// The index keys in BF16 that the engine stores, and the choice that they give.
#[test]
fn bf16_block_keys_choose_by_what_is_stored() {
    let mut tiny = Tiny::new();
    // Raw keys that share a large part, which the rotation leaves alone. So the
    // scores of the blocks are close.
    let mut key = tiny.values(&format!("blk.{ATTENTION_BLOCK}.indexer.k_proj.weight"));
    key.iter_mut().for_each(|value| *value *= 2e-3);
    key.as_chunks_mut::<16>().0[8..]
        .iter_mut()
        .for_each(|row| row[0] = 1.0);
    let bytes: Vec<u8> = key.iter().flat_map(|value| value.to_le_bytes()).collect();
    tiny.replace(
        &format!("blk.{ATTENTION_BLOCK}.indexer.k_proj.weight"),
        Format::F32,
        &bytes,
    );
    let inputs = expected!("mixer_in.f32");
    let mut input = block(&inputs, ATTENTION_BLOCK).to_vec();
    input
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .for_each(|row| row[0] = 1.0);

    let reference = tiny.reference();
    let attend = |key_values| {
        reference
            .attention_with_stored(ATTENTION_BLOCK, &input, key_values)
            .unwrap()
            .unwrap()
    };
    let ((int8, exact), (output, rounded)) = (attend(KeyValues::Int8), attend(KeyValues::Int8Bf16));
    assert_eq!(
        (bits(&exact.keys), bits(&exact.values)),
        (bits(&rounded.keys), bits(&rounded.values))
    );
    // The nearest number with 16 low bits of zero, found from both sides.
    for (&exact, &rounded) in exact.block_keys.iter().zip(&rounded.block_keys) {
        let low = f32::from_bits(exact.to_bits() & 0xffff_0000);
        let high = f32::from_bits((exact.to_bits() & 0xffff_0000) + 0x1_0000);
        let nearest = if (exact - low).abs() <= (high - exact).abs() {
            low
        } else {
            high
        };
        assert_eq!(rounded.to_bits(), nearest.to_bits(), "{exact:e}");
    }

    // The choice again, from the stored keys alone.
    let config = fixtures::config();
    let (heads, size) = (config.indexer_heads, config.indexer_head);
    let norm = tiny.values(&format!("blk.{ATTENTION_BLOCK}.indexer.q_norm.weight"));
    let queries = reference
        .multiply(
            &tiny.tensors[&format!("blk.{ATTENTION_BLOCK}.indexer.q_proj.weight")],
            &input,
        )
        .unwrap();
    let mut moved = 0;
    for (token, row) in queries.chunks_exact(heads * size).enumerate() {
        let scores: Vec<f32> = rounded
            .block_keys
            .chunks_exact(size)
            .take((token + 1) / 4)
            .map(|key| {
                let score = row.chunks_exact(size).fold(0.0, |sum, raw| {
                    let scale = 1.0
                        / (raw.iter().fold(0.0, |sum, value| sum + value * value) / size as f32
                            + 1e-6)
                            .sqrt();
                    let mut query: Vec<_> = raw
                        .iter()
                        .zip(&norm)
                        .map(|(value, weight)| value * scale * weight)
                        .collect();
                    let pairs = config.rope_dimensions / 2;
                    for pair in 0..pairs {
                        let angle =
                            token as f64 * config.rope_base.powf(-(pair as f64) / pairs as f64);
                        let (cos, sin) = (angle.cos() as f32, angle.sin() as f32);
                        let (x, y) = (query[pair], query[pair + pairs]);
                        (query[pair], query[pair + pairs]) = (x * cos - y * sin, x * sin + y * cos);
                    }
                    sum + query
                        .iter()
                        .zip(key)
                        .fold(0.0, |sum, (a, b)| sum + a * b)
                        .max(0.0)
                });
                score * (1.0 / (size as f32).sqrt())
            })
            .collect();
        let mut order: Vec<_> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(config.budget / 4);
        order.sort_unstable();
        let complete = (token + 1) / 4 * 4;
        let expected: Vec<_> = order
            .iter()
            .flat_map(|block| 4 * block..4 * block + 4)
            .chain(complete..token + 1)
            .collect();
        assert_eq!(output.selected[token], expected, "token {token}");
        moved += usize::from(output.selected[token] != int8.selected[token]);
    }
    println!(
        "{moved} of {} rows choose other blocks than with f32 keys",
        TOKENS.len()
    );
    assert!(moved > 0);
}

#[test]
fn ngram_window_ends_at_the_end_token() {
    let rows =
        |tokens: &[u32], position| ngram_rows(tokens, position, 5, &MULTIPLIERS, &OFFSETS, &SIZES);
    // Before the start, the window reads the end token.
    assert_eq!(rows(&[7], 0), rows(&[5, 5, 7], 2));
    // What precedes an end token has no effect, and the current token does not cut.
    assert_eq!(rows(&[9, 5, 7], 2), rows(&[8, 5, 7], 2));
    assert_ne!(rows(&[9, 5], 1), rows(&[8, 5], 1));
    // By hand, with small multipliers: 7*3 ^ 6*10 = 41, then 41 ^ 2*100 = 225.
    assert_eq!(
        ngram_rows(&[2, 6, 7], 2, 5, &[3, 10, 100], &[0, 1000], &[40, 200]),
        [1, 1025]
    );
}

#[test]
fn errors_name_the_tensor_or_the_input() {
    let mut tiny = Tiny::new();
    let reference = tiny.reference();
    let message = |error: std::io::Error| error.to_string();
    assert_eq!(
        message(reference.run(&[64], KeyValues::F32, &[]).unwrap_err()),
        "Token 64 is outside the vocabulary of 64"
    );
    assert_eq!(
        message(reference.run(&[1], KeyValues::F32, &[3]).unwrap_err()),
        "Block 3 has no next block to capture from"
    );
    drop(reference);

    // Q8_0 blocks of 32 values with an infinite scale.
    let mut block = [0_u8; 34];
    block[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
    tiny.replace(
        "blk.2.hc_attn_down_inject.weight",
        Format::Q8_0,
        &block.repeat(24),
    );
    let error = tiny.reference().run(&[1], KeyValues::F32, &[]).unwrap_err();
    assert_eq!(
        message(error),
        "Tensor blk.2.hc_attn_down_inject.weight: Non-finite block scale"
    );
}

#[test]
fn the_weakest_experts_stay_out() {
    let row = [0.5, 0.25, 0.125, 0.0625, 0.0625];
    let left = |rule, scaled| {
        let mut weights = row;
        Weakest {
            rule,
            scaled,
            blocks: None,
        }
        .apply(&mut weights);
        weights
    };
    assert_eq!(
        left(Rule::Under(0.125), false),
        [0.5, 0.25, 0.125, 0.0, 0.0]
    );
    assert_eq!(left(Rule::Under(0.9), false), [0.5, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(left(Rule::Best(2), false), [0.5, 0.25, 0.0, 0.0, 0.0]);
    assert_eq!(left(Rule::Best(9), false), row);
    assert_eq!(left(Rule::Share(0.75), false), [0.5, 0.25, 0.0, 0.0, 0.0]);
    assert_eq!(left(Rule::Share(0.76), false), [0.5, 0.25, 0.125, 0.0, 0.0]);
    assert_eq!(left(Rule::Best(1), true), [1.0, 0.0, 0.0, 0.0, 0.0]);

    let tiny = Tiny::new();
    let mut reference = tiny.reference();
    let used = reference.config().experts_used;
    let mut run = |weakest| {
        reference.leave_out(weakest);
        reference
            .run(&tokens(), KeyValues::F32, &[0, 1, 2])
            .unwrap()
    };
    let whole = run(None);
    let same = run(Some(Weakest {
        rule: Rule::Best(used),
        scaled: false,
        blocks: None,
    }));
    assert_eq!(bits(&same.hidden), bits(&whole.hidden));

    // The blocks up to the chosen one keep their experts, and those after it see the change.
    let one = run(Some(Weakest {
        rule: Rule::Best(1),
        scaled: false,
        blocks: Some(vec![1]),
    }));
    assert_eq!(bits(&one.captures[0]), bits(&whole.captures[0]));
    assert_ne!(bits(&one.captures[1]), bits(&whole.captures[1]));
    assert_eq!(one.experts[1], whole.experts[1]);
    for (left, all) in one.expert_weights[1]
        .chunks(used)
        .zip(whole.expert_weights[1].chunks(used))
    {
        assert_eq!(left[0], all[0]);
        assert!(left[1..].iter().all(|&weight| weight == 0.0));
    }
    assert!(one.expert_weights[2].iter().all(|&weight| weight > 0.0));
}

#[test]
fn records_have_the_documented_layout() {
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let tokens = tokens();
    let folder = tiny.path.with_extension("record");
    let options = Options {
        key_values: KeyValues::F32,
        shortest: 2,
        captures: vec![1],
        draft: 3,
        compact: false,
    };
    let mut recorder = Recorder::create(&folder, &reference, options.clone()).unwrap();
    recorder.add(&tokens[..4]).unwrap();
    recorder.add(&tokens).unwrap();
    recorder.finish().unwrap();
    assert!(
        Recorder::create(&folder, &reference, options.clone()).is_err(),
        "a used folder"
    );

    let read = |name: &str| std::fs::read(folder.join(name)).unwrap();
    let text = |name: &str| String::from_utf8(read(name)).unwrap();
    let floats = |name: &str| -> Vec<u32> {
        read(name)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
            .collect()
    };
    let (short, long) = (
        run(&tiny, &tokens[..4], KeyValues::F32),
        run(&tiny, &tokens, KeyValues::F32),
    );
    let join = |a: &[f32], b: &[f32]| [bits(a), bits(b)].concat();

    let line: Vec<_> = tokens[..4].iter().map(u32::to_string).collect();
    assert_eq!(
        text("sequences.txt").lines().next(),
        Some(line.join(" ").as_str())
    );
    let records = text("records.txt");
    assert!(records.starts_with("0 2\n0 3\n1 2\n1 3\n"));
    assert_eq!(records.lines().count(), 2 + tokens.len() - 2);
    // Prefix 2 is scored by the row of the second token.
    let logits = |run: &Run| {
        reference
            .logits(&run.hidden[16..run.hidden.len() - 16])
            .unwrap()
    };
    assert_eq!(floats("logits.f32"), join(&logits(&short), &logits(&long)));
    let best = text("top20.tsv");
    let first: Vec<_> = best.lines().next().unwrap().split('\t').collect();
    assert_eq!((&first[..2], first.len()), (&["0", "2"][..], 22));
    let row = &logits(&short)[..64];
    let highest = (0..64).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
    assert_eq!(first[2], format!("{highest}:{}", row[highest]));

    assert_eq!(floats("hidden.f32"), join(&short.hidden, &long.hidden));
    assert_eq!(
        floats("residual.f32"),
        join(&short.residual, &long.residual)
    );
    assert_eq!(
        floats("block-1.f32"),
        join(&short.captures[1], &long.captures[1])
    );
    let experts: Vec<u32> = read("experts.u16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b).into())
        .collect();
    assert_eq!(experts.len(), (4 + tokens.len()) * BLOCKS * 3);
    // The second token of the first sequence, in its last block.
    assert_eq!(experts[(BLOCKS + 3) * 3..][..3], short.experts[3][3..6]);
    assert_eq!(
        floats("expert-weights.f32")[(BLOCKS + 3) * 3..][..3],
        bits(&short.expert_weights[3][3..6])
    );
    let next: Vec<u32> = read("next-experts.u16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b).into())
        .collect();
    assert_eq!(next.len(), (4 + tokens.len()) * (BLOCKS - 1) * 8);
    // The second token of the first sequence, in its last row.
    assert_eq!(
        next[(BLOCKS - 1 + 2) * 8..][..8],
        short.next_experts[2][8..16]
    );
    assert_eq!(
        floats("next-scores.f32")[(BLOCKS - 1 + 2) * 8..][..8],
        bits(&short.next_scores[2][8..16])
    );

    // Four tokens hold the guesses of two steps from 2 tokens and of one from 3.
    let drafts = text("draft-top20.tsv");
    let lines: Vec<Vec<_>> = drafts
        .lines()
        .map(|line| line.split('\t').collect())
        .collect();
    let keys: Vec<_> = lines
        .iter()
        .take(4)
        .map(|line| line[..3].join(" "))
        .collect();
    assert_eq!(keys, ["0 2 1", "0 2 2", "0 3 1", "1 2 1"]);
    assert_eq!(lines.len(), 3 + (41 + 40 + 39));
    let steps = reference
        .draft(&tokens[..4], &short.residual, KeyValues::F32, 2, 3)
        .unwrap();
    let scores = reference.logits(&steps[1].hidden[..16]).unwrap();
    let highest = (0..64)
        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
        .unwrap();
    assert_eq!(
        (lines[1].len(), lines[1][3]),
        (23, format!("{highest}:{}", scores[highest]).as_str())
    );
    let chosen: Vec<u32> = read("draft-experts.u16")
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b).into())
        .collect();
    assert_eq!(chosen.len(), lines.len() * 3);
    assert_eq!(chosen[3..6], steps[1].experts[..3]);
    std::fs::remove_dir_all(&folder).unwrap();

    let mut recorder = Recorder::create(
        &folder,
        &reference,
        Options {
            compact: true,
            draft: 0,
            ..options
        },
    )
    .unwrap();
    recorder.add(&tokens).unwrap();
    recorder.finish().unwrap();
    let mut names: Vec<_> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        [
            "expert-weights.f32",
            "experts.u16",
            "hidden.f32",
            "next-experts.u16",
            "next-scores.f32",
            "records.txt",
            "sequences.txt",
            "top20.tsv",
        ]
    );
    std::fs::remove_dir_all(folder).unwrap();
}

/// A form of the prediction block over the first tokens, few enough that its
/// attention selects them all.
fn opinion(tiny: &Tiny, form: &Form, sees: impl Fn(usize) -> Vec<usize>) -> DraftStep {
    let streams = expected!("streams.f32");
    let streams = &block(&streams, BLOCKS - 1)[..FEW * 64];
    tiny.reference()
        .opinion(&tokens()[..FEW], streams, KeyValues::F32, form, sees)
        .unwrap()
}

const FEW: usize = 11;

fn all(row: usize) -> Vec<usize> {
    (0..=row).collect()
}

#[test]
fn the_default_form_is_the_whole_block() {
    let tiny = Tiny::new();
    let form = opinion(&tiny, &Form::default(), all);
    let streams = expected!("streams.f32");
    let streams = &block(&streams, BLOCKS - 1)[..FEW * 64];
    let whole = &tiny
        .reference()
        .draft(&tokens()[..FEW], streams, KeyValues::F32, 1, 1)
        .unwrap()[0];
    assert_eq!(bits(&form.hidden), bits(&whole.hidden));
    assert_eq!(form.experts, whole.experts);
    // The scores of a few tokens are those of the whole head.
    let logits = tiny.reference().logits(&form.hidden[..16]).unwrap();
    let some = tiny
        .reference()
        .token_scores(&form.hidden[..16], &[3, 60, 0])
        .unwrap();
    assert_eq!(bits(&some), bits(&[logits[3], logits[60], logits[0]]));
}

#[test]
fn a_row_sees_only_what_a_form_shows_it() {
    let tiny = Tiny::new();
    let whole = opinion(&tiny, &Form::default(), all).hidden;
    let window = opinion(&tiny, &Form::default(), |row| {
        (row.saturating_sub(3)..=row).collect()
    })
    .hidden;
    assert_eq!(bits(&window[..4 * 16]), bits(&whole[..4 * 16]));
    assert!((4..FEW).all(|row| window[row * 16..][..16] != whole[row * 16..][..16]));
    let streams = vec![0.0; FEW * 64];
    let later = tiny.reference().opinion(
        &tokens()[..FEW],
        &streams,
        KeyValues::F32,
        &Form::default(),
        |row| vec![row + 1],
    );
    assert!(later
        .unwrap_err()
        .to_string()
        .contains("none after its own"));
}

#[test]
fn fewer_experts_run_as_a_form_says() {
    let tiny = Tiny::new();
    let whole = opinion(&tiny, &Form::default(), all);
    // The tiny model runs 3 of 8 experts.
    let absent = whole.experts[0] as usize;
    let present: Vec<_> = (0..8).map(|expert| expert != absent).collect();
    let run = |form: Form| opinion(&tiny, &form, all);
    let row = |step: &DraftStep| {
        (
            step.experts[..3].to_vec(),
            step.expert_weights[..3].to_vec(),
        )
    };

    let (experts, weights) = row(&run(Form {
        experts: Some(2),
        ..Form::default()
    }));
    assert_eq!(experts, [whole.experts[0], whole.experts[1], NO_EXPERT]);
    assert!((weights[0] + weights[1] - 1.0).abs() < 1e-6 && weights[2] == 0.0);
    let (experts, weights) = row(&run(Form {
        present: Some(present.clone()),
        hold: true,
        ..Form::default()
    }));
    assert_eq!(experts, [whole.experts[1], whole.experts[2], NO_EXPERT]);
    assert_eq!(weights[..2], whole.expert_weights[1..3]);
    let (experts, weights) = row(&run(Form {
        present: Some(present.clone()),
        ..Form::default()
    }));
    assert_eq!(experts, [whole.experts[1], whole.experts[2], NO_EXPERT]);
    assert!((weights[0] + weights[1] - 1.0).abs() < 1e-6);
    let (experts, _) = row(&run(Form {
        present: Some(present),
        refill: true,
        ..Form::default()
    }));
    assert!(
        experts[..2] == whole.experts[1..3]
            && experts[2] != NO_EXPERT
            && experts[2] as usize != absent
    );
    let none = run(Form {
        experts: Some(0),
        ..Form::default()
    });
    assert!(
        none.experts.iter().all(|&expert| expert == NO_EXPERT)
            && none.hidden.iter().all(|value| value.is_finite())
    );
}

#[test]
fn rounding_to_q4_keeps_what_the_format_can_hold() {
    // Codes 0 to 15 in steps of 0.5 from -2, in every block of 32.
    let held: Vec<f32> = (0..256)
        .map(|index| (index * 7 % 16) as f32 * 0.5 - 2.0)
        .collect();
    let mut rounded = held.clone();
    round_to_q4(&mut rounded);
    close("held", &rounded, &held, 1e-5);
    let mut noisy: Vec<f32> = (0..2048)
        .map(|index| ((index * index) as f32 * 0.37).sin())
        .collect();
    let before = noisy.clone();
    round_to_q4(&mut noisy);
    // Half a step is a fifteenth of the block's range of 2, and the scales are rounded too.
    assert!(noisy.iter().zip(&before).all(|(a, b)| (a - b).abs() < 0.08));
    assert!(noisy.as_chunks::<32>().0.iter().all(|block| {
        let mut values = block.to_vec();
        values.sort_by(f32::total_cmp);
        values.dedup();
        values.len() <= 16
    }));
    let mut zeros = vec![0.0; 256];
    round_to_q4(&mut zeros);
    assert!(zeros.iter().all(|&value| value == 0.0));
}
