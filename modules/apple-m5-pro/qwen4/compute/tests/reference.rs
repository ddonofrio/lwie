//! Compares the scalar reference with llama.cpp on a tiny model.
//! `fixtures/reference/generate.cpp` writes the files and states the pinned revision.

#[path = "fixtures/reference.rs"]
mod fixtures;

use fixtures::{Tiny, ATTENTION_BLOCK, BLOCKS, MULTIPLIERS, OFFSETS, SIZES};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::reference::{ngram_rows, record::Recorder, KeyValues, Run};

const TOKENS: &[u8] = include_bytes!("fixtures/reference/tokens.u8");

macro_rules! expected {
    ($name:literal) => {
        include_bytes!(concat!("fixtures/reference/", $name))
            .as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect::<Vec<_>>()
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
    let highest = actual.iter().zip(expected).fold(0.0_f32, |highest, (a, b)| highest.max((a - b).abs()));
    assert!(actual.iter().all(|value| value.is_finite()));
    highest / (square / expected.len() as f32).sqrt()
}

#[track_caller]
fn close(what: &str, actual: &[f32], expected: &[f32], limit: f32) {
    let difference = difference(actual, expected);
    println!("{what}: {difference:.1e}");
    assert!(difference < limit, "{what} differs by {difference:e}; the limit is {limit:e}");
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
        let actual = reference.mixer(index, block(&inputs, index), KeyValues::F32).unwrap();
        close(&format!("mixer {index}"), &actual, block(&outputs, index), STAGE);
    }
}

#[test]
fn sparse_selection_matches() {
    let tiny = Tiny::new();
    let inputs = expected!("mixer_in.f32");
    let input = block(&inputs, ATTENTION_BLOCK);
    let output = tiny.reference().attention(ATTENTION_BLOCK, input, KeyValues::F32).unwrap().unwrap();
    let expected: &[u8] = include_bytes!("fixtures/reference/selected.u8");
    let mut dropped = 0;
    for (token, row) in expected.as_chunks::<{ TOKENS.len() }>().0.iter().enumerate() {
        let positions: Vec<_> = (0..row.len()).filter(|&position| row[position] == 1).collect();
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
        close(&format!("experts {index}"), &actual.output, block(&outputs, index), STAGE);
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
        close(&format!("mixer mix {index}"), &mixed.output, block(&mixer_in, index), STAGE);
        reference.combine(&mut current, &mixed, block(&mixer_out, index));
        let mixed = reference.expert_mix(index, &current).unwrap();
        close(&format!("expert mix {index}"), &mixed.output, block(&experts_in, index), STAGE);
        reference.combine(&mut current, &mixed, block(&experts_out, index));
        close(&format!("streams {index}"), &current, block(&streams, index), STAGE);
    }
}

fn run(tiny: &Tiny, tokens: &[u32], key_values: KeyValues) -> Run {
    tiny.reference().run(tokens, key_values, &[0, 1, 2]).unwrap()
}

#[test]
fn whole_pass_matches() {
    let tiny = Tiny::new();
    let actual = run(&tiny, &tokens(), KeyValues::F32);
    let mixer_in = expected!("mixer_in.f32");
    for (index, capture) in actual.captures.iter().enumerate() {
        close(&format!("capture {index}"), capture, block(&mixer_in, index + 1), PASS);
    }
    close("residual", &actual.residual, block(&expected!("streams.f32"), BLOCKS - 1), PASS);
    close("hidden", &actual.hidden, &expected!("final.f32"), PASS);
    close("logits", &tiny.reference().logits(&actual.hidden).unwrap(), &expected!("logits.f32"), PASS);
    close("expert weights", &actual.expert_weights.concat(), &expected!("expert_weights.f32"), PASS);
    let experts: Vec<_> = include_bytes!("fixtures/reference/experts.i32")
        .as_chunks::<4>().0.iter().map(|bytes| u32::from_le_bytes(*bytes)).collect();
    assert_eq!(actual.experts.concat(), experts);
}

#[test]
fn later_tokens_change_no_earlier_row() {
    let tiny = Tiny::new();
    let tokens = tokens();
    let whole = run(&tiny, &tokens, KeyValues::F32);
    for length in [1, 3, 4, 13, 42] {
        let prefix = run(&tiny, &tokens[..length], KeyValues::F32);
        assert_eq!(bits(&prefix.residual), bits(&whole.residual[..prefix.residual.len()]), "{length} tokens");
        assert_eq!(bits(&prefix.hidden), bits(&whole.hidden[..prefix.hidden.len()]), "{length} tokens");
    }
}

#[test]
fn int8_keys_and_values_change_little() {
    let tiny = Tiny::new();
    let inputs = expected!("mixer_in.f32");
    let input = block(&inputs, ATTENTION_BLOCK);
    let reference = tiny.reference();
    let exact = reference.attention(ATTENTION_BLOCK, input, KeyValues::F32).unwrap().unwrap();
    let int8 = reference.attention(ATTENTION_BLOCK, input, KeyValues::Int8).unwrap().unwrap();
    let difference = difference(&int8.output, &exact.output);
    println!("int8: {difference:.1e}");
    // Half a step of 1/127 on keys and values.
    assert!((1e-4..5e-2).contains(&difference), "{difference:e}");
    assert_eq!(int8.selected, exact.selected);
}

#[test]
fn ngram_window_ends_at_the_end_token() {
    let rows = |tokens: &[u32], position| ngram_rows(tokens, position, 5, &MULTIPLIERS, &OFFSETS, &SIZES);
    // Before the start, the window reads the end token.
    assert_eq!(rows(&[7], 0), rows(&[5, 5, 7], 2));
    // What precedes an end token has no effect, and the current token does not cut.
    assert_eq!(rows(&[9, 5, 7], 2), rows(&[8, 5, 7], 2));
    assert_ne!(rows(&[9, 5], 1), rows(&[8, 5], 1));
    // By hand, with small multipliers: 7*3 ^ 6*10 = 41, then 41 ^ 2*100 = 225.
    assert_eq!(ngram_rows(&[2, 6, 7], 2, 5, &[3, 10, 100], &[0, 1000], &[40, 200]), [1, 1025]);
}

#[test]
fn errors_name_the_tensor_or_the_input() {
    let mut tiny = Tiny::new();
    let reference = tiny.reference();
    let message = |error: std::io::Error| error.to_string();
    assert_eq!(message(reference.run(&[64], KeyValues::F32, &[]).unwrap_err()), "Token 64 is outside the vocabulary of 64");
    assert_eq!(message(reference.run(&[1], KeyValues::F32, &[3]).unwrap_err()), "Block 3 has no next block to capture from");
    drop(reference);

    // Q8_0 blocks of 32 values with an infinite scale.
    let mut block = [0_u8; 34];
    block[..2].copy_from_slice(&0x7c00_u16.to_le_bytes());
    tiny.replace("blk.2.hc_attn_down_inject.weight", Format::Q8_0, &block.repeat(24));
    let error = tiny.reference().run(&[1], KeyValues::F32, &[]).unwrap_err();
    assert_eq!(message(error), "Tensor blk.2.hc_attn_down_inject.weight: Non-finite block scale");
}

#[test]
fn records_have_the_documented_layout() {
    let tiny = Tiny::new();
    let reference = tiny.reference();
    let tokens = tokens();
    let folder = tiny.path.with_extension("record");
    let mut recorder = Recorder::create(&folder, &reference, KeyValues::F32, 2, &[1]).unwrap();
    recorder.add(&tokens[..4]).unwrap();
    recorder.add(&tokens).unwrap();
    recorder.finish().unwrap();
    assert!(Recorder::create(&folder, &reference, KeyValues::F32, 2, &[1]).is_err(), "a used folder");

    let read = |name: &str| std::fs::read(folder.join(name)).unwrap();
    let text = |name: &str| String::from_utf8(read(name)).unwrap();
    let floats = |name: &str| -> Vec<u32> {
        read(name).as_chunks::<4>().0.iter().map(|bytes| u32::from_le_bytes(*bytes)).collect()
    };
    let (short, long) = (run(&tiny, &tokens[..4], KeyValues::F32), run(&tiny, &tokens, KeyValues::F32));
    let join = |a: &[f32], b: &[f32]| [bits(a), bits(b)].concat();

    let line: Vec<_> = tokens[..4].iter().map(u32::to_string).collect();
    assert_eq!(text("sequences.txt").lines().next(), Some(line.join(" ").as_str()));
    let records = text("records.txt");
    assert!(records.starts_with("0 2\n0 3\n1 2\n1 3\n"));
    assert_eq!(records.lines().count(), 2 + tokens.len() - 2);
    // Prefix 2 is scored by the row of the second token.
    let logits = |run: &Run| reference.logits(&run.hidden[16..run.hidden.len() - 16]).unwrap();
    assert_eq!(floats("logits.f32"), join(&logits(&short), &logits(&long)));
    let best = text("top20.tsv");
    let first: Vec<_> = best.lines().next().unwrap().split('\t').collect();
    assert_eq!((&first[..2], first.len()), (&["0", "2"][..], 22));
    let row = &logits(&short)[..64];
    let highest = (0..64).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
    assert_eq!(first[2], format!("{highest}:{}", row[highest]));

    assert_eq!(floats("hidden.f32"), join(&short.hidden, &long.hidden));
    assert_eq!(floats("residual.f32"), join(&short.residual, &long.residual));
    assert_eq!(floats("block-1.f32"), join(&short.captures[1], &long.captures[1]));
    let experts: Vec<u32> = read("experts.u16").as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b).into()).collect();
    assert_eq!(experts.len(), (4 + tokens.len()) * BLOCKS * 3);
    // The second token of the first sequence, in its last block.
    assert_eq!(experts[(BLOCKS + 3) * 3..][..3], short.experts[3][3..6]);
    assert_eq!(floats("expert-weights.f32")[(BLOCKS + 3) * 3..][..3], bits(&short.expert_weights[3][3..6]));
    std::fs::remove_dir_all(folder).unwrap();
}
