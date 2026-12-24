//! Texts past 2,051 tokens on the small made model, and the memory that they take
//! from its experts.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::engine::{Engine, Form, Session, Settings};
use lwie_qwen4_metal::expert_step::Mechanism;
use lwie_qwen4_metal::expert_store::CHUNK;
use lwie_qwen4_metal::memory::{extent_bytes, Limits, Parts, Plan, EXPERT_BYTES};
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::reference::{KeyValues, Stage};
use small::{engine, Small, SLOTS};

const WIDTH: usize = 2048;
const ROWS: usize = 16;
/// Slots that the plan of these tests has beside one extent of keys and values.
const MOST: usize = SLOTS + 2 * CHUNK;

fn text(count: usize) -> Vec<u32> {
    (0..count as u32).map(|index| index.wrapping_mul(2_654_435_761) >> 20).collect()
}

fn chain(rows: usize) -> Vec<Option<usize>> {
    (0..rows).map(|row| row.checked_sub(1)).collect()
}

/// Reads tokens in chains of up to 16, and gives the rows that the head read.
fn read(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> Vec<f32> {
    let mut hidden = Vec::with_capacity(tokens.len() * WIDTH);
    for tokens in tokens.chunks(ROWS) {
        engine.verify(session, tokens, &chain(tokens.len())).unwrap();
        (0..tokens.len()).for_each(|row| hidden.extend(engine.hidden_after(row)));
        keep(engine, session, &(0..tokens.len()).collect::<Vec<_>>());
    }
    hidden
}

fn keep(engine: &Engine, session: &mut Session, kept: &[usize]) {
    let mut command = engine.device().command().unwrap();
    // SAFETY: the command ends before the next pass.
    unsafe { engine.keep(&mut command, session, kept).unwrap() };
    command.commit().wait().unwrap();
}

/// A context of two extents, where the second takes the room of 26 or 27 experts.
fn plan() -> Plan {
    let parts = Parts { dense: 0, draft: 0, state: 0, ngram_cache: 0, head: 0, choice: 0, process: 0 };
    let ceiling = MOST as u64 * EXPERT_BYTES + extent_bytes();
    Plan::new(Limits { ceiling, image_reserve: 0, context: 8192, most_slots: MOST as u64 }, parts).unwrap()
}

/// One test, because the model takes a while to write.
#[test]
fn a_long_text_chooses_its_blocks_and_takes_memory_from_the_experts() {
    let text = text(4112);
    let small = Small::new(&text);
    let device = Device::open().unwrap();

    // Without the matrix units, the rows of a pass have the bits of plain steps. One
    // tree reaches the 513th and the 514th block. The other goes on in the second
    // extent, where the commit moves its last rows.
    let mut exact = engine(&device, &small, Settings { registers: true, ..Settings::default() });
    for before in [2050, 4093] {
        a_tree_gives_what_plain_steps_give(&mut exact, &text, before);
    }
    drop(exact);

    let mut engine = engine(&device, &small, Settings::default());
    a_choice_adds_three_dispatches_and_one_wait(&mut engine, &text);

    let mut session = engine.session().unwrap();
    let expected = read(&mut engine, &mut session, &text);
    drop(session);
    assert_eq!(engine.slots(), SLOTS, "without a plan the store keeps its size");

    // The same text from a store that grows, shrinks and grows again.
    let mut engine = engine.with_plan(plan());
    for round in 0..2 {
        let mut session = engine.session().unwrap();
        let mut found = read(&mut engine, &mut session, &text[..4096]);
        assert_eq!(engine.slots(), MOST, "round {round}");
        found.extend(read(&mut engine, &mut session, &text[4096..]));
        assert_eq!(engine.slots(), MOST - CHUNK, "round {round}");
        assert!(found == expected, "round {round} differs");

        // Two extents are the whole context, and a refused pass changes nothing.
        let mut other = engine.session().unwrap();
        assert!(engine.step(&mut other, 5).is_err());
        assert_eq!((other.tokens(), engine.slots()), (0, MOST - CHUNK));
        drop(session);
        engine.step(&mut other, 5).unwrap();
        assert_eq!(engine.slots(), MOST);
    }
}

fn a_tree_gives_what_plain_steps_give(engine: &mut Engine, text: &[u32], before: usize) {
    let parents = [None, Some(0), Some(0), Some(1), Some(3), Some(4), Some(5)];
    let tokens = &text[before..before + parents.len()];
    let mut session = engine.session().unwrap();
    read(engine, &mut session, &text[..before]);
    engine.verify(&mut session, tokens, &parents).unwrap();
    let found: Vec<_> = (0..tokens.len()).map(|row| engine.hidden_after(row)).collect();
    let kept = [0, 1, 3, 4, 5, 6];
    keep(engine, &mut session, &kept);

    let mut report = Report::default();
    let mut plain = engine.session().unwrap();
    read(engine, &mut plain, &text[..before]);
    for row in kept {
        engine.step(&mut plain, tokens[row]).unwrap();
        report.compare_rounded(format!("row {row} after {before}"), 0.0, &engine.hidden(), &found[row]);
    }
    // Both texts go on from the same place.
    for &token in &text[..8] {
        engine.step(&mut plain, token).unwrap();
        let expected = engine.hidden();
        engine.step(&mut session, token).unwrap();
        report.compare_rounded(format!("{} tokens", plain.tokens()), 0.0, &expected, &engine.hidden());
    }
    let [expected, left] = [&plain, &session].map(|session| session.stored(0).unwrap());
    for (part, expected, left) in [
        ("keys", expected.keys, left.keys), ("values", expected.values, left.values),
        ("block keys", expected.block_keys, left.block_keys),
    ] {
        report.compare_rounded(format!("{part} after {before}"), 0.0, &expected, &left);
    }
    assert!(report.passed(), "{report}");
}

fn a_choice_adds_three_dispatches_and_one_wait(engine: &mut Engine, text: &[u32]) {
    engine.form = Form::default();
    let mut session = engine.session().unwrap();
    read(engine, &mut session, &text[..2050]);
    let [short, long] = [0, 1].map(|_| engine.step(&mut session, 5).unwrap().times);
    if engine.experts().mechanism() == Mechanism::Spin {
        assert_eq!(long[0].dispatches - short[0].dispatches, 3);
        assert_eq!(long[0].barriers - short[0].barriers, 1);
    }
}

/// The rows of tokens whose experts have clear scores in every block, by the
/// reference. The engine rounds rows to BF16, and where two experts are as good as
/// equal it can choose the other one. Such a row then differs by far more than the
/// rounding, and the rows around it do not. Every row that did so in an emulation of
/// the device had scores closer than this share of the best one.
const CLEAR: f32 = 0.01;

/// The least share of the blocks that the reference leaves out which the engine leaves
/// out too. Rounded rows can swap blocks with close scores.
const SAME: f64 = 0.9;

/// What the reference gives for each token of a text.
struct Expected {
    hidden: Vec<f32>,
    clear: Vec<bool>,
    /// The positions that the attention block reads.
    selected: Vec<Vec<usize>>,
}

fn reference(small: &Small, text: &[u32]) -> Expected {
    let reference = small.reference();
    let used = reference.config().experts_used;
    let mut expected = Expected { hidden: Vec::new(), clear: vec![true; text.len()], selected: Vec::new() };
    reference.walk(text, KeyValues::Int8Bf16, |stage| {
        match stage {
            Stage::MixerMix { block, mixed, .. } => {
                if let Some(attention) = reference.attention(block, &mixed.output, KeyValues::Int8Bf16)? {
                    expected.selected = attention.selected;
                }
            }
            Stage::Experts { block, input, .. } => {
                let (_, scores) = reference.best_experts(block, input, used + 1)?;
                for (clear, scores) in expected.clear.iter_mut().zip(scores.chunks_exact(used + 1)) {
                    *clear &= scores[used - 1] - scores[used] > CLEAR * scores[0].abs();
                }
            }
            Stage::OutputMix { hidden, .. } => expected.hidden = hidden.to_vec(),
            _ => {}
        }
        Ok(())
    }).unwrap();
    expected
}

/// The scalar reference takes some minutes in a release build and far longer without.
#[test]
#[ignore = "needs a release build"]
fn a_long_text_gives_the_choices_and_the_rows_of_the_reference() {
    // A rounded row goes through four blocks and the final mix.
    const LIMIT: f64 = 3e-2;
    let text = text(3000);
    let small = Small::new(&text);
    let expected = reference(&small, &text);
    let mut engine = engine(&Device::open().unwrap(), &small, Settings::default());
    let mut session = engine.session().unwrap();
    let mut found = Vec::new();
    // Blocks that the reference leaves out, those of them that the engine leaves out,
    // and as many as a choice of the latest blocks would.
    let (mut left, mut same, mut latest) = (0, 0, 0);
    for tokens in text.chunks(ROWS) {
        let first = session.tokens() as usize;
        engine.verify(&mut session, tokens, &chain(tokens.len())).unwrap();
        for row in 0..tokens.len() {
            found.extend(engine.hidden_after(row));
            let Some(chosen) = engine.chosen(&session, row) else { continue };
            let complete = (first + row + 1) / 4;
            assert_eq!(chosen.len(), complete.min(512));
            let selected = &expected.selected[first + row];
            for block in (0..complete).filter(|block| selected.binary_search(&(4 * block)).is_err()) {
                left += 1;
                same += usize::from(chosen.binary_search(&(block as u16)).is_err());
                latest += usize::from(block < complete - 512);
            }
        }
        keep(&engine, &mut session, &(0..tokens.len()).collect::<Vec<_>>());
    }
    let share = |count: usize| count as f64 / left as f64;
    println!("The reference leaves out {left} blocks, the engine {:.4} of them, the latest 512 {:.4}", share(same), share(latest));
    assert!(left > 0 && share(same) > SAME && share(latest) < SAME);

    let rows: Vec<_> = (0..text.len()).filter(|&row| expected.clear[row]).collect();
    println!("{} of {} rows are clear", rows.len(), text.len());
    assert!(rows.len() > text.len() / 3);
    let of = |all: &[f32]| rows.iter().flat_map(|row| &all[row * WIDTH..][..WIDTH]).copied().collect::<Vec<_>>();
    let mut report = Report::default();
    report.compare_rounded("rows of the head", LIMIT, &of(&expected.hidden), &of(&found));
    println!("{report}");
    assert!(report.passed(), "{report}");
}
