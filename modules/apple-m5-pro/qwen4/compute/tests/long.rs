//! Texts past 2,051 tokens on the small made model, and the memory that they take
//! from its experts.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::engine::{Engine, Form, Session, Settings};
use lwie_qwen4_metal::expert_step::{Mechanism, Options};
use lwie_qwen4_metal::expert_store::CHUNK;
use lwie_qwen4_metal::memory::{extent_bytes, Limits, Parts, Plan, EXPERT_BYTES};
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::reference::{KeyValues, Stage};
use lwie_qwen4_metal::routing::USED;
use small::{engine, Small, BLOCKS, SLOTS};

const WIDTH: usize = 2048;
const ROWS: usize = 16;
/// Slots that the plan of these tests has beside one extent of keys and values.
const MOST: usize = SLOTS + 2 * CHUNK;

fn text(count: usize) -> Vec<u32> {
    (0..count as u32)
        .map(|index| index.wrapping_mul(2_654_435_761) >> 20)
        .collect()
}

fn chain(rows: usize) -> Vec<Option<usize>> {
    (0..rows).map(|row| row.checked_sub(1)).collect()
}

/// Reads tokens in chains of up to 16, and gives the rows that the head read.
fn read(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> Vec<f32> {
    let mut hidden = Vec::with_capacity(tokens.len() * WIDTH);
    for tokens in tokens.chunks(ROWS) {
        engine
            .verify(session, tokens, &chain(tokens.len()))
            .unwrap();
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
    let parts = Parts {
        dense: 0,
        draft: 0,
        state: 0,
        ngram_cache: 0,
        head: 0,
        choice: 0,
        process: 0,
    };
    let ceiling = MOST as u64 * EXPERT_BYTES + extent_bytes();
    Plan::new(
        Limits {
            ceiling,
            image_reserve: 0,
            context: 8192,
            most_slots: MOST as u64,
            ..Limits::default()
        },
        parts,
    )
    .unwrap()
}

/// One test, because the model takes a while to write.
#[test]
fn a_long_text_chooses_its_blocks_and_takes_memory_from_the_experts() {
    let text = text(4112);
    let small = Small::new(&text);
    let device = Device::open().unwrap();

    // Without the matrix units, a wrong guess beside a path does not change a bit of
    // it. The first trees reach the 513th and the 514th block. The others go on in the
    // second extent, where the commit moves the last rows of a path with a gap.
    let mut exact = engine(
        &device,
        &small,
        Settings {
            registers: true,
            ..Settings::default()
        },
    );
    // More rows make a pass write the state sooner, so here every pass writes it.
    exact.form.patience = 0;
    for before in [2050, 4093] {
        a_tree_gives_what_its_path_gives(&mut exact, &text, before, 6, 0.0);
        // The recurrent step adds the rows in the order of their places, so a gap
        // changes the last bits, and a rounding after them makes that larger.
        a_tree_gives_what_its_path_gives(&mut exact, &text, before, 2, LIMIT);
    }
    // In the matrix units a short attention has more dispatches than one over a choice,
    // so the count holds for one form of both.
    a_choice_adds_four_dispatches_and_one_wait(&mut exact, &text);
    drop(exact);

    let mut engine = engine(&device, &small, Settings::default());
    let mut session = engine.session().unwrap();
    let expected = read(&mut engine, &mut session, &text);
    drop(session);
    assert_eq!(
        engine.slots(),
        SLOTS,
        "without a plan the store keeps its size"
    );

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

/// Compares a path of six rows alone with the same path in a tree, whose wrong guess
/// has the place `wrong`, and then the steps after both.
fn a_tree_gives_what_its_path_gives(
    engine: &mut Engine,
    text: &[u32],
    before: usize,
    wrong: usize,
    limit: f64,
) {
    const PATH: usize = 6;
    let path = &text[before..before + PATH];
    let mut tokens = path.to_vec();
    tokens.insert(wrong, 5);
    let kept: Vec<_> = (0..=PATH).filter(|&row| row != wrong).collect();
    let mut parents: Vec<_> = (0..=PATH)
        .map(|row| kept.iter().copied().rfind(|&other| other < row))
        .collect();
    // The wrong guess stands beside the second row.
    parents[wrong] = Some(0);

    let mut read_path = |tokens: &[u32], parents: &[Option<usize>], kept: &[usize]| {
        let mut session = engine.session().unwrap();
        read(engine, &mut session, &text[..before]);
        engine.verify(&mut session, tokens, parents).unwrap();
        let mut rows: Vec<_> = kept.iter().map(|&row| engine.hidden_after(row)).collect();
        keep(engine, &mut session, kept);
        for &token in &text[..8] {
            engine.step(&mut session, token).unwrap();
            rows.push(engine.hidden());
        }
        (rows, session.stored(0).unwrap())
    };
    let (expected, alone) = read_path(path, &chain(PATH), &[0, 1, 2, 3, 4, 5]);
    let (found, left) = read_path(&tokens, &parents, &kept);
    let mut report = Report::default();
    for (row, (expected, found)) in expected.iter().zip(&found).enumerate() {
        report.compare_rounded(
            format!("token {} after {before}", row + 1),
            limit,
            expected,
            found,
        );
    }
    for (part, expected, left) in [
        ("keys", alone.keys, left.keys),
        ("values", alone.values, left.values),
        ("block keys", alone.block_keys, left.block_keys),
    ] {
        report.compare_rounded(format!("{part} after {before}"), limit, &expected, &left);
    }
    assert!(report.passed(), "{report}");
}

fn a_choice_adds_four_dispatches_and_one_wait(engine: &mut Engine, text: &[u32]) {
    engine.form = Form::default();
    let mut session = engine.session().unwrap();
    read(engine, &mut session, &text[..2050]);
    // The commands of a step together, because the first one can hold a block alone.
    let [short, long] = [0, 1].map(|_| {
        let times = engine.step(&mut session, 5).unwrap().times;
        times.iter().fold((0, 0), |sums, one| {
            (sums.0 + one.dispatches, sums.1 + one.barriers)
        })
    });
    if engine.experts().mechanism() == Mechanism::Spin {
        // The product of the index queries, the scores of the stored blocks and of the
        // one that this step completes, and the selection.
        assert_eq!((long.0 - short.0, long.1 - short.1), (4, 1));
    }
}

/// For rows of the head: a rounded row goes through four blocks and the final mix.
const LIMIT: f64 = 3e-2;
/// The least share of the blocks that the reference leaves out which the engine leaves
/// out too. Rounded rows can swap blocks with close scores.
const SAME: f64 = 0.9;
const EXPERTS: usize = 256;

/// The best experts of a row of scores, from the best on.
fn best(scores: &[f32]) -> Vec<u32> {
    let mut order: Vec<_> = (0..EXPERTS as u32).collect();
    order.sort_by(|&one, &other| {
        scores[other as usize]
            .total_cmp(&scores[one as usize])
            .then(one.cmp(&other))
    });
    order.truncate(USED);
    order
}

/// What the reference gives for each token of a text.
struct Expected {
    hidden: Vec<f32>,
    /// The positions that the attention block reads.
    selected: Vec<Vec<usize>>,
    /// For each block the router's scores of every expert.
    routed: Vec<Vec<f32>>,
}

/// Runs the reference with the experts of the engine. Rounding can swap two experts with
/// close scores, which changes the rows of the later tokens too, by far more than itself.
fn reference(small: &Small, text: &[u32], used: &[Vec<u32>]) -> Expected {
    let reference = small.reference();
    let (mut selected, mut routed) = (Vec::new(), Vec::new());
    let see = |stage: Stage<'_>| {
        match stage {
            Stage::MixerMix { block, mixed, .. } => {
                if let Some(attention) =
                    reference.attention(block, &mixed.output, KeyValues::Int8Bf16)?
                {
                    selected = attention.selected;
                }
            }
            Stage::ExpertMix { block, mixed, .. } => {
                let (order, sorted) = reference.best_experts(block, &mixed.output, EXPERTS)?;
                let mut scores = vec![0.0; sorted.len()];
                for (at, (expert, score)) in order.iter().zip(&sorted).enumerate() {
                    scores[at / EXPERTS * EXPERTS + *expert as usize] = *score;
                }
                routed.push(scores);
            }
            _ => {}
        }
        Ok(())
    };
    let run = reference
        .run_through(text, KeyValues::Int8Bf16, &[], used, see)
        .unwrap();
    Expected {
        hidden: run.hidden,
        selected,
        routed,
    }
}

/// The scalar reference takes some minutes in a release build and far longer without.
#[test]
#[ignore = "needs a release build"]
fn a_long_text_gives_the_choices_and_the_rows_of_the_reference() {
    let text = text(3000);
    let small = Small::new(&text);
    // The routes of every block stay readable after a pass.
    let experts = Options {
        scratches: BLOCKS,
        ..Options::default()
    };
    let mut engine = engine(
        &Device::open().unwrap(),
        &small,
        Settings {
            experts,
            ..Settings::default()
        },
    );
    let mut session = engine.session().unwrap();
    let (mut found, mut choices) = (Vec::new(), Vec::new());
    let (mut used, mut routed) = (vec![Vec::new(); BLOCKS], vec![Vec::new(); BLOCKS]);
    for tokens in text.chunks(ROWS) {
        engine
            .verify(&mut session, tokens, &chain(tokens.len()))
            .unwrap();
        for (block, (used, routed)) in used.iter_mut().zip(&mut routed).enumerate() {
            // SAFETY: the pass has ended.
            let (chosen, scores) = unsafe {
                (
                    engine.experts().routes(block, tokens.len()).0,
                    engine.experts().scores(block, tokens.len()),
                )
            };
            // Whatever the rounding did to the scores, the choice is exact.
            assert!(chosen
                .chunks(USED)
                .zip(scores.chunks(EXPERTS))
                .all(|(chosen, scores)| best(scores) == chosen));
            used.extend(chosen);
            routed.extend(scores);
        }
        for row in 0..tokens.len() {
            found.extend(engine.hidden_after(row));
            choices.push(engine.chosen(&session, row));
        }
        keep(
            &engine,
            &mut session,
            &(0..tokens.len()).collect::<Vec<_>>(),
        );
    }

    let expected = reference(&small, &text, &used);
    // Blocks that the reference leaves out, those of them that the engine leaves out,
    // and as many as a choice of the latest blocks would.
    let (mut left, mut same, mut latest) = (0, 0, 0);
    for (row, (chosen, selected)) in choices.iter().zip(&expected.selected).enumerate() {
        let Some(chosen) = chosen else { continue };
        let complete = (row + 1) / 4;
        assert_eq!(chosen.len(), complete.min(512));
        for block in (0..complete).filter(|block| selected.binary_search(&(4 * block)).is_err()) {
            left += 1;
            same += usize::from(chosen.binary_search(&(block as u16)).is_err());
            latest += usize::from(block < complete - 512);
        }
    }
    let share = |count: usize| count as f64 / left as f64;
    println!(
        "The reference leaves out {left} blocks, the engine {:.4} of them, the latest 512 {:.4}",
        share(same),
        share(latest)
    );
    let compare = |routed: &[Vec<f32>], hidden: &[f32]| {
        let mut report = Report::default();
        for (block, (expected, found)) in expected.routed.iter().zip(routed).enumerate() {
            report.compare_tokens(
                format!("scores of the experts in block {block}"),
                LIMIT,
                EXPERTS,
                expected,
                found,
            );
        }
        report.compare_tokens("rows of the head", LIMIT, WIDTH, &expected.hidden, hidden);
        report
    };
    let report = compare(&routed, &found);
    println!("{report}");
    assert!(left > 0 && share(same) > SAME && share(latest) < SAME);
    assert!(report.passed(), "{report}");

    // One token with the values of the token before it does not pass.
    let row = text.len() - 1;
    let mut other = routed.clone();
    other[BLOCKS - 1].copy_within((row - 1) * EXPERTS..row * EXPERTS, row * EXPERTS);
    assert!(!compare(&other, &found).passed());
    let mut other = found.clone();
    other.copy_within((row - 1) * WIDTH..row * WIDTH, row * WIDTH);
    assert!(!compare(&routed, &other).passed());
}
