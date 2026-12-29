//! A prompt read in chunks against the scalar reference and against plain steps,
//! on a small made model. The pass needs the matrix units of the M5.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::check::{difference, Report};
use lwie_qwen4_metal::engine::{Engine, Form, Prompt, Session, Settings};
use lwie_qwen4_metal::expert_store::CHUNK;
use lwie_qwen4_metal::memory::{extent_bytes, Limits, Parts, Plan, EXPERT_BYTES};
use lwie_qwen4_metal::metal::{Device, HARDWARE};
use lwie_qwen4_metal::prompt::{product, Cut, ExpertForm, Few, Forms, Guess, Options, Probe};
use lwie_qwen4_metal::reference::{KeyValues, Reference, Run, Stage};
use lwie_qwen4_metal::routing::{EXPERTS, USED};
use small::{
    engine, lending, streaming, streaming_some, Small, BLOCKS, CAPTURES, SLOTS, VOCABULARY,
};
use std::fs::OpenOptions;

const WIDTH: usize = 2048;
/// Tokens before the ones that both routes then read in steps.
const PROMPT: usize = 150;
const STEPS: usize = 4;
/// Twice that of the plain step, because every product rounds its rows to BF16.
const LIMIT: f64 = 2e-2;
/// How far what one mixer gives may be from the reference over the same rows. In the
/// emulation the usual forms give up to 3.0e-3, and `state_rounded` up to 3.8e-3.
const MIXER_LIMIT: f64 = 6e-3;
/// Between the last expert of a row and the one after it, over the best score. The
/// rounding of a chunk has swapped two experts that were 0.019 apart.
const MARGIN: f32 = 0.02;
/// Chunks of 64 rows in groups of two, so a prompt has three and two groups.
const OPTIONS: Options = Options {
    width: 64,
    group: 2,
    products: product::Selection::ByMatrix,
    rooms: 2,
    room: 32,
    ahead_from: 100,
    probe: Probe::NONE,
    lead: 0,
    rows_first: false,
    rows_early: false,
    row_readers: 0,
    borrow: false,
    inside: false,
    grow_later: false,
    window: 100,
    prime: 0,
    hand_over: true,
    answer: true,
    experts: ExpertForm::COPIED,
    apart: false,
    forms: Forms::BEST,
    checks: false,
    mixes: product::Staged::BEST,
    few: Few::NONE,
    guess: Guess::NONE,
};

fn text() -> Vec<u32> {
    // Some n-grams come twice.
    (0..(PROMPT + STEPS) as u32)
        .map(|i| {
            if i % 5 == 0 {
                11
            } else {
                i * i * 37 % VOCABULARY
            }
        })
        .collect()
}

/// What a route leaves: the rows of the head from the prompt's end on, the captured
/// rows of the last 16 tokens, and the recurrent state.
struct Left {
    hidden: Vec<f32>,
    captures: Vec<f32>,
    state: Vec<f32>,
}

fn go_on(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> Left {
    let mut hidden = Vec::new();
    for &token in tokens {
        engine.step(session, token).unwrap();
        hidden.extend(engine.hidden());
    }
    engine.settle(session).unwrap();
    // SAFETY: the steps have ended.
    let captures = unsafe {
        session
            .captures()
            .read::<f32>(0, 16 * CAPTURES.len() * WIDTH)
    };
    Left {
        hidden,
        captures,
        state: (0..3).flat_map(|index| session.state(index)).collect(),
    }
}

/// Compares two routes. The state holds what every token added, also those with
/// other experts, so it has no limit for one value.
fn compare(name: &str, expected: &Left, found: &Left, clear: &[bool], report: &mut Report) {
    let clear = &clear[PROMPT..];
    let rows = |left: &Left| marked(&left.hidden, clear);
    report.compare_rounded(name, LIMIT, &rows(expected), &rows(found));
    let state = difference(&expected.state, &found.state).mean;
    assert!(state <= LIMIT, "{name}: the state differs by {state:.1e}");
}

/// The tokens that choose their experts by a clear margin in every block. For the
/// others the rounding of the stages before can choose, on any route.
fn clear(reference: &Reference<'_>, tokens: &[u32]) -> Vec<bool> {
    let mut clear = vec![true; tokens.len()];
    reference
        .walk(tokens, KeyValues::Int8, |stage| {
            if let Stage::Experts { block, input, .. } = stage {
                let scores = reference.best_experts(block, input, 9)?.1;
                for (clear, scores) in clear.iter_mut().zip(scores.as_chunks::<9>().0) {
                    *clear &= scores[7] - scores[8] > MARGIN * scores[0];
                }
            }
            Ok(())
        })
        .unwrap();
    clear
}

/// The rows of the marked tokens.
fn marked(rows: &[f32], marks: &[bool]) -> Vec<f32> {
    let width = rows.len() / marks.len();
    rows.chunks(width)
        .zip(marks)
        .filter(|(_, mark)| **mark)
        .flat_map(|(row, _)| row)
        .copied()
        .collect()
}

/// The marks of the last `held` of `tokens` tokens, where `Session::captures` has them.
fn held(clear: &[bool], tokens: usize, held: usize) -> Vec<bool> {
    let mut marks = vec![false; held];
    (tokens - held..tokens).for_each(|position| marks[position % held] = clear[position]);
    marks
}

/// The rows of the reference where `Session::captures` has them after the text.
fn captured(run: &Run, tokens: usize, held: usize) -> Vec<f32> {
    let mut rows = vec![0.0; held * CAPTURES.len() * WIDTH];
    for position in tokens.saturating_sub(held)..tokens {
        for (capture, all) in run.captures.iter().enumerate() {
            let place = position % held * CAPTURES.len() + capture;
            rows[place * WIDTH..][..WIDTH].copy_from_slice(&all[position * WIDTH..][..WIDTH]);
        }
    }
    rows
}

/// One SIMD group for gate and up, and outputs in BF16.
const ROUNDED: ExpertForm = ExpertForm {
    cut: Cut::Both,
    sets: 4,
    step: 32,
    rounded: true,
    ..ExpertForm::PAIR
};

/// One test, because the model takes a while to write.
#[test]
fn a_prompt_leaves_what_plain_steps_leave() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let reference = small.reference();
    let run = reference.run(&text, KeyValues::Int8, &CAPTURES).unwrap();
    let clear = clear(&reference, &text);
    let count = clear.iter().filter(|&&clear| clear).count();
    println!("{count} of {} tokens choose by a clear margin", text.len());
    assert!(count * 5 >= text.len() && clear[PROMPT..].contains(&true));
    let mut report = Report::default();

    // Nothing is in the store, so every expert that a row uses goes through a room.
    let mut own = engine(&device, &small, Settings::default());
    let mut scored = (Vec::new(), Vec::new());
    let mut session = own.session().unwrap();
    let read = own
        .score_prompt(
            &mut session,
            &text[..PROMPT],
            &OPTIONS,
            30,
            &mut |row, hidden, scores| {
                assert_eq!(scored.0.len(), (row - 30) * WIDTH);
                scored.0.extend_from_slice(hidden);
                scored.1.extend_from_slice(scores);
            },
        )
        .unwrap();
    println!("{read:?}");
    assert_eq!(
        (read.tokens, read.chunks, session.tokens() as usize),
        (PROMPT, 3, PROMPT)
    );
    assert_eq!(own.counters().read, 0);
    let marks = &clear[30..PROMPT];
    let expected = marked(&run.hidden[30 * WIDTH..PROMPT * WIDTH], marks);
    report.compare_rounded("scored rows", LIMIT, &expected, &marked(&scored.0, marks));
    report.compare_rounded(
        "scores",
        LIMIT,
        &reference.logits(&expected).unwrap(),
        &marked(&scored.1, marks),
    );
    // SAFETY: the prompt has ended.
    let window = unsafe {
        read.window
            .unwrap()
            .read::<f32>(0, 100 * CAPTURES.len() * WIDTH)
    };
    let marks = held(&clear, PROMPT, 100);
    report.compare_rounded(
        "window of the draft",
        LIMIT,
        &marked(&captured(&run, PROMPT, 100), &marks),
        &marked(&window, &marks),
    );

    let after = go_on(&mut own, &mut session, &text[PROMPT..]);
    let marks = &clear[PROMPT..];
    report.compare_rounded(
        "rows after the prompt",
        LIMIT,
        &marked(&run.hidden[PROMPT * WIDTH..], marks),
        &marked(&after.hidden, marks),
    );
    let marks = held(&clear, text.len(), 16);
    let expected = marked(&captured(&run, text.len(), 16), &marks);
    report.compare_rounded(
        "captured rows after it",
        LIMIT,
        &expected,
        &marked(&after.captures, &marks),
    );

    let mut session = own.session().unwrap();
    go_on(&mut own, &mut session, &text[..PROMPT]);
    let steps = go_on(&mut own, &mut session, &text[PROMPT..]);
    compare("after plain steps", &steps, &after, &clear, &mut report);

    println!("{report}");
    // The steps bring some of the experts into the store, a prompt starts inside a text, and a chunk is short.
    let mut own = engine(&device, &small, Settings::default());
    for (name, first, options) in [
        ("after three steps", 3, OPTIONS),
        (
            "after one step",
            1,
            Options {
                products: product::Selection::One(product::Form::Sets(1)),
                group: 1,
                prime: 4,
                experts: ExpertForm::PAIR,
                ..OPTIONS
            },
        ),
        (
            "experts of a whole group",
            2,
            Options {
                forms: Forms::GROUPED,
                experts: ROUNDED,
                ..OPTIONS
            },
        ),
        (
            "experts added once",
            2,
            Options {
                forms: Forms::GROUPED | Forms::ONE_SUM,
                experts: ROUNDED,
                ..OPTIONS
            },
        ),
        (
            "experts of one chunk added once",
            0,
            Options {
                width: 192,
                group: 1,
                forms: Forms::ONE_SUM,
                experts: ROUNDED,
                ..OPTIONS
            },
        ),
        (
            "whole group, read by routes",
            2,
            Options {
                forms: Forms::GROUPED,
                ahead_from: 1000,
                experts: ExpertForm::PAIR,
                ..OPTIONS
            },
        ),
        (
            "one chunk, read by routes",
            0,
            Options {
                width: 192,
                ahead_from: 1000,
                products: product::Selection::One(product::Form::Sets(2)),
                apart: true,
                experts: ROUNDED,
                ..OPTIONS
            },
        ),
        (
            "products of held weights",
            3,
            Options {
                products: product::Selection::One(product::Form::Held(product::Held {
                    inputs: 64,
                    once: true,
                    ..product::Held::new(3)
                })),
                ..OPTIONS
            },
        ),
        (
            "staged products of small batches",
            0,
            Options {
                products: product::Selection::One(product::Form::Staged(product::Staged {
                    batch: 32,
                    gather: true,
                    ..product::Staged::new(48)
                })),
                ..OPTIONS
            },
        ),
        (
            "joined mixes",
            3,
            Options {
                width: 192,
                forms: Forms::MIXES,
                ..OPTIONS
            },
        ),
        (
            "streams stored once",
            0,
            Options {
                width: 192,
                forms: Forms::MIXES | Forms::MIX_ONCE,
                ..OPTIONS
            },
        ),
        // 128 rows end with a tile that takes 16 rows again, and 20 with one that most rows miss.
        (
            "mixes whose tiles do not fit the rows",
            0,
            Options {
                width: 128,
                forms: Forms::MIXES | Forms::MIX_ONCE,
                ..OPTIONS
            },
        ),
        (
            "joined mixes of 32 rows",
            1,
            Options {
                width: 192,
                forms: Forms::MIXES | Forms::MIX_ONCE,
                mixes: product::Staged {
                    gather: true,
                    ..product::Staged::new(32)
                },
                ..OPTIONS
            },
        ),
        (
            "ahead after one block",
            0,
            Options {
                width: 192,
                ahead_from: 1000,
                probe: Probe {
                    blocks: 1,
                    waited: 1_000_000_000,
                    ahead: 0,
                    ..Probe::BEST
                },
                room: 4,
                ..OPTIONS
            },
        ),
        (
            "weights of the streams from the norm",
            1,
            Options {
                width: 192,
                forms: Forms::MIXES | Forms::MIX_ONCE | Forms::MIX_INJECT,
                ..OPTIONS
            },
        ),
        (
            "the same in four parts",
            0,
            Options {
                mixes: product::Staged {
                    parts: 4,
                    ..product::Staged::BEST
                },
                forms: Forms::BEST,
                ..OPTIONS
            },
        ),
        (
            "small rooms",
            0,
            Options {
                width: 192,
                ahead_from: 1000,
                room: 4,
                ..OPTIONS
            },
        ),
        (
            "mixes in four parts",
            0,
            Options {
                mixes: product::Staged {
                    parts: 4,
                    ..product::Staged::BEST
                },
                forms: Forms::BEST,
                ..OPTIONS
            },
        ),
        (
            "the form of few tokens",
            0,
            Options {
                few: Few {
                    tokens: usize::MAX,
                    ..Few::BEST
                },
                forms: Forms::BEST,
                ..OPTIONS
            },
        ),
    ] {
        let mut session = own.session().unwrap();
        for &token in &text[..first] {
            own.step(&mut session, token).unwrap();
        }
        // Two prompts, one after another, and the second has two rows.
        let read = [first..PROMPT - 2, PROMPT - 2..PROMPT]
            .map(|part| own.prompt(&mut session, &text[part], &options).unwrap());
        // Four tokens use some experts that no step has brought, and the store then has them.
        assert_eq!(read[0].primed > 0, options.prime > 0);
        // The first block lacks enough experts for the two others that the prompt routes.
        assert!(
            options.probe.blocks == 0 || read[0].ahead == 2,
            "{} blocks",
            read[0].ahead
        );
        let found = go_on(&mut own, &mut session, &text[PROMPT..]);
        compare(name, &steps, &found, &clear, &mut report);
    }
    println!("{report}");
    assert!(report.passed(), "{report}");

    own.form = Form {
        patience: 0,
        ..own.form
    };
    let mut session = own.session().unwrap();
    assert!(own.prompt(&mut session, &[], &OPTIONS).is_err());
    assert!(own.prompt(&mut session, &[VOCABULARY], &OPTIONS).is_err());
    assert!(own
        .prompt(
            &mut session,
            &text,
            &Options {
                width: 100,
                ..OPTIONS
            }
        )
        .is_err());
    // The store has the fewest slots, so it can lend none, and the session is as before.
    assert!(own
        .prompt(
            &mut session,
            &text,
            &Options {
                borrow: true,
                ..OPTIONS
            }
        )
        .is_err());
    assert_eq!((session.tokens(), own.slots()), (0, SLOTS));
    own.prompt(&mut session, &text[..PROMPT], &OPTIONS).unwrap();

    // The experts of the third block go from the file.
    let mut own = engine(&device, &small, Settings::default());
    let gate = small.trunk().layers[2].experts.gate;
    OpenOptions::new()
        .write(true)
        .open(&small.directory.parts[gate.part].path)
        .unwrap()
        .set_len(gate.offset)
        .unwrap();
    for options in [
        Options {
            prime: 12,
            ..OPTIONS
        },
        Options {
            prime: 12,
            ahead_from: 1000,
            ..OPTIONS
        },
    ] {
        let mut session = own.session().unwrap();
        println!(
            "{}",
            own.prompt(&mut session, &text[..PROMPT], &options)
                .unwrap_err()
        );
        assert!(own.step(&mut session, text[0]).is_err());
        assert_eq!(own.slots(), SLOTS);
    }
}

/// The same prompt has to give the same reply, whatever ran before it.
#[test]
fn no_bit_depends_on_the_store_or_on_the_time_of_a_read() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    let rows = |engine: &mut Engine, options: Options| {
        let mut session = engine.session().unwrap();
        let window = engine
            .prompt(&mut session, &text[..PROMPT], &options)
            .unwrap()
            .window
            .unwrap();
        // SAFETY: the prompt has ended.
        unsafe { window.read::<u32>(0, 100 * CAPTURES.len() * WIDTH) }
    };
    let forms = [
        ("groups of two chunks", OPTIONS),
        (
            "one chunk",
            Options {
                width: 192,
                ..OPTIONS
            },
        ),
    ];
    let empty = forms.map(|(_, options)| rows(&mut own, options));
    assert_eq!(own.counters().read, 0);
    // These forms of the experts take their rows and sums in the same order.
    let first = rows(
        &mut own,
        Options {
            forms: Forms::NONE,
            ..OPTIONS
        },
    );
    for (forms, experts) in [
        (Forms::NONE, ExpertForm::PAIR),
        (Forms::GROUPED, ExpertForm::COPIED),
        (
            Forms::GROUPED,
            ExpertForm {
                sets: 8,
                ..ExpertForm::PAIR
            },
        ),
    ] {
        let found = rows(
            &mut own,
            Options {
                forms,
                experts,
                ..OPTIONS
            },
        );
        assert!(found == first, "{forms:?} and {experts:?} give other bits");
    }
    // The steps bring some of the experts into the store.
    for steps in [0, 3] {
        let mut session = own.session().unwrap();
        for &token in &text[..steps] {
            own.step(&mut session, token).unwrap();
        }
        for ((name, options), empty) in forms.iter().zip(&empty) {
            for ahead_from in [100, 1000] {
                let found = rows(
                    &mut own,
                    Options {
                        ahead_from,
                        ..*options
                    },
                );
                let changed = empty
                    .iter()
                    .zip(&found)
                    .filter(|(empty, found)| empty != found)
                    .count();
                println!("{name}, ahead from {ahead_from} rows, after {steps} steps: {changed} of {} values changed", found.len());
                assert_eq!(changed, 0);
            }
        }
    }
}

/// Experts that were read before their block chose them give the bits of those read after,
/// whether the guesses were right or not.
#[test]
fn no_bit_depends_on_a_guess() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let wait = Options {
        ahead_from: usize::MAX,
        few: Few {
            tokens: usize::MAX,
            room: 12,
            parts: 1,
        },
        ..OPTIONS
    };
    let run = |engine: &mut Engine, options: Options, tokens: usize| {
        let mut session = engine.session().unwrap();
        let read = engine
            .prompt(&mut session, &text[..tokens], &options)
            .unwrap();
        // SAFETY: the prompt has ended.
        let rows = unsafe {
            read.window
                .as_ref()
                .unwrap()
                .read::<u32>(0, 100.min(tokens) * CAPTURES.len() * WIDTH)
        };
        (rows, read)
    };
    // The store stays empty, because a prompt keeps no expert in it.
    let mut own = engine(&device, &small, Settings::default());
    let expected = [2, 5, 24, 64, PROMPT].map(|tokens| (tokens, run(&mut own, wait, tokens).0));
    for most in [1, 5, 12] {
        let (mut guesses, mut guessed) = (0, 0);
        for (tokens, expected) in &expected {
            let (rows, read) = run(
                &mut own,
                Options {
                    guess: Guess {
                        most,
                        lacked: 0,
                        tokens: usize::MAX,
                    },
                    ..wait
                },
                *tokens,
            );
            assert!(
                rows == *expected,
                "{most} at most, {tokens} tokens: other bits"
            );
            assert!(read.guessed <= read.guesses && read.guesses <= read.reads);
            (guesses, guessed) = (guesses + read.guesses, guessed + read.guessed);
        }
        println!("{most} at most: {guessed} of {guesses} guesses were right");
        assert!(
            guessed > 0 && (guessed < guesses || most < 12),
            "a wrong guess has to run too"
        );
    }
    assert_eq!(run(&mut own, wait, PROMPT).1.guesses, 0);

    // A pass that begins to read everything ahead, and stops that after a block or two or does not.
    for (blocks, turn) in [(1, true), (2, true), (1, false)] {
        for room in [2, 32] {
            let probe = Probe {
                blocks,
                ahead: if turn { 1_000_000_000 } else { 0 },
                turn: 0,
                ..Probe::BEST
            };
            let ahead = Options {
                width: 192,
                ahead_from: 1,
                probe,
                guess: Guess {
                    most: 5,
                    lacked: 0,
                    tokens: usize::MAX,
                },
                room,
                few: Few {
                    room: 3,
                    ..Few::NONE
                },
                ..OPTIONS
            };
            let whole = run(&mut own, Options { width: 192, ..wait }, PROMPT).0;
            let (rows, read) = run(&mut own, ahead, PROMPT);
            println!(
                "room {room}, {blocks} blocks: {} blocks read ahead, {} of {} guesses right",
                read.ahead, read.guessed, read.guesses
            );
            assert!(rows == whole, "other bits");
            // Blocks whose reads have begun by then stay ahead.
            assert!(if turn {
                (blocks..BLOCKS).contains(&read.ahead)
            } else {
                read.ahead == BLOCKS - 1 && read.guesses == 0
            });
            // The reads of the later blocks are asked for after the first one, too late to decide by it alone.
            let (rows, read) = run(
                &mut own,
                Options {
                    rows_first: true,
                    ..ahead
                },
                PROMPT,
            );
            assert!(rows == whole, "other bits with the n-gram rows first");
            assert!(blocks > 1 || read.ahead == BLOCKS - 1 && read.guesses == 0);
        }
    }
}

/// The recurrent state or the attention of each block alone: the reference starts from
/// the rows that the kernels read, so no rounding goes from one block into the next.
/// Chunks of 64 rows hand the state on.
#[test]
fn each_mixer_alone_agrees() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let reference = small.reference();
    let mut own = engine(&device, &small, Settings::default());
    own.trace_mixers(text.len()).unwrap();
    let mut report = Report::default();
    for (name, forms) in [
        ("usual", Forms::BEST),
        ("state_blocks", Forms::BEST | Forms::STATE_BLOCKS),
        ("state_rounded", Forms::BEST | Forms::STATE_ROUNDED),
        ("state_sums", Forms::BEST - Forms::STATE_JOINED),
    ] {
        let mut session = own.session().unwrap();
        own.score_prompt(
            &mut session,
            &text,
            &Options { forms, ..OPTIONS },
            0,
            &mut |_, _, _| {},
        )
        .unwrap();
        for block in 0..BLOCKS {
            let [input, output] = own.mixer_rows(block, text.len());
            let expected = reference.mixer(block, &input, KeyValues::Int8).unwrap();
            report.compare_rounded(
                format!("{name}, block {block}"),
                MIXER_LIMIT,
                &expected,
                &output,
            );
        }
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}

/// The other sort, the other layouts of the recurrent state and the
/// experts over a whole group change no bit. The other experts and routers and the state in
/// blocks of rows sum in another order. That can swap two experts with nearly the same score,
/// which changes the later rows too, so the reference takes the experts of each form.
/// Each of these has to be one of its best too, but for a near tie.
#[test]
fn every_form_of_the_kernels_gives_the_same_rows() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let reference = small.reference();
    let mut own = engine(&device, &small, Settings::default());
    let mut rows = |forms: Forms| {
        let mut session = own.session().unwrap();
        let options = Options {
            width: 128,
            forms,
            checks: true,
            ..OPTIONS
        };
        let mut found = Vec::new();
        let read = own
            .score_prompt(&mut session, &text, &options, 0, &mut |_, hidden, _| {
                found.extend_from_slice(hidden)
            })
            .unwrap();
        println!(
            "{forms:?}: {} of {} rows have other experts than sums in f64",
            read.strays, read.checked
        );
        assert!(read.checked > 0 && read.strays <= 1);
        (found, read.chosen)
    };
    let mut report = Report::default();
    let mut compare = |forms: Forms, (found, chosen): &(Vec<f32>, Vec<Vec<u32>>)| {
        // How far under the best score of its row a taken expert lies below one left out.
        let mut furthest = 0.0_f32;
        let see = |stage: Stage<'_>| {
            let Stage::Experts { block, input, .. } = stage else {
                return Ok(());
            };
            let (order, scores) = reference.best_experts(block, input, EXPERTS)?;
            let rows = order.chunks(EXPERTS).zip(scores.chunks(EXPERTS));
            for ((order, scores), taken) in rows.zip(chosen[block].as_chunks::<USED>().0) {
                assert!(
                    order.iter().filter(|expert| taken.contains(expert)).count() == USED,
                    "a row takes an expert twice"
                );
                let lowest = order
                    .iter()
                    .rposition(|expert| taken.contains(expert))
                    .unwrap();
                furthest = furthest.max((scores[USED - 1] - scores[lowest]) / scores[0].abs());
            }
            Ok(())
        };
        let expected = reference
            .run_through(&text, KeyValues::Int8, &[], chosen, see)
            .unwrap();
        println!(
            "{forms:?}: a taken expert is at most {furthest:.4} of the best score below the eighth"
        );
        assert!(
            furthest <= MARGIN,
            "{forms:?} takes experts that are not among the best"
        );
        report.compare_rounded(format!("{forms:?}"), LIMIT, &expected.hidden, found);
    };
    let first = rows(Forms::NONE);
    compare(Forms::NONE, &first);
    let bits = |rows: &[f32]| rows.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    for forms in [
        Forms::SORT,
        Forms::GROUPED,
        Forms::GROUPED | Forms::ONE_SUM,
        Forms::STATE_SUMS,
        Forms::STATE_PAIRS,
        Forms::GROUPED | Forms::SORT | Forms::STATE_SUMS,
    ] {
        assert!(bits(&rows(forms).0) == bits(&first.0), "{forms:?}");
    }
    let routers = [
        Forms::ROUTER,
        Forms::ROUTER | Forms::ROUTER_TWO,
        Forms::ROUTER | Forms::ROUTER_SHARED,
    ];
    for form in [
        Forms::EXPERTS,
        Forms::STATE_BLOCKS,
        Forms::STATE_ROUNDED,
        Forms::STATE_JOINED,
        Forms::ATTENTION_TILES,
        Forms::BEST - Forms::MIX_INJECT,
        Forms::BEST,
    ]
    .into_iter()
    .chain(routers)
    {
        compare(form, &rows(form | Forms::SORT));
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}

/// A prompt that goes on from a copy of the state starts a chunk at a multiple of 64
/// tokens, and has to leave what the whole prompt leaves.
#[test]
fn the_ends_of_the_chunks_change_no_bit() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    for form in [
        Forms::STATE_BLOCKS,
        Forms::STATE_ROUNDED,
        Forms::STATE_JOINED,
    ] {
        // Chunks of 64, 64 and 22 rows, of 128 and 22, and one of 150.
        let [short, long, whole] = [64, 128, 192].map(|width| {
            let mut session = own.session().unwrap();
            let options = Options {
                width,
                forms: Forms::BEST | form,
                ..OPTIONS
            };
            let window = own
                .prompt(&mut session, &text[..PROMPT], &options)
                .unwrap()
                .window
                .unwrap();
            // SAFETY: the prompt has ended.
            let rows = unsafe { window.read::<u32>(0, 100 * CAPTURES.len() * WIDTH) };
            let state: Vec<u32> = (0..3)
                .flat_map(|index| session.state(index))
                .map(f32::to_bits)
                .collect();
            (rows, state)
        });
        for (width, found) in [(64, short), (128, long)] {
            let changed = |one: &[u32], other: &[u32]| {
                one.iter()
                    .zip(other)
                    .filter(|(one, other)| one != other)
                    .count()
            };
            let changed = (changed(&whole.0, &found.0), changed(&whole.1, &found.1));
            assert_eq!(
                changed,
                (0, 0),
                "{form:?}, chunks of {width}: values of the rows and of the state"
            );
        }
    }
}

/// The same past the tokens that every row sees. There the rows choose blocks, and
/// neighbors read one list, which has to join the same rows wherever a chunk starts.
#[test]
fn the_ends_of_the_chunks_change_no_bit_of_a_row_that_chooses() {
    const TOKENS: usize = 2150;
    const FROM: usize = 2040;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text: Vec<u32> = (0..TOKENS as u64)
        .map(|i| (i * i * 37 % u64::from(VOCABULARY)) as u32)
        .collect();
    let mut own = engine(&device, &Small::new(&text), Settings::default());
    // The rows after the last block, from `FROM` or the second start on.
    let mut read = |forms: Forms, width: usize, second: usize| {
        let mut session = own.session().unwrap();
        let options = Options {
            width,
            forms,
            ..OPTIONS
        };
        if second > 0 {
            own.prompt(&mut session, &text[..second], &options).unwrap();
        }
        let mut rows: Vec<Vec<u32>> = Vec::new();
        let first = FROM.saturating_sub(second);
        own.score_prompt(
            &mut session,
            &text[second..],
            &options,
            first,
            &mut |_, hidden, _| rows.push(hidden.iter().map(|value| value.to_bits()).collect()),
        )
        .unwrap();
        assert_eq!(rows.len(), TOKENS - second - first);
        rows
    };
    // The second start is one that a copy of the state can have: a multiple of 64 with the
    // state in blocks, the default, and any place with the walk row by row.
    let walk = Forms::BEST - Forms::STATE_JOINED;
    for (forms, cuts) in [
        (Forms::BEST, &[(64, 0), (512, 2112)][..]),
        (walk, &[(512, 2116)]),
    ] {
        let whole = read(forms, 512, 0);
        for &(width, second) in cuts {
            let found = read(forms, width, second);
            let first = TOKENS - found.len();
            let other: Vec<_> = (first..TOKENS)
                .filter(|&position| whole[position - FROM] != found[position - first])
                .collect();
            assert!(other.is_empty(), "{forms:?}, chunks of {width}, second start {second}: {} rows have other bits, first {}", other.len(), other[0]);
        }
    }
}

/// Storing the streams once a block changes no bit.
#[test]
fn streams_stored_once_change_no_bit() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    let [twice, once] = [Forms::MIXES, Forms::MIXES | Forms::MIX_ONCE].map(|forms| {
        let options = Options {
            width: 192,
            forms,
            ..OPTIONS
        };
        let (mut session, mut found) = (own.session().unwrap(), Vec::new());
        own.score_prompt(
            &mut session,
            &text[..PROMPT],
            &options,
            0,
            &mut |_, hidden, _| found.extend(hidden.iter().map(|value| value.to_bits())),
        )
        .unwrap();
        found
    });
    let changed = twice
        .iter()
        .zip(&once)
        .filter(|(one, other)| one != other)
        .count();
    assert_eq!((changed, once.len()), (0, twice.len()));
}

/// While n-gram rows arrive, the first half of the first group goes on alone, and the
/// experts wait for the rows. No bit changes, also in what the prompt leaves to the steps.
#[test]
fn the_order_of_the_first_group_changes_no_bit() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    let mut route = |options: Options, first: usize, scored: bool| {
        own.forget_rows();
        let (mut session, mut found) = (own.session().unwrap(), Vec::new());
        for part in [&text[..first], &text[first..PROMPT]] {
            if part.is_empty() {
                continue;
            }
            if scored {
                own.score_prompt(&mut session, part, &options, 0, &mut |_, hidden, _| {
                    found.extend_from_slice(hidden)
                })
                .unwrap();
            } else {
                own.prompt(&mut session, part, &options).unwrap();
            }
        }
        let left = go_on(&mut own, &mut session, &text[PROMPT..]);
        [found, left.hidden, left.captures, left.state]
            .concat()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let one = Options {
        width: 192,
        ahead_from: 1,
        ..OPTIONS
    };
    let groups = Options {
        ahead_from: 1,
        ..OPTIONS
    };
    for (name, options, first, scored) in [
        ("two chunks and one", groups, 0, false),
        ("three chunks", Options { group: 3, ..groups }, 0, true),
        ("one chunk", one, 0, false),
        ("one chunk after 20 tokens", one, 20, true),
        (
            "without the other forms",
            Options {
                group: 3,
                forms: Forms::NONE,
                ..groups
            },
            0,
            false,
        ),
        (
            "the last experts stay",
            Options {
                group: 3,
                prime: 16,
                ..groups
            },
            0,
            false,
        ),
    ] {
        let usual = route(options, first, scored);
        let Options {
            lead,
            rows_first,
            rows_early,
            row_readers,
            ..
        } = Options::default();
        let best = (lead, rows_first, rows_early, row_readers);
        for (lead, rows_first, rows_early, row_readers) in [
            best,
            (0, true, false, 0),
            (1, false, true, 64),
            (2, true, true, 8),
            (9, true, false, 0),
        ] {
            let found = route(
                Options {
                    lead,
                    rows_first,
                    rows_early,
                    row_readers,
                    ..options
                },
                first,
                scored,
            );
            let changed = usual
                .iter()
                .zip(&found)
                .filter(|(one, other)| one != other)
                .count();
            assert_eq!(
                (changed, found.len()),
                (0, usual.len()),
                "{name}, lead {lead}, rows first: {rows_first}"
            );
        }
    }
}

/// The store gets the memory of a prompt back before the prompt ends, or on another
/// thread while the next passes run. Then a prompt can also come right after it. Or the pass
/// works in slots that the store lends, and the store keeps its size.
#[test]
fn a_store_that_grows_later_changes_no_bit() {
    const MOST: usize = SLOTS + 8 * CHUNK;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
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
    let plan = Plan::new(
        Limits {
            ceiling,
            image_reserve: 0,
            context: 4096,
            most_slots: MOST as u64,
            short_saving: 0,
            stream_draft: false,
            stream_embedding: false,
        },
        parts,
    )
    .unwrap();
    let mut own = lending(&device, &small, Settings::default(), 6).with_plan(plan);
    let mut read = |grow_later: bool, inside: bool| {
        let options = Options {
            borrow: true,
            inside,
            grow_later,
            ..OPTIONS
        };
        let mut session = own.session().unwrap();
        for part in [&text[..80], &text[80..PROMPT]] {
            own.prompt(&mut session, part, &options).unwrap();
            assert_eq!(
                own.slots() < MOST - CHUNK,
                grow_later && !inside,
                "{} slots",
                own.slots()
            );
        }
        let left = go_on(&mut own, &mut session, &text[PROMPT..]);
        // The first pass that finds the memory ready takes it.
        for _ in 0..100_000 {
            if own.slots() == MOST {
                break;
            }
            let mut other = own.session().unwrap();
            own.step(&mut other, text[0]).unwrap();
        }
        own.step(&mut session, text[0]).unwrap();
        assert_eq!(own.slots(), MOST);
        [left.hidden, left.captures, left.state, own.hidden()]
            .concat()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let usual = read(false, false);
    assert!(usual == read(true, false), "the rows differ");
    // The work of the pass then starts with the bytes of experts and of the prompt before.
    for _ in 0..2 {
        assert!(
            usual == read(true, true),
            "the rows differ inside the store"
        );
    }
}

/// Past 2,051 tokens the scores of the blocks lie in the lent slots too.
#[test]
fn a_prompt_that_chooses_blocks_inside_the_store_keeps_its_bits() {
    const MOST: usize = SLOTS + 10 * CHUNK;
    const TOKENS: usize = 2100;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text: Vec<u32> = (0..TOKENS as u32 + 2)
        .map(|i| {
            if i % 5 == 0 {
                11
            } else {
                (i * i + i / 200) * 37 % VOCABULARY
            }
        })
        .collect();
    let small = Small::new(&text);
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
    let plan = Plan::new(
        Limits {
            ceiling,
            image_reserve: 0,
            context: 4096,
            most_slots: MOST as u64,
            short_saving: 0,
            stream_draft: false,
            stream_embedding: false,
        },
        parts,
    )
    .unwrap();
    let mut own = lending(&device, &small, Settings::default(), 8).with_plan(plan);
    let mut first = own.session().unwrap();
    // The store gets the size of its plan.
    own.step(&mut first, text[0]).unwrap();
    drop(first);
    let mut read = |inside: bool| {
        let options = Options {
            width: 1024,
            borrow: true,
            inside,
            ..OPTIONS
        };
        let mut session = own.session().unwrap();
        let best = own
            .prompt_with_answer(&mut session, &text[..TOKENS], &options, &[])
            .unwrap()
            .best;
        assert!(!inside || own.slots() == MOST, "{} slots", own.slots());
        let left = go_on(&mut own, &mut session, &text[TOKENS..]);
        let rows = [left.hidden, left.captures, left.state]
            .concat()
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>();
        (
            best.iter()
                .map(|one| (one.id, one.score.to_bits()))
                .collect::<Vec<_>>(),
            rows,
        )
    };
    let usual = read(false);
    // The second time the memory has what the first one left.
    assert!(
        usual == read(true) && usual == read(true),
        "the rows differ inside the store"
    );
}

/// The experts of the last rows come from the rooms of the pass. The steps after the
/// prompt find them in the store, and give the same bits as if they had read them.
#[test]
fn the_experts_of_the_last_rows_stay_without_another_read() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    // The second prompt finds the experts of the first one in the store. This model uses
    // fewer experts than the store has slots, so none has to leave.
    let other: Vec<u32> = text[..PROMPT - 20]
        .iter()
        .rev()
        .map(|token| (token * 5 + 3) % VOCABULARY)
        .collect();
    let run = |options: Options| {
        let mut own = engine(&device, &small, Settings::default());
        [&text[..PROMPT], &other[..]].map(|prompt| {
            let mut session = own.session().unwrap();
            let read = own.prompt(&mut session, prompt, &options).unwrap();
            let before = own.counters().read;
            let left = go_on(&mut own, &mut session, &prompt[prompt.len() - 6..]);
            (left, read, own.counters().read - before)
        })
    };
    let without = run(OPTIONS);
    // The last 60 rows reach into the chunk before the last one.
    for (prime, ahead_from) in [(12, 100), (12, 1000), (60, 100)] {
        let with = run(Options {
            prime,
            ahead_from,
            ..OPTIONS
        });
        assert!(with[0].1.primed > 0);
        for ((left, _, reads), (own, read, own_reads)) in without.iter().zip(&with) {
            println!("{prime} rows, ahead from {ahead_from}: {} experts stay, {} of them read apart, then {own_reads} reads against {reads}",
                read.primed, read.primed_apart);
            assert!(
                own.hidden == left.hidden
                    && own.captures == left.captures
                    && own.state == left.state
            );
            // The second prompt can find all of them in the store, and then none has to come.
            assert!(prime > 12 || read.primed >= 2 * read.primed_apart && own_reads < reads);
        }
    }
}

/// How many of the marked rows differ from the expected ones by more than `LIMIT`.
fn astray(name: &str, expected: &[f32], found: &[f32], marks: &[bool]) {
    let (width, mut errors) = (expected.len() / marks.len(), Vec::new());
    assert_eq!(expected.len(), found.len());
    for ((expected, found), _) in expected
        .chunks(width)
        .zip(found.chunks(width))
        .zip(marks)
        .filter(|(_, mark)| **mark)
    {
        errors.push(difference(expected, found).mean);
    }
    errors.sort_unstable_by(f64::total_cmp);
    let over = errors.iter().filter(|&&error| error > LIMIT).count();
    println!(
        "{name}: {over} of {} rows over the limit, median error {:.1e}",
        errors.len(),
        errors[errors.len() / 2]
    );
    assert!(over * 5 <= errors.len(), "{name}");
}

/// Past 2,051 tokens each row chooses 512 blocks of four. The rows before and after
/// that point share a chunk, a second prompt starts among the rows that choose, and
/// a step follows.
///
/// Rounding swaps one or two blocks of a row whose scores nearly tie, and that can
/// change an expert of the row. So a few rows may differ, and not every one. The
/// tests of the attention itself allow no such row.
#[test]
fn rows_that_choose_their_blocks_are_those_of_the_reference() {
    const TOKENS: usize = 2110;
    const FIRST: usize = 2060;
    const FROM: usize = 2000;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text: Vec<u32> = (0..TOKENS as u64)
        .map(|i| (i * i * 37 % u64::from(VOCABULARY)) as u32)
        .collect();
    let small = Small::new(&text);
    let reference = small.reference();
    let run = reference
        .run(&text, KeyValues::Int8Bf16, &CAPTURES)
        .unwrap();
    let clear = clear(&reference, &text);
    let mut stored = None;
    reference
        .walk(&text, KeyValues::Int8Bf16, |stage| {
            if let Stage::Mixer {
                block: 3, input, ..
            } = stage
            {
                stored = reference.attention_with_stored(3, input, KeyValues::Int8Bf16)?;
            }
            Ok(())
        })
        .unwrap();
    let (_, stored) = stored.unwrap();

    // A block of tokens has a clear key if its four tokens are clear.
    let marks: Vec<_> = clear
        .as_chunks::<4>()
        .0
        .iter()
        .map(|four| four == &[true; 4])
        .collect();
    for forms in [
        Forms::NONE,
        Forms::NEAR_BLOCKS | Forms::ATTENTION_TILES,
        Forms::ATTENTION_TILES | Forms::PAIR_LISTS,
        Forms::SIFTED_BLOCKS | Forms::ATTENTION_TILES,
    ] {
        println!("{forms:?}");
        let mut own = engine(&device, &small, Settings::default());
        let mut session = own.session().unwrap();
        let mut found = Vec::new();
        let wide = Options {
            width: 512,
            forms,
            ..OPTIONS
        };
        own.score_prompt(
            &mut session,
            &text[..FIRST],
            &wide,
            FROM,
            &mut |_, hidden, _| found.extend_from_slice(hidden),
        )
        .unwrap();
        own.score_prompt(
            &mut session,
            &text[FIRST..TOKENS - 1],
            &Options { forms, ..OPTIONS },
            0,
            &mut |_, hidden, _| found.extend_from_slice(hidden),
        )
        .unwrap();
        own.step(&mut session, text[TOKENS - 1]).unwrap();
        found.extend(own.hidden());

        for (name, rows) in [
            ("rows that see every token", FROM..2051),
            ("rows that choose", 2051..TOKENS),
        ] {
            let part = &found[(rows.start - FROM) * WIDTH..(rows.end - FROM) * WIDTH];
            astray(
                name,
                &run.hidden[rows.start * WIDTH..rows.end * WIDTH],
                part,
                &clear[rows],
            );
        }
        let kept = session.stored(0).unwrap();
        astray("stored keys", &stored.keys, &kept.keys, &clear);
        astray("stored values", &stored.values, &kept.values, &clear);
        astray(
            "keys of the blocks",
            &stored.block_keys,
            &kept.block_keys,
            &marks,
        );
    }
}

#[test]
fn a_probe_reads_ahead_where_the_mac_mini_gained() {
    // Rows, experts used that were absent over 40 blocks, absent experts, and whether reading
    // all of them ahead took less time than waiting for the routes (QWEN4-82).
    // The cases at 384 rows are from QWEN4-83.
    for (rows, lacked, absent, ahead) in [
        (64, 430, 1064, false),
        (128, 562, 1064, false),
        (384, 683, 1064, true),
        (384, 99, 1024, false),
        (512, 775, 1064, true),
        (512, 221, 1024, false),
        (1024, 929, 1127, true),
    ] {
        for probe in [
            Probe::BEST,
            Probe {
                blocks: 4,
                ..Probe::BEST
            },
        ] {
            let left = 40 - probe.blocks;
            let found = probe.gain(
                rows,
                left,
                absent * left / 40,
                lacked * probe.blocks / 40,
                0,
            ) > 0;
            assert_eq!(
                found, ahead,
                "{rows} rows, {lacked} experts, {} blocks",
                probe.blocks
            );
        }
    }
    // Rows, absent experts after two blocks and those that both used, for a pass that guesses (QWEN4-102).
    for (rows, absent, lacked, ahead) in [
        (300, 1159, 35, false),
        (500, 1161, 37, false),
        (600, 1163, 36, false),
        (700, 1166, 37, true),
        (520, 792, 10, false),
        (520, 788, 4, false),
        (520, 1175, 12, false),
        (700, 1174, 13, false),
    ] {
        assert_eq!(
            Probe::BEST.gain(rows, 37, absent, lacked, Guess::BEST.most) > 0,
            ahead,
            "{rows} rows, {lacked} experts"
        );
    }
    // Larger ones have begun to read ahead, and turn only if that gains more than it costs.
    for (rows, absent, lacked, turns) in [
        (638, 1158, 44, false),
        (638, 788, 10, false),
        (638, 1184, 12, true),
        (680, 1182, 12, true),
        (680, 831, 11, false),
        (850, 1159, 44, false),
        (850, 1178, 15, true),
        (940, 1178, 17, false),
    ] {
        let gain = Probe::BEST.gain(rows, 37, absent, lacked, Guess::BEST.most);
        assert_eq!(
            gain < -(Probe::BEST.turn as isize),
            turns,
            "{rows} rows, {lacked} experts: {gain}"
        );
    }
}

#[test]
fn a_group_guesses_only_after_blocks_that_lacked_experts() {
    let guess = Guess {
        lacked: 25,
        ..Guess::BEST
    };
    assert!(
        guess.pays(0, 0)
            && guess.pays(2, 5)
            && !guess.pays(2, 4)
            && guess.pays(4, 10)
            && !guess.pays(4, 9)
    );
    assert!(!Guess::NONE.pays(2, 500));
    // It depends on the tokens that are read, and not on those before them.
    let options = Options {
        room: 32,
        few: Few::BEST,
        guess,
        ahead_from: 608,
        ..OPTIONS
    };
    assert_eq!(
        [607, 608].map(|tokens| options.at(tokens).room),
        [Few::BEST.room, 32]
    );
    for whole in [100, 100_000] {
        let rest = options.as_whole(whole, 24).at(24);
        assert_eq!(
            (rest.guess, rest.room, rest.mixes.parts),
            (
                guess,
                Few::BEST.room,
                if whole > Few::BEST.tokens {
                    options.mixes.parts
                } else {
                    Few::BEST.parts
                }
            )
        );
    }
    assert_eq!(options.at(960).guess, Guess::NONE);
}

/// The rows of the embedding are the same bytes from the file, so every bit stays.
#[test]
fn a_streamed_embedding_gives_the_same_bits() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let run = |mut own: Engine| {
        let mut session = own.session().unwrap();
        let mut scored = Vec::new();
        own.score_prompt(
            &mut session,
            &text[..PROMPT],
            &OPTIONS,
            0,
            &mut |_, _, scores| scored.extend_from_slice(scores),
        )
        .unwrap();
        let after = go_on(&mut own, &mut session, &text[PROMPT..]);
        (scored, after.hidden)
    };
    let (held, read) = (
        run(engine(&device, &small, Settings::default())),
        run(streaming(&device, &small, Settings::default())),
    );
    assert!(held.0 == read.0, "the rows of the prompt differ");
    assert!(held.1 == read.1, "the rows of the steps differ");
}

/// The row fails while the group before it runs, and the engine can read another prompt.
#[test]
fn a_row_that_cannot_be_read_ends_the_prompt_with_an_error() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let last = VOCABULARY - 1;
    let text: Vec<u32> = text()[..PROMPT]
        .iter()
        .map(|&token| token.min(last - 1))
        .collect();
    let mut broken = text.clone();
    broken[PROMPT - 1] = last;
    let small = Small::new(&text);
    let read = |own: &mut Engine, text: &[u32]| {
        let mut scored = Vec::new();
        let mut session = own.session().unwrap();
        own.score_prompt(&mut session, text, &OPTIONS, 0, &mut |_, _, scores| {
            scored.extend_from_slice(scores)
        })
        .map(|_| scored)
    };
    let mut own = streaming_some(&device, &small, Settings::default(), last as usize);
    let error = read(&mut own, &broken).unwrap_err();
    assert!(
        error.to_string().contains("not in the vocabulary"),
        "{error}"
    );
    let expected = read(&mut engine(&device, &small, Settings::default()), &text).unwrap();
    assert!(
        read(&mut own, &text).unwrap() == expected,
        "the next prompt differs"
    );
}

/// The last block runs for the last row alone, which has to leave the bits that it leaves
/// among all the rows.
#[test]
fn an_answer_has_the_bits_of_the_last_row() {
    answers(&[
        (0, 2, OPTIONS),
        (0, 64, OPTIONS),
        (0, 65, OPTIONS),
        (0, 150, OPTIONS),
        (
            0,
            150,
            Options {
                group: 1,
                forms: Forms::BEST - Forms::GROUPED,
                ..OPTIONS
            },
        ),
        (
            0,
            150,
            Options {
                prime: 4,
                ..OPTIONS
            },
        ),
        (
            70,
            24,
            Options {
                prime: 4,
                ..OPTIONS
            },
        ),
        // After a held text a single token takes the pass too.
        (70, 1, OPTIONS),
        (70, 24, OPTIONS),
    ]);
}

/// The same where the last row chooses its blocks, with a neighbor that shares its list and
/// without one.
#[test]
fn an_answer_that_chooses_blocks_has_the_bits_of_the_last_row() {
    let wide = Options {
        width: 1024,
        ..OPTIONS
    };
    answers(&[
        (0, 2051, wide),
        (0, 2052, wide),
        (0, 2053, wide),
        (
            0,
            2130,
            Options {
                forms: Forms::BEST - Forms::PAIR_LISTS,
                ..wide
            },
        ),
    ]);
}

/// Each case has the tokens that the session holds, those of the prompt, and its options.
fn answers(cases: &[(usize, usize, Options)]) {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let most = cases
        .iter()
        .map(|(held, tokens, _)| held + tokens + 2)
        .max()
        .unwrap();
    let text: Vec<u32> = (0..most as u32)
        .map(|i| {
            if i % 5 == 0 {
                11
            } else {
                (i * i + i / 200) * 37 % VOCABULARY
            }
        })
        .collect();
    let all = &text;
    let small = Small::new(&text);
    let bits = |rows: &[f32]| rows.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    // The captured rows of the last token.
    let captured = |read: &Prompt, end: usize, options: &Options| {
        let row = CAPTURES.len() * WIDTH;
        // SAFETY: the prompt has ended.
        bits(&unsafe {
            read.window
                .as_ref()
                .unwrap()
                .read::<f32>((end - 1) % options.window.min(end) * row, row)
        })
    };
    for &(held, tokens, options) in cases {
        let (text, end) = (&text[held..], held + tokens);
        let begun = |own: &mut Engine| {
            let mut session = own.session().unwrap();
            if held > 0 {
                own.prompt(&mut session, &all[..held], &options).unwrap();
            }
            session
        };
        let mut own = engine(&device, &small, Settings::default());
        let (mut expected, mut session) = (Vec::new(), begun(&mut own));
        let read = own
            .score_prompt(
                &mut session,
                &text[..tokens],
                &options,
                tokens - 1,
                &mut |_, hidden, scores| {
                    let best = (0..scores.len())
                        .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                        .unwrap();
                    expected = [bits(hidden), vec![best as u32, scores[best].to_bits()]].concat();
                },
            )
            .unwrap();
        let window = captured(&read, end, &options);
        drop(read);
        let then = go_on(&mut own, &mut session, &text[tokens..tokens + 2]);

        let mut own = engine(&device, &small, Settings::default());
        let mut session = begun(&mut own);
        let read = own
            .prompt_with_answer(&mut session, &text[..tokens], &options, &[])
            .unwrap();
        assert!(
            captured(&read, end, &options) == window,
            "{tokens} tokens: the captured rows of the last one differ"
        );
        let best = read.best;
        drop(read.window);
        let found = [bits(&own.hidden()), vec![best[0].id]].concat();
        assert!(
            found[..WIDTH] == expected[..WIDTH],
            "{tokens} tokens: the row differs"
        );
        assert_eq!(
            found[WIDTH], expected[WIDTH],
            "{tokens} tokens: another best token"
        );
        assert!(
            (best[0].score - f32::from_bits(expected[WIDTH + 1])).abs()
                <= 1e-4 * best[0].score.abs(),
            "{tokens} tokens: another score"
        );
        let after = go_on(&mut own, &mut session, &text[tokens..tokens + 2]);
        for (name, expected, found) in [
            ("rows", &then.hidden, &after.hidden),
            ("captures", &then.captures, &after.captures),
            ("state", &then.state, &after.state),
        ] {
            assert!(
                bits(expected) == bits(found),
                "{tokens} tokens: the {name} of the steps after it differ"
            );
        }
    }
}
