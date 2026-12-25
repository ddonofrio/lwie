//! A prompt read in chunks against the scalar reference and against plain steps,
//! on a small made model. The pass needs the matrix units of the M5.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::check::{difference, Report};
use lwie_qwen4_metal::engine::{beside, Engine, Form, Session, Settings};
use lwie_qwen4_metal::metal::{Device, HARDWARE};
use lwie_qwen4_metal::prompt::{product, Cut, ExpertForm, Forms, Mixes, Options, Tile};
use lwie_qwen4_metal::reference::{KeyValues, Reference, Run, Stage};
use small::{engine, Small, BLOCKS, CAPTURES, SLOTS, VOCABULARY};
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
const OPTIONS: Options =
    Options { width: 64, group: 2, products: product::Form::BEST, rooms: 2, ahead_from: 100, borrow: false, window: 100, prime: 0, hand_over: true, experts: ExpertForm::COPIED, apart: false,
        forms: Forms::BEST, checks: false, mixes: Mixes::DEFAULT };

fn text() -> Vec<u32> {
    // Some n-grams come twice.
    (0..(PROMPT + STEPS) as u32).map(|i| if i % 5 == 0 { 11 } else { i * i * 37 % VOCABULARY }).collect()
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
    let captures = unsafe { session.captures().read::<f32>(0, 16 * CAPTURES.len() * WIDTH) };
    Left { hidden, captures, state: (0..3).flat_map(|index| session.state(index)).collect() }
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
    reference.walk(tokens, KeyValues::Int8, |stage| {
        if let Stage::Experts { block, input, .. } = stage {
            let scores = reference.best_experts(block, input, 9)?.1;
            for (clear, scores) in clear.iter_mut().zip(scores.as_chunks::<9>().0) {
                *clear &= scores[7] - scores[8] > MARGIN * scores[0];
            }
        }
        Ok(())
    }).unwrap();
    clear
}

/// The rows of the marked tokens.
fn marked(rows: &[f32], marks: &[bool]) -> Vec<f32> {
    let width = rows.len() / marks.len();
    rows.chunks(width).zip(marks).filter(|(_, mark)| **mark).flat_map(|(row, _)| row).copied().collect()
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
const ROUNDED: ExpertForm = ExpertForm { cut: Cut::Both, sets: 4, step: 32, rounded: true, ..ExpertForm::PAIR };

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
    let read = own.score_prompt(&mut session, &text[..PROMPT], &OPTIONS, 30, &mut |row, hidden, scores| {
        assert_eq!(scored.0.len(), (row - 30) * WIDTH);
        scored.0.extend_from_slice(hidden);
        scored.1.extend_from_slice(scores);
    }).unwrap();
    println!("{read:?}");
    assert_eq!((read.tokens, read.chunks, session.tokens() as usize), (PROMPT, 3, PROMPT));
    assert_eq!(own.counters().read, 0);
    let marks = &clear[30..PROMPT];
    let expected = marked(&run.hidden[30 * WIDTH..PROMPT * WIDTH], marks);
    report.compare_rounded("scored rows", LIMIT, &expected, &marked(&scored.0, marks));
    report.compare_rounded("scores", LIMIT, &reference.logits(&expected).unwrap(), &marked(&scored.1, marks));
    // SAFETY: the prompt has ended.
    let window = unsafe { read.window.unwrap().read::<f32>(0, 100 * CAPTURES.len() * WIDTH) };
    let marks = held(&clear, PROMPT, 100);
    report.compare_rounded("window of the draft", LIMIT, &marked(&captured(&run, PROMPT, 100), &marks), &marked(&window, &marks));

    let after = go_on(&mut own, &mut session, &text[PROMPT..]);
    let marks = &clear[PROMPT..];
    report.compare_rounded("rows after the prompt", LIMIT, &marked(&run.hidden[PROMPT * WIDTH..], marks), &marked(&after.hidden, marks));
    let marks = held(&clear, text.len(), 16);
    let expected = marked(&captured(&run, text.len(), 16), &marks);
    report.compare_rounded("captured rows after it", LIMIT, &expected, &marked(&after.captures, &marks));

    let mut session = own.session().unwrap();
    go_on(&mut own, &mut session, &text[..PROMPT]);
    let steps = go_on(&mut own, &mut session, &text[PROMPT..]);
    compare("after plain steps", &steps, &after, &clear, &mut report);

    println!("{report}");
    // The steps bring some of the experts into the store, a prompt starts inside a text, and a chunk is short.
    let mut own = engine(&device, &small, Settings::default());
    for (name, first, options) in [
        ("after three steps", 3, OPTIONS),
        ("after one step", 1, Options { products: product::Form::Sets(1), group: 1, prime: 4, experts: ExpertForm::PAIR, ..OPTIONS }),
        ("experts of a whole group", 2, Options { forms: Forms::GROUPED, experts: ROUNDED, ..OPTIONS }),
        ("whole group, read by routes", 2, Options { forms: Forms::GROUPED, ahead_from: 1000, experts: ExpertForm::PAIR, ..OPTIONS }),
        ("one chunk, read by routes", 0, Options { width: 192, ahead_from: 1000, products: product::Form::Sets(2), apart: true, experts: ROUNDED, ..OPTIONS }),
        ("products of held weights", 3, Options { products: product::Form::Held(product::Held { inputs: 64, once: true, ..product::Held::new(3) }), ..OPTIONS }),
        ("staged products of small batches", 0, Options { products: product::Form::Staged(product::Staged { batch: 32, gather: true, ..product::Staged::new(48) }), ..OPTIONS }),
        ("joined mixes", 3, Options { width: 192, forms: Forms::MIXES, ..OPTIONS }),
        ("joined mixes, no operand kept, uneven tiles", 0, Options {
            width: 192, forms: Forms::MIXES | Forms::MIX_NORMED | Forms::MIX_ALONE,
            mixes: Mixes { down: Tile { sets: 3, simds: 3 }, staged: None, up: Tile { sets: 4, simds: 2 }, hold: false, ..Mixes::DEFAULT }, ..OPTIONS
        }),
        ("streams stored once", 0, Options { width: 192, forms: Forms::MIXES | Forms::MIX_ONCE, ..OPTIONS }),
        ("mixes with the first product staged", 0, Options { width: 192, forms: Forms::MIXES, mixes: Mixes { staged: Some(Mixes::STAGED), ..Mixes::DEFAULT }, ..OPTIONS }),
        ("staged mixes of small batches, in slices", 1, Options {
            width: 192, forms: Forms::MIXES | Forms::MIX_SLICES,
            mixes: Mixes { slice: 64, staged: Some(product::Staged { batch: 32, ..product::Staged::new(32) }), ..Mixes::DEFAULT }, ..OPTIONS
        }),
        ("mixes in slices", 1, Options {
            width: 192, forms: Forms::MIXES | Forms::MIX_ONCE | Forms::MIX_SLICES | Forms::MIX_ALONE, mixes: Mixes { slice: 64, ..Mixes::DEFAULT }, ..OPTIONS
        }),
    ] {
        let mut session = own.session().unwrap();
        for &token in &text[..first] {
            own.step(&mut session, token).unwrap();
        }
        // Two prompts, one after another, and the second has two rows.
        let read = [first..PROMPT - 2, PROMPT - 2..PROMPT].map(|part| own.prompt(&mut session, &text[part], &options).unwrap());
        // Four tokens use some experts that no step has brought, and the store then has them.
        assert_eq!(read[0].primed > 0, options.prime > 0);
        let found = go_on(&mut own, &mut session, &text[PROMPT..]);
        compare(name, &steps, &found, &clear, &mut report);
    }
    println!("{report}");
    assert!(report.passed(), "{report}");

    own.form = Form { patience: 0, ..own.form };
    let mut session = own.session().unwrap();
    assert!(own.prompt(&mut session, &[], &OPTIONS).is_err());
    assert!(own.prompt(&mut session, &[VOCABULARY], &OPTIONS).is_err());
    assert!(own.prompt(&mut session, &text, &Options { width: 100, ..OPTIONS }).is_err());
    // The store has the fewest slots, so it can lend none, and the session is as before.
    assert!(own.prompt(&mut session, &text, &Options { borrow: true, ..OPTIONS }).is_err());
    assert_eq!((session.tokens(), own.slots()), (0, SLOTS));
    own.prompt(&mut session, &text[..PROMPT], &OPTIONS).unwrap();

    // The experts of the third block go from the file.
    let mut own = engine(&device, &small, Settings::default());
    let gate = small.trunk().layers[2].experts.gate;
    OpenOptions::new().write(true).open(&small.directory.parts[gate.part].path).unwrap().set_len(gate.offset).unwrap();
    for options in [Options { prime: 12, ..OPTIONS }, Options { prime: 12, ahead_from: 1000, ..OPTIONS }] {
        let mut session = own.session().unwrap();
        println!("{}", own.prompt(&mut session, &text[..PROMPT], &options).unwrap_err());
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
        let window = engine.prompt(&mut session, &text[..PROMPT], &options).unwrap().window.unwrap();
        // SAFETY: the prompt has ended.
        unsafe { window.read::<u32>(0, 100 * CAPTURES.len() * WIDTH) }
    };
    let forms = [("groups of two chunks", OPTIONS), ("one chunk", Options { width: 192, ..OPTIONS })];
    let empty = forms.map(|(_, options)| rows(&mut own, options));
    assert_eq!(own.counters().read, 0);
    // These forms of the experts take their rows and sums in the same order.
    let first = rows(&mut own, Options { forms: Forms::NONE, ..OPTIONS });
    for (forms, experts) in [(Forms::NONE, ExpertForm::PAIR), (Forms::GROUPED, ExpertForm::COPIED), (Forms::GROUPED, ExpertForm { sets: 8, ..ExpertForm::PAIR })] {
        let found = rows(&mut own, Options { forms, experts, ..OPTIONS });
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
                let found = rows(&mut own, Options { ahead_from, ..*options });
                let changed = empty.iter().zip(&found).filter(|(empty, found)| empty != found).count();
                println!("{name}, ahead from {ahead_from} rows, after {steps} steps: {changed} of {} values changed", found.len());
                assert_eq!(changed, 0);
            }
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
    for (name, forms) in [("usual", Forms::BEST), ("state_blocks", Forms::BEST | Forms::STATE_BLOCKS), ("state_rounded", Forms::BEST | Forms::STATE_ROUNDED)] {
        let mut session = own.session().unwrap();
        own.score_prompt(&mut session, &text, &Options { forms, ..OPTIONS }, 0, &mut |_, _, _| {}).unwrap();
        for block in 0..BLOCKS {
            let [input, output] = own.mixer_rows(block, text.len());
            let expected = reference.mixer(block, &input, KeyValues::Int8).unwrap();
            report.compare_rounded(format!("{name}, block {block}"), MIXER_LIMIT, &expected, &output);
        }
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}

/// The other sort, the other layouts of the recurrent state and the
/// experts over a whole group change no bit. The other experts and routers and the state in blocks of
/// rows sum in another order, and stay within the limit of the pass.
#[test]
fn every_form_of_the_kernels_gives_the_same_rows() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let clear = clear(&small.reference(), &text);
    let mut own = engine(&device, &small, Settings::default());
    let mut rows = |forms: Forms| {
        let mut session = own.session().unwrap();
        let options = Options { width: 128, forms, checks: true, ..OPTIONS };
        let mut found = Vec::new();
        let read = own.score_prompt(&mut session, &text, &options, 0, &mut |_, hidden, _| found.extend_from_slice(hidden)).unwrap();
        println!("{forms:?}: {} of {} rows have other experts than sums in f64", read.strays, read.checked);
        assert!(read.checked > 0 && read.strays <= 1);
        found
    };
    let first = rows(Forms::NONE);
    let bits = |rows: &[f32]| rows.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    for forms in [Forms::SORT, Forms::GROUPED, Forms::STATE_SUMS, Forms::STATE_PAIRS, Forms::GROUPED | Forms::SORT | Forms::STATE_SUMS] {
        assert!(bits(&rows(forms)) == bits(&first), "{forms:?}");
    }
    let mut report = Report::default();
    for form in [Forms::EXPERTS, Forms::ROUTER, Forms::STATE_BLOCKS, Forms::STATE_ROUNDED] {
        let found = rows(form | Forms::SORT);
        // Its rounding alone, put into the reference, moves these rows by 2.2e-2. So this
        // finds only rows in a wrong place, and `each_mixer_alone_agrees` holds its arithmetic.
        let limit = if form == Forms::STATE_ROUNDED { 2.0 * LIMIT } else { LIMIT };
        report.compare_rounded(format!("{form:?}"), limit, &marked(&first, &clear), &marked(&found, &clear));
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}

/// Storing the streams once a block, going in slices and the norm without barriers
/// only move work, so they change no bit.
#[test]
fn mixes_in_slices_change_no_bit() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    let mut rows = |forms, mixes| {
        let options = Options { width: 192, forms, mixes, ..OPTIONS };
        let (mut session, mut found) = (own.session().unwrap(), Vec::new());
        own.score_prompt(&mut session, &text[..PROMPT], &options, 0, &mut |_, hidden, _| found.extend(hidden.iter().map(|value| value.to_bits()))).unwrap();
        found
    };
    // The first mix of a block gates the normed rows in every one of these.
    let registers = Mixes::DEFAULT;
    let staged = Mixes { staged: Some(Mixes::STAGED), ..registers };
    let (all, held) = (rows(Forms::MIXES, staged), rows(Forms::MIXES, registers));
    for (name, forms, mixes) in [
        ("no barrier in the norm", Forms::MIX_ALONE, staged),
        ("stored once", Forms::MIX_ONCE, Mixes::DEFAULT),
        ("in slices of 64", Forms::MIX_SLICES, Mixes { slice: 64, ..staged }),
        ("both, in slices of 32", Forms::MIX_ONCE | Forms::MIX_SLICES, Mixes { slice: 32, ..registers }),
        ("no operand kept", Forms::NONE, Mixes { hold: false, ..registers }),
        ("other tiles", Forms::NONE, Mixes { down: Tile { sets: 1, simds: 3 }, up: Tile { sets: 4, simds: 8 }, ..registers }),
    ] {
        let found = rows(Forms::MIXES | forms, mixes);
        let all = if mixes.staged.is_some() { &all } else { &held };
        let changed = all.iter().zip(&found).filter(|(one, other)| one != other).count();
        assert_eq!((changed, found.len()), (0, all.len()), "{name}");
    }
}

/// The chunks of a group overlap in the recurrent blocks, in groups of two, three and
/// one, at the start of a session and after other tokens. No bit changes, also in what
/// the prompt leaves to the steps.
#[test]
fn chunks_that_overlap_change_no_bit() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    let mut route = |forms, group, first: usize| {
        let options = Options { forms, group, ..OPTIONS };
        let (mut session, mut found) = (own.session().unwrap(), Vec::new());
        for part in [&text[..first], &text[first..PROMPT]] {
            if !part.is_empty() {
                own.score_prompt(&mut session, part, &options, 0, &mut |_, hidden, _| found.extend_from_slice(hidden)).unwrap();
            }
        }
        let left = go_on(&mut own, &mut session, &text[PROMPT..]);
        [found, left.hidden, left.captures, left.state].concat().into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let blocks = (Forms::BEST - Forms::STATE_SUMS) | Forms::STATE_BLOCKS;
    for (name, forms, group, first) in [
        ("two and one", Forms::BEST, 2, 0), ("three", Forms::BEST, 3, 0), ("after 20 tokens", Forms::BEST, 3, 20),
        ("without the other forms", Forms::NONE, 3, 0), ("the state in blocks", blocks, 3, 20),
        ("the rounded state", Forms::BEST | Forms::STATE_ROUNDED, 3, 20),
    ] {
        let (apart, overlapped) = (route(forms - Forms::OVERLAP, group, first), route(forms | Forms::OVERLAP, group, first));
        let changed = apart.iter().zip(&overlapped).filter(|(one, other)| one != other).count();
        assert_eq!((changed, overlapped.len()), (0, apart.len()), "{name}");
    }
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
    let other: Vec<u32> = text[..PROMPT - 20].iter().rev().map(|token| (token * 5 + 3) % VOCABULARY).collect();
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
        let with = run(Options { prime, ahead_from, ..OPTIONS });
        assert!(with[0].1.primed > 0);
        for ((left, _, reads), (own, read, own_reads)) in without.iter().zip(&with) {
            println!("{prime} rows, ahead from {ahead_from}: {} experts stay, {} of them read apart, then {own_reads} reads against {reads}",
                read.primed, read.primed_apart);
            assert!(own.hidden == left.hidden && own.captures == left.captures && own.state == left.state);
            // The second prompt can find all of them in the store, and then none has to come.
            assert!(prime > 12 || read.primed >= 2 * read.primed_apart && own_reads < reads);
        }
    }
}

/// How many of the marked rows differ from the expected ones by more than `LIMIT`.
fn astray(name: &str, expected: &[f32], found: &[f32], marks: &[bool]) {
    let (width, mut errors) = (expected.len() / marks.len(), Vec::new());
    assert_eq!(expected.len(), found.len());
    for ((expected, found), _) in expected.chunks(width).zip(found.chunks(width)).zip(marks).filter(|(_, mark)| **mark) {
        errors.push(difference(expected, found).mean);
    }
    errors.sort_unstable_by(f64::total_cmp);
    let over = errors.iter().filter(|&&error| error > LIMIT).count();
    println!("{name}: {over} of {} rows over the limit, median error {:.1e}", errors.len(), errors[errors.len() / 2]);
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
    let text: Vec<u32> = (0..TOKENS as u64).map(|i| (i * i * 37 % u64::from(VOCABULARY)) as u32).collect();
    let small = Small::new(&text);
    let reference = small.reference();
    let run = reference.run(&text, KeyValues::Int8Bf16, &CAPTURES).unwrap();
    let clear = clear(&reference, &text);
    let mut stored = None;
    reference.walk(&text, KeyValues::Int8Bf16, |stage| {
        if let Stage::Mixer { block: 3, input, .. } = stage {
            stored = reference.attention_with_stored(3, input, KeyValues::Int8Bf16)?;
        }
        Ok(())
    }).unwrap();
    let (_, stored) = stored.unwrap();

    // A block of tokens has a clear key if its four tokens are clear.
    let marks: Vec<_> = clear.as_chunks::<4>().0.iter().map(|four| four == &[true; 4]).collect();
    for forms in [Forms::NONE, Forms::NEAR_BLOCKS | Forms::FOUR_LISTS] {
        println!("{forms:?}");
        let mut own = engine(&device, &small, Settings::default());
        let mut session = own.session().unwrap();
        let mut found = Vec::new();
        let wide = Options { width: 512, forms, ..OPTIONS };
        own.score_prompt(&mut session, &text[..FIRST], &wide, FROM, &mut |_, hidden, _| found.extend_from_slice(hidden)).unwrap();
        own.score_prompt(&mut session, &text[FIRST..TOKENS - 1], &Options { forms, ..OPTIONS }, 0, &mut |_, hidden, _| found.extend_from_slice(hidden)).unwrap();
        own.step(&mut session, text[TOKENS - 1]).unwrap();
        found.extend(own.hidden());

        for (name, rows) in [("rows that see every token", FROM..2051), ("rows that choose", 2051..TOKENS)] {
            let part = &found[(rows.start - FROM) * WIDTH..(rows.end - FROM) * WIDTH];
            astray(name, &run.hidden[rows.start * WIDTH..rows.end * WIDTH], part, &clear[rows]);
        }
        let kept = session.stored(0).unwrap();
        astray("stored keys", &stored.keys, &kept.keys, &clear);
        astray("stored values", &stored.values, &kept.values, &clear);
        astray("keys of the blocks", &stored.block_keys, &kept.block_keys, &marks);
    }
}

/// The measurement of kernels beside products of another chunk runs every order, and a
/// new session reads a prompt after it as before.
#[test]
fn the_kernels_beside_products_run_in_every_order() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let text = text();
    let small = Small::new(&text);
    let mut own = engine(&device, &small, Settings::default());
    let read = |own: &mut Engine| {
        let mut session = own.session().unwrap();
        own.prompt(&mut session, &text[..PROMPT], &OPTIONS).unwrap();
        go_on(own, &mut session, &text[PROMPT..]).hidden
    };
    let before = read(&mut own);
    let tokens: Vec<u32> = text.iter().copied().cycle().take(2 * 512).collect();
    let mut session = own.session().unwrap();
    let found = own.time_beside(&mut session, &tokens, 1, 1, false).unwrap();
    assert_eq!(found.len(), 4 * beside::Order::ALL.len() + 7);
    assert!(own.time_beside(&mut session, &tokens, 1, 1, false).is_err());
    assert!(before.iter().zip(read(&mut own)).all(|(a, b)| a.to_bits() == b.to_bits()));
}
