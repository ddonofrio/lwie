//! A prompt read in chunks against the scalar reference and against plain steps,
//! on a small made model. The pass needs the matrix units of the M5.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::check::{difference, Report};
use lwie_qwen4_metal::dense::{Layout, Weights};
use lwie_qwen4_metal::engine::{Engine, Form, Session, Settings};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::metal::{Device, HARDWARE};
use lwie_qwen4_metal::ngram::store::{Reads, RowStore};
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::reference::{KeyValues, Reference, Run, Stage};
use small::{Small, VOCABULARY};

const WIDTH: usize = 2048;
const SLOTS: usize = 256;
const CAPTURES: [usize; 2] = [0, 2];
/// Tokens before the ones that both routes then read in steps.
const PROMPT: usize = 150;
const STEPS: usize = 4;
/// Twice that of the plain step, because every product rounds its rows to BF16.
const LIMIT: f64 = 2e-2;
/// Between the last expert of a row and the one after it, over the best score.
const MARGIN: f32 = 0.01;
/// Chunks of 64 rows in groups of two, so a prompt has three and two groups.
const OPTIONS: Options =
    Options { width: 64, group: 2, sets: 4, rooms: 2, ahead_from: 100, borrow: false, window: 100, prime: 0 };

fn text() -> Vec<u32> {
    // Some n-grams come twice.
    (0..(PROMPT + STEPS) as u32).map(|i| if i % 5 == 0 { 11 } else { i * i * 37 % VOCABULARY }).collect()
}

/// Its store is empty.
fn engine(device: &Device, small: &Small) -> Engine {
    let trunk = small.trunk();
    let files = ModelFiles::open(&small.directory).unwrap();
    let weights = Weights::load(device, &files, &Layout::new(&trunk)).unwrap();
    let experts = ExpertFiles::open(&small.directory, &trunk, Reading::default()).unwrap();
    let store = Slots::new(device, experts, SLOTS, Box::new(Recent::new(SLOTS))).unwrap();
    let rows = RowStore::open(&small.directory, &trunk.ngram, 1 << 20, Reads::default()).unwrap();
    let settings = Settings { captures: CAPTURES.to_vec(), ..Settings::default() };
    // SAFETY: the weights are new and only this engine has them.
    unsafe { Engine::new(device, &weights, &trunk, store, rows, settings).unwrap() }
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
    assert!(count * 3 >= text.len() && clear[PROMPT..].contains(&true));
    let mut report = Report::default();

    // Nothing is in the store, so every expert that a row uses goes through a room.
    let mut own = engine(&device, &small);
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
    let mut own = engine(&device, &small);
    for (name, first, options) in [
        ("after three steps", 3, OPTIONS),
        ("after one step", 1, Options { sets: 1, group: 1, prime: 4, ..OPTIONS }),
        ("one chunk, read by routes", 0, Options { width: 192, ahead_from: 1000, sets: 2, ..OPTIONS }),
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
    assert_eq!(session.tokens(), 0);
}

/// Past 2,051 tokens each row chooses 512 blocks of four. The rows before and after
/// that point share a chunk, and a second prompt starts among the rows that choose.
#[test]
fn rows_past_the_attended_tokens_equal_the_reference() {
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
    let (_attended, stored) = stored.unwrap();
    let mut own = engine(&device, &small);
    let mut session = own.session().unwrap();
    let mut found = Vec::new();
    let wide = Options { width: 512, ..OPTIONS };
    own.score_prompt(&mut session, &text[..FIRST], &wide, FROM, &mut |_, hidden, _| found.extend_from_slice(hidden)).unwrap();
    own.score_prompt(&mut session, &text[FIRST..], &OPTIONS, 0, &mut |_, hidden, _| found.extend_from_slice(hidden)).unwrap();
    let mut report = Report::default();
    // SAFETY: the prompts have ended.
    let kept = unsafe { session.stored(0).unwrap() };
    report.compare_rounded("stored keys", LIMIT, &stored.keys, &kept.keys);
    report.compare_rounded("stored values", LIMIT, &stored.values, &kept.values);
    report.compare_rounded("keys of the blocks of tokens", LIMIT, &stored.block_keys, &kept.block_keys);
    println!("{report}");
    for line in std::fs::read_to_string("/tmp/lists.txt").unwrap().lines() {
        let all: Vec<usize> = line.split(' ').map(|v| v.parse().unwrap()).collect();
        let want: Vec<usize> = _attended.selected[all[0]].iter().step_by(4).map(|p| p / 4).collect();
        println!("row {}: {} listed, {} not wanted", all[0], all.len() - 1, all[1..].iter().filter(|b| !want.contains(b)).count());
        let e = difference(&run.hidden[all[0] * WIDTH..][..WIDTH], &found[(all[0] - FROM) * WIDTH..][..WIDTH]);
        println!("   error {:.1e} clear {}", e.mean, clear[all[0]]);
    }
    for (name, rows) in [("rows that see every token", FROM..2051), ("rows that choose", 2051..FIRST), ("a second prompt", FIRST..TOKENS)] {
        let marks = &clear[rows.clone()];
        let part = &found[(rows.start - FROM) * WIDTH..(rows.end - FROM) * WIDTH];
        report.compare_rounded(name, LIMIT, &marked(&run.hidden[rows.start * WIDTH..rows.end * WIDTH], marks), &marked(part, marks));
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}
