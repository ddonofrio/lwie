//! Prompts that start inside the text before them, against the same prompts read from
//! their first token, on the small made model. The bits have to be equal, whatever the
//! rows of the first pass are. The prompt pass needs the matrix units of the M5.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::engine::{Engine, Session, Settings};
use lwie_qwen4_metal::metal::{Device, HARDWARE};
use lwie_qwen4_metal::output::{penalties::Penalties, sampler};
use lwie_qwen4_metal::prompt::{
    product::{Selection, Staged},
    ExpertForm, Few, Forms, Guess, Options, Probe, ROOM,
};
use lwie_qwen4_metal::speculation::conversation::{Conversation, Prompt};
use lwie_qwen4_metal::speculation::{Costs, Generation, Joined, Nothing, Reply, Seeded, Shape};
use small::{engine, Small, VOCABULARY};

/// Chunks of 64 rows in groups of two. The state goes row by row, so that a copy can
/// stand at any multiple of four. `BLOCKS` has the default forms.
const OPTIONS: Options = Options {
    width: 64,
    group: 2,
    products: Selection::ByMatrix,
    rooms: 2,
    ahead_from: 100,
    probe: Probe::NONE,
    lead: 2,
    rows_first: true,
    rows_early: true,
    row_readers: 8,
    borrow: false,
    inside: false,
    grow_later: false,
    window: 100,
    prime: 0,
    hand_over: true,
    answer: true,
    experts: ExpertForm::COPIED,
    apart: false,
    forms: Forms::BEST.without(Forms::STATE_JOINED),
    checks: false,
    mixes: Staged::BEST,
    room: ROOM,
    few: Few::NONE,
    guess: Guess::NONE,
};
/// The state goes by 16 rows, and a copy stands at a multiple of 64.
const BLOCKS: Options = Options {
    forms: Forms::BEST,
    ..OPTIONS
};

fn text(tokens: u32) -> Vec<u32> {
    // Some n-grams come twice.
    (0..tokens)
        .map(|i| {
            if i % 5 == 0 {
                11
            } else {
                i * i * 37 % VOCABULARY
            }
        })
        .collect()
}

fn device() -> Option<Device> {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return None;
    }
    Some(device)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// Everything that a session has of its text, and what the last step gave.
#[derive(PartialEq)]
struct Left {
    keys: Vec<u32>,
    values: Vec<u32>,
    block_keys: Vec<u32>,
    state: Vec<u32>,
    scores: Vec<u32>,
}

fn left(engine: &mut Engine, session: &mut Session) -> Left {
    let scores = bits(&engine.scores());
    engine.settle(session).unwrap();
    let stored = session.stored(0).unwrap();
    Left {
        keys: bits(&stored.keys),
        values: bits(&stored.values),
        block_keys: bits(&stored.block_keys),
        state: (0..3)
            .flat_map(|index| bits(&session.state(index)))
            .collect(),
        scores,
    }
}

fn assert_same(name: &str, expected: &Left, found: &Left) {
    let parts = [
        ("keys", &expected.keys, &found.keys),
        ("values", &expected.values, &found.values),
        ("block keys", &expected.block_keys, &found.block_keys),
        ("state", &expected.state, &found.state),
        ("scores", &expected.scores, &found.scores),
    ];
    for (part, expected, found) in parts {
        let changed = expected.iter().zip(found).filter(|(a, b)| a != b).count();
        assert!(
            expected.len() == found.len() && changed == 0,
            "{name}: {changed} of {} {part} differ",
            expected.len()
        );
    }
}

/// Reads all but the last two tokens of `tokens` in a prompt, and those in steps. The
/// second step reads what the first one left in every history.
fn finish(
    engine: &mut Engine,
    session: &mut Session,
    tokens: &[u32],
    options: &Options,
) -> [Left; 2] {
    let (steps, before) = tokens
        .split_last_chunk::<2>()
        .map(|(before, steps)| (steps, before))
        .unwrap();
    if !before.is_empty() {
        engine.prompt(session, before, options).unwrap();
    }
    steps.map(|token| {
        engine.step(session, token).unwrap();
        left(engine, session)
    })
}

const TOKENS: usize = 200;
/// Copies before, at and after the end of a chunk, and two in one chunk.
const POSITIONS: [usize; 5] = [60, 120, 124, 128, 180];

/// Goes back to copies, given by their index, and reads some rows before the last two.
fn resumes(cases: &[(usize, usize)]) {
    resumes_with(&OPTIONS, &POSITIONS, cases);
}

fn resumes_with(options: &Options, positions: &[usize], cases: &[(usize, usize)]) {
    let Some(device) = device() else { return };
    let text = text(TOKENS as u32);
    let small = Small::new(&text);
    let mut engine = engine(&device, &small, Settings::default());
    let mut session = engine.session().unwrap();
    let mut copies = engine
        .copies(&mut session, positions.len(), TOKENS as u64)
        .unwrap();
    copies
        .iter_mut()
        .zip(positions)
        .for_each(|(copy, &position)| copy.position = position);
    engine
        .prompt_with_copies(&mut session, &text, options, &copies)
        .unwrap();
    let mut plain = engine.session().unwrap();
    for &(copy, rows) in cases {
        let (position, end) = (positions[copy], positions[copy] + rows + 2);
        engine.restart(&mut plain, 0);
        let expected = finish(&mut engine, &mut plain, &text[..end], options);
        engine
            .resume(&mut session, &copies[copy], &text[..position], end as u64)
            .unwrap();
        let found = finish(&mut engine, &mut session, &text[position..end], options);
        for step in 0..2 {
            assert_same(
                &format!("{rows} rows from {position}, step {step}"),
                &expected[step],
                &found[step],
            );
        }
        // The next copy can lie past this text.
        if end < TOKENS {
            engine.restart(&mut session, 0);
            engine.prompt(&mut session, &text, options).unwrap();
        }
    }
}

/// The first pass after a copy ends 1, 2, 4, 5 or 8 rows later.
#[test]
fn a_resumed_prompt_of_a_few_rows_leaves_what_the_whole_prompt_leaves() {
    resumes(&[(3, 1), (3, 2), (3, 4), (2, 5), (1, 8)]);
}

/// It has parts of three chunks, two chunks, a part of one, or no row.
#[test]
fn a_resumed_prompt_of_many_rows_leaves_what_the_whole_prompt_leaves() {
    resumes(&[(0, 138), (3, 70), (4, 18), (3, 0)]);
}

/// The whole prompt has its last chunk of one and two rows, which other kernels could
/// take, and the resumed one reads those rows in a longer chunk. In the last two
/// cases the resumed prompt has the short chunk.
#[test]
fn a_short_last_chunk_leaves_what_a_long_one_leaves() {
    resumes(&[(1, 9), (1, 10), (0, 5), (0, 6), (2, 65), (2, 66)]);
}

/// The forms that take 16 rows of the recurrent state at a time stop every 64 rows. The
/// copies are inside a chunk of 128 rows, at its end and in the last chunk.
#[test]
fn a_state_in_blocks_goes_back_to_copies_too() {
    for form in [
        Forms::STATE_JOINED,
        Forms::STATE_BLOCKS,
        Forms::STATE_ROUNDED,
    ] {
        let options = Options {
            width: 128,
            forms: OPTIONS.forms | form,
            ..OPTIONS
        };
        assert_eq!(options.copy_step(), 64);
        resumes_with(&options, &[64, 128, 192], &[(0, 134), (1, 5), (2, 6)]);
    }
}

/// A prompt after a reply starts at any token. Its copies still have what it left, and
/// the rows of its chunk after one go on as they did. A second chunk would end between
/// two blocks of the resumed prompt, and round in other places.
#[test]
fn a_state_in_blocks_stops_where_a_prompt_started_between_blocks() {
    let Some(device) = device() else { return };
    let text = text(TOKENS as u32);
    let small = Small::new(&text);
    let mut engine = engine(&device, &small, Settings::default());
    let mut session = engine.session().unwrap();
    let mut copies = engine.copies(&mut session, 2, TOKENS as u64).unwrap();
    copies
        .iter_mut()
        .zip([64, 128])
        .for_each(|(copy, position)| copy.position = position);
    for form in [Forms::STATE_JOINED, Forms::STATE_ROUNDED] {
        let options = Options {
            width: 256,
            forms: OPTIONS.forms | form,
            ..OPTIONS
        };
        engine.restart(&mut session, 0);
        for &token in &text[..11] {
            engine.step(&mut session, token).unwrap();
        }
        engine
            .prompt_with_copies(&mut session, &text[11..150], &options, &copies)
            .unwrap();
        let expected = finish(&mut engine, &mut session, &text[150..152], &options);
        for copy in copies.iter().rev() {
            engine
                .resume(&mut session, copy, &text[..copy.position], TOKENS as u64)
                .unwrap();
            let found = finish(
                &mut engine,
                &mut session,
                &text[copy.position..152],
                &options,
            );
            (0..2).for_each(|step| {
                assert_same(
                    &format!("{form:?} from {}, step {step}", copy.position),
                    &expected[step],
                    &found[step],
                )
            });
        }
    }
}

/// Past 2,051 tokens each row chooses the blocks that it reads, and neighbors read one
/// list. The copies are before that, at its start and after it, and the last row has no
/// neighbor. No cut may change a bit. The attention is the last block of the small model,
/// so what it gives shows only in the rows of the prompt itself.
#[test]
fn a_resumed_prompt_that_chooses_blocks_gives_the_rows_of_the_whole_prompt() {
    resumes_past_the_whole_history(OPTIONS, &[1984, 2048, 2052, 2056, 2116, 2180, 2224]);
}

/// The same with the default forms, whose copies stand at multiples of 64.
#[test]
fn a_resumed_prompt_in_the_default_forms_gives_the_rows_of_the_whole_prompt() {
    resumes_past_the_whole_history(BLOCKS, &[1984, 2048, 2112, 2176]);
}

fn resumes_past_the_whole_history(options: Options, positions: &[usize]) {
    const END: usize = 2231;
    let Some(device) = device() else { return };
    let text = text(END as u32);
    let mut engine = engine(&device, &Small::new(&text), Settings::default());
    let mut session = engine.session().unwrap();
    // The rows after the last block, from a position on, of a pass that starts at another.
    let rows =
        |engine: &mut Engine, session: &mut Session, start: usize, from: usize, width: usize| {
            let mut rows = Vec::new();
            let options = Options { width, ..options };
            engine
                .score_prompt(
                    session,
                    &text[start..],
                    &options,
                    from - start,
                    &mut |_, hidden, _| rows.push(bits(hidden)),
                )
                .unwrap();
            assert_eq!(rows.len(), END - from);
            rows
        };
    let expected = rows(&mut engine, &mut session, 0, positions[0], 512);
    let mut copies = engine
        .copies(&mut session, positions.len(), END as u64)
        .unwrap();
    copies
        .iter_mut()
        .zip(positions)
        .for_each(|(copy, &position)| copy.position = position);
    engine.restart(&mut session, 0);
    engine
        .prompt_with_copies(&mut session, &text, &options, &copies)
        .unwrap();
    // A copy goes back over what the one after it read.
    for &position in positions.iter().rev() {
        let copy = copies
            .iter()
            .find(|copy| copy.position == position)
            .unwrap();
        engine
            .resume(&mut session, copy, &text[..position], END as u64)
            .unwrap();
        let found = rows(&mut engine, &mut session, position, position, options.width);
        let changed = found
            .iter()
            .zip(&expected[position - positions[0]..])
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(changed, 0, "from {position}: rows with other bits");
    }
}

#[test]
fn copies_change_nothing_and_have_their_places() {
    let Some(device) = device() else { return };
    let text = text(TOKENS as u32);
    let small = Small::new(&text);
    let mut engine = engine(&device, &small, Settings::default());
    let mut session = engine.session().unwrap();
    let mut copies = engine
        .copies(&mut session, POSITIONS.len(), TOKENS as u64)
        .unwrap();
    copies
        .iter_mut()
        .zip(POSITIONS)
        .for_each(|(copy, position)| copy.position = position);
    let mut plain = engine.session().unwrap();
    let expected = finish(&mut engine, &mut plain, &text, &OPTIONS);
    engine
        .prompt_with_copies(&mut session, &text[..TOKENS - 2], &OPTIONS, &copies)
        .unwrap();
    let found = finish(&mut engine, &mut session, &text[TOKENS - 2..], &OPTIONS);
    (0..2).for_each(|step| assert_same("with copies", &expected[step], &found[step]));

    // A copy is taken at a multiple of four, within the prompt, and in order.
    for wrong in [[30, 64], [64, 60], [0, 64], [64, TOKENS + 4]] {
        engine.restart(&mut session, 0);
        copies
            .iter_mut()
            .zip(wrong)
            .for_each(|(copy, position)| copy.position = position);
        assert!(engine
            .prompt_with_copies(&mut session, &text, &OPTIONS, &copies[..2])
            .is_err());
        assert_eq!(session.tokens(), 0);
    }
    copies
        .iter_mut()
        .zip([60, 128])
        .for_each(|(copy, position)| copy.position = position);
    assert!(engine
        .prompt_with_copies(&mut session, &text, &BLOCKS, &copies[..2])
        .is_err());
}

struct Bench {
    device: Device,
    engine: Engine,
    options: Options,
}

impl Bench {
    /// Reads a prompt and gives a reply of some tokens. Returns the tokens that were
    /// reused, what the prompt left, and the text.
    fn turn(
        &mut self,
        conversation: &mut Conversation,
        prompt: Prompt<'_>,
        reply: usize,
    ) -> (usize, Left, Vec<u32>) {
        self.turn_without(conversation, prompt, reply, 0)
    }

    /// As `turn`, but the next prompt repeats all but the last `less` tokens of the text.
    fn turn_without(
        &mut self,
        conversation: &mut Conversation,
        prompt: Prompt<'_>,
        reply: usize,
        less: usize,
    ) -> (usize, Left, Vec<u32>) {
        let read = conversation
            .read(
                &self.device,
                &mut self.engine,
                &mut Nothing,
                prompt,
                &self.options,
            )
            .unwrap();
        let left = left(&mut self.engine, conversation.session().unwrap());
        let text = [prompt.tokens, &[read.best[0].id]].concat();
        let settings = sampler::Settings {
            temperature: 0.0,
            ..sampler::Settings::LAUNCH
        };
        let session = conversation.session().unwrap();
        let joined = Joined::new(&self.device, &mut self.engine, session, Nothing, settings)
            .unwrap()
            .after(read.unread);
        let asked = Reply {
            shape: Shape::new(0.0),
            costs: Costs::line(1.0, 0.1),
            repeatable: true,
            tokens: reply - 1,
            stops: Vec::new(),
        };
        let mut generation = Generation::start(joined, text, asked, Seeded::new(0)).unwrap();
        while generation.next_tokens().unwrap().is_some() {}
        let (joined, text, _) = generation.end_at(|text| text.len() - less).unwrap();
        drop(joined);
        conversation.end(text.clone());
        (read.reused, left, text)
    }
}

/// A text of 660 tokens and an engine for it.
fn bench() -> Option<(Bench, Vec<u32>)> {
    let device = device()?;
    let text = text(660);
    let engine = engine(&device, &Small::new(&text), Settings::default());
    Some((
        Bench {
            device,
            engine,
            options: BLOCKS,
        },
        text,
    ))
}

fn ask(tokens: &[u32], exact: bool) -> Prompt<'_> {
    Prompt {
        tokens,
        stable: &[300],
        exact,
        penalties: Penalties::NONE,
    }
}

/// A reply whose end the next prompt lacks leaves what a shorter reply leaves.
#[test]
fn a_reply_can_leave_out_the_last_token_that_it_read() {
    let Some((mut bench, text)) = bench() else {
        return;
    };
    let mut run = |reply, less| {
        let mut own = Conversation::new(1);
        let (_, _, replied) = bench.turn_without(&mut own, ask(&text[..310], false), reply, less);
        assert_eq!((replied.len(), own.text().len()), (310 + reply, 314));
        // It goes on with other tokens than the reply had.
        let next = [&replied[..314], &text[330..400]].concat();
        let (reused, left, again) = bench.turn(&mut own, ask(&next, false), 3);
        assert_eq!(reused, 314);
        (left, again)
    };
    let (short, less) = (run(5, 0), run(6, 2));
    assert!(short == less);
}

#[test]
fn a_conversation_goes_on_from_its_text() {
    let Some((mut bench, text)) = bench() else {
        return;
    };
    let mut own = Conversation::new(3);
    let (reused, _, replied) = bench.turn(&mut own, ask(&text[..310], false), 6);
    assert_eq!(
        (reused, replied.len(), own.copies().collect::<Vec<_>>()),
        (0, 316, vec![256])
    );

    // The next turn repeats the reply. All of it but its last token was read already.
    let next = [&replied[..], &text[320..400]].concat();
    let (reused, live, _) = bench.turn(&mut own, ask(&next, false), 3);
    assert_eq!(reused, 315);
    let mut control = bench.engine.session().unwrap();
    bench
        .engine
        .prompt_with_answer(&mut control, &replied[..310], &BLOCKS, &[])
        .unwrap();
    for &token in &replied[310..315] {
        bench.engine.step(&mut control, token).unwrap();
    }
    bench
        .engine
        .prompt_with_answer(&mut control, &next[315..], &BLOCKS, &[])
        .unwrap();
    assert_same("a live text", &left(&mut bench.engine, &mut control), &live);

    // An exact request goes back to what the first prompt left, before the replies.
    let (reused, exact, warm) = bench.turn(&mut own, ask(&next, true), 4);
    assert_eq!(reused, 256);
    let (reused, cold, fresh) = bench.turn(&mut Conversation::new(3), ask(&next, true), 4);
    assert_eq!((reused, &warm), (0, &fresh));
    assert_same("an exact request", &cold, &exact);
}

#[test]
fn a_conversation_goes_back_to_a_copy_or_starts_anew() {
    let Some((mut bench, text)) = bench() else {
        return;
    };
    let mut own = Conversation::new(3);
    let (reused, first, _) = bench.turn(&mut own, ask(&text[..310], false), 6);
    assert_eq!(reused, 0);

    // Another end, and then the first prompt once more.
    let other = [&text[..305], &text[400..460]].concat();
    let (reused, found, _) = bench.turn(&mut own, ask(&other, false), 2);
    let mut plain = Conversation::new(0);
    let (none, expected, _) = bench.turn(&mut plain, ask(&other, false), 2);
    assert_eq!((reused, none), (256, 0));
    assert_same("another end", &expected, &found);
    let (reused, again, _) = bench.turn(&mut own, ask(&text[..310], false), 2);
    assert_eq!(reused, 256);
    assert_same("the first prompt again", &first, &again);

    // Without copies the same text is read again, in the memory of the session.
    let (none, found, _) = bench.turn(&mut plain, ask(&other, false), 2);
    assert_eq!(none, 0);
    assert_same("no reuse", &expected, &found);

    // A reply that has not ended leaves nothing to go on from.
    own.read(
        &bench.device,
        &mut bench.engine,
        &mut Nothing,
        ask(&text[..310], false),
        &BLOCKS,
    )
    .unwrap();
    let (reused, found, _) = bench.turn(&mut own, ask(&text[..310], false), 2);
    assert_eq!(reused, 0);
    assert_same("after an error", &first, &found);
}

/// A prompt without a copy leaves the memory of one for the next prompt, and what an
/// earlier text left in it does not show.
#[test]
fn a_short_prompt_keeps_the_memory_of_one_copy() {
    let Some((mut bench, text)) = bench() else {
        return;
    };
    let mut own = Conversation::new(1);
    bench.turn(&mut own, ask(&text[..310], false), 2);
    assert_eq!((own.copies().count(), own.held()), (1, 1));
    bench.turn(&mut own, ask(&text[500..600], false), 2);
    assert_eq!((own.copies().count(), own.held()), (0, 1));

    let first = [&text[100..400], &text[..10]].concat();
    let next = [&first[..305], &text[400..460]].concat();
    bench.turn(&mut own, ask(&first, false), 2);
    assert_eq!((own.copies().count(), own.held()), (1, 1));
    let (reused, found, _) = bench.turn(&mut own, ask(&next, false), 2);
    let (none, expected, _) = bench.turn(&mut Conversation::new(0), ask(&next, false), 2);
    assert_eq!((reused, none), (256, 0));
    assert_same("a copy in used memory", &expected, &found);
}

#[test]
fn penalties_count_the_text_that_was_there_already_and_end_with_the_request() {
    let Some((mut bench, text)) = bench() else {
        return;
    };
    let some = Penalties {
        presence: 0.5,
        frequency: 0.25,
        repetition: 1.5,
    };
    let next = [&text[..305], &text[400..460]].concat();
    let with = Prompt {
        penalties: some,
        ..ask(&next, true)
    };
    let (_, plain, _) = bench.turn(&mut Conversation::new(3), ask(&next, true), 4);
    let (_, cold, replied) = bench.turn(&mut Conversation::new(3), with, 4);
    assert!(
        cold != plain,
        "the penalties change no score, so this test shows nothing"
    );

    let mut own = Conversation::new(3);
    bench.turn(
        &mut own,
        Prompt {
            penalties: some,
            ..ask(&text[..310], false)
        },
        6,
    );
    let (reused, warm, again) = bench.turn(&mut own, with, 4);
    assert_eq!((reused, &again), (256, &replied));
    assert_same("with penalties", &cold, &warm);
    let (reused, after, _) = bench.turn(&mut own, ask(&next, true), 4);
    assert_eq!(reused, 256);
    assert_same("without them again", &plain, &after);
}

/// The first mix product of a prompt of few tokens adds in another order. An exact
/// request reads its last tokens as the whole prompt would, however few they are.
#[test]
fn the_few_tokens_after_a_copy_have_the_bits_of_a_whole_prompt() {
    let Some((mut bench, text)) = bench() else {
        return;
    };
    bench.options.few = Few {
        tokens: 110,
        ..Few::BEST
    };
    let next = [&text[..305], &text[400..455]].concat();
    let (_, cold, _) = bench.turn(&mut Conversation::new(3), ask(&next, true), 2);
    let mut own = Conversation::new(3);
    let mut again = |exact| {
        bench.turn(&mut own, ask(&text[..310], false), 2);
        bench.turn(&mut own, ask(&next, exact), 2)
    };
    let (reused, found, _) = again(true);
    assert_eq!(reused, 256);
    assert_same("an exact request", &cold, &found);
    // Another request takes the form of few tokens, which is faster.
    let (reused, found, _) = again(false);
    assert_eq!(reused, 256);
    assert!(
        found != cold,
        "the form of few tokens rounds as the other one, so this test shows nothing"
    );
}
