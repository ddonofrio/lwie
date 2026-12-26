//! The speculation loop over the engine, on the small made model.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/expected.rs"]
mod expected;
#[path = "fixtures/small.rs"]
mod small;
#[path = "../examples/speculate/profile.rs"]
mod profile;

use expected::{Expected, Found};
use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::engine::{self, Engine, Session};
use lwie_qwen4_metal::expert_step;
use lwie_qwen4_metal::metal::{Command, Device, View, HARDWARE};
use lwie_qwen4_metal::output::sampler::Settings;
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::qwen4::WIDTH;
use lwie_qwen4_metal::reference::KeyValues;
use lwie_qwen4_metal::speculation::{
    read_prompt, Costs, Counts, Cycle, Generation, Guesser, Guesses, Joined, Lattice, Nothing, Reply, Seeded, Shape, CANDIDATES,
    LEVELS, SIZES,
};
use small::{Small, BLOCKS, CAPTURES};
use std::io;

const PROMPT: [u32; 11] = [11, 4095, 11, 4095, 7, 90, 5, 0, 2048, 11, 7];
const COUNT: usize = 48;
/// That of `tests/verify.rs`, which shows that a stage without its output is far above it.
const LIMIT: f64 = 3e-2;
const GREEDY: Settings = Settings { temperature: 0.0, ..Settings::LAUNCH };

/// Guesses a known text, but gives another token the first place at every third
/// position. The right one is then the second child, on a branch of its own.
#[derive(Clone)]
struct Told {
    text: Vec<u32>,
    known: usize,
    /// Tokens whose rows it was given.
    read: usize,
    /// Tokens of the text that it was told.
    followed: usize,
}

impl Told {
    fn new(text: &[u32]) -> Self {
        Self { text: text.to_vec(), known: 0, read: 0, followed: 0 }
    }
}

impl Guesser for Told {
    fn follow(&mut self, text: &[u32], best: &[Vec<Candidate>]) {
        // The first cycle has no pass before it. Later each new token was among the
        // best ones after a row.
        assert_eq!(best.is_empty(), self.followed == 0);
        if self.followed > 0 {
            assert!(self.followed < text.len());
            assert!(text[self.followed..].iter().all(|&token| best.iter().flatten().any(|one| one.id == token)));
        }
        self.followed = text.len();
    }

    fn encode(&mut self, command: &mut Command, text: &[u32], captures: &View, rows: &[usize]) -> io::Result<()> {
        assert_eq!(self.followed, text.len(), "the text comes before the run");
        self.known = text.len();
        self.read(command, text.len() - 1, captures, rows)
    }

    fn read(&mut self, _: &mut Command, known: usize, _: &View, rows: &[usize]) -> io::Result<()> {
        self.read += rows.len();
        assert_eq!(self.read, known, "every row comes once");
        Ok(())
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        let mut ids = [[0; CANDIDATES]; LEVELS];
        let mut scores = vec![0.0; Lattice::SCORES];
        for (level, ids) in ids.iter_mut().enumerate() {
            let position = self.known + level;
            let right = self.text.get(position).copied().unwrap_or(0);
            let place = usize::from(position.is_multiple_of(3));
            *ids = std::array::from_fn(|candidate| (right + ((candidate + CANDIDATES - place) % CANDIDATES) as u32) % small::VOCABULARY);
            for (index, score) in scores[level * CANDIDATES * CANDIDATES..][..CANDIDATES * CANDIDATES].iter_mut().enumerate() {
                *score = -((index % CANDIDATES) as f32);
            }
        }
        Ok(Guesses { ids, scores })
    }
}

fn plain(engine: &mut Engine, count: usize) -> Vec<u32> {
    let mut session = engine.session().unwrap();
    let mut text = PROMPT.to_vec();
    let mut best = Vec::new();
    for token in PROMPT {
        best = engine.step(&mut session, token).unwrap().best;
    }
    for _ in 0..count {
        text.push(best[0].id);
        best = engine.step(&mut session, best[0].id).unwrap().best;
    }
    text
}

struct Given {
    text: Vec<u32>,
    counts: Counts,
    cycles: Vec<Cycle>,
    /// What a step from the state that the cycles left says after the text.
    after: Vec<Candidate>,
}

fn reply(device: &Device, engine: &mut Engine, mut guesser: impl Guesser, sampler: Settings, seed: u64) -> Given {
    let mut session = engine.session().unwrap();
    let best = read_prompt(device, engine, &mut session, &mut guesser, &PROMPT, None, &[]).unwrap();
    let text = [&PROMPT[..], &[best[0].id]].concat();
    // Rows are cheap, so a cycle takes as many as the tree has.
    let costs = Costs::line(1e-6, 0.1);
    let shape = Shape::new(sampler.temperature);
    let reply = Reply { shape, costs, repeatable: true, tokens: COUNT - 1, stops: Vec::new() };
    let mut joined = Joined::new(device, engine, &mut session, guesser, sampler).unwrap();
    joined.record();
    let mut generation = Generation::start(joined, text, reply, Seeded::new(seed)).unwrap();
    while let Some(tokens) = generation.next_tokens().unwrap() {
        assert!(!tokens.is_empty());
    }
    let (joined, text, counts) = generation.end().unwrap();
    assert_eq!(joined.spent().repeated, 0);
    let cycles = joined.cycles();
    timeline_is_whole(&cycles, &counts);
    // The last token of a reply was never read.
    assert_eq!((text.len(), session.tokens() as usize), (PROMPT.len() + COUNT, PROMPT.len() + COUNT - 1));

    let after = engine.step(&mut session, *text.last().unwrap()).unwrap().best;
    Given { text, counts, cycles, after }
}

/// The first step of an engine, which misses every expert.
fn a_step_notes_when_the_host_works(engine: &mut Engine) {
    let mut session = engine.session().unwrap();
    engine.form.clocked = true;
    let stepped = engine.step(&mut session, PROMPT[0]).unwrap();
    engine.form.clocked = false;
    let clock = stepped.clock.unwrap();
    assert!(clock.began <= clock.encoded && clock.encoded <= clock.ready, "{clock:?}");
    assert!(stepped.waits > 0 && clock.served.len() == stepped.waits, "{clock:?}");
    let (first, last) = (stepped.times[0], stepped.times[stepped.times.len() - 1]);
    let mut before = first.start;
    for (start, end) in clock.served {
        assert!(before <= start && start < end && end <= last.end);
        before = end;
    }
    assert_eq!(engine.step(&mut session, PROMPT[1]).unwrap().clock, None);
}

/// The host's spans fill each cycle, the cycles follow each other, and every
/// command and wait lies inside its own.
fn timeline_is_whole(cycles: &[Cycle], counts: &Counts) {
    assert_eq!(cycles.len() as u64, counts.cycles);
    assert_eq!(cycles.iter().map(|cycle| cycle.kept.len() as u64).sum::<u64>(), counts.tokens);
    assert_eq!(cycles.iter().map(|cycle| cycle.tokens.len() as u64).sum::<u64>(), counts.rows);
    assert_eq!(cycles.iter().map(|cycle| cycle.missing as u64).sum::<u64>(), counts.missing_experts);
    assert!(cycles.windows(2).all(|pair| pair[0].span.1 == pair[1].span.0));
    for cycle in cycles {
        let mut at = cycle.span.0;
        for (doing, (start, end)) in &cycle.host {
            assert!(*start == at && end > start, "{doing:?} in {cycle:?}");
            at = *end;
        }
        assert_eq!(at, cycle.span.1);
        assert_eq!(cycle.served.len(), cycle.waits);
        assert!(!cycle.draft.is_empty() && !cycle.pass.is_empty());
        for (start, end) in cycle.draft.iter().chain(&cycle.pass).chain(&cycle.served) {
            assert!(cycle.span.0 <= *start && start <= end && *end <= cycle.span.1, "{cycle:?}");
        }
    }
}

/// The rows that a reply kept, one for each token of its text.
#[derive(Default)]
struct Rows {
    captures: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    scores: Vec<f32>,
    experts: Vec<Vec<u32>>,
    routed: Vec<Vec<f32>>,
}

impl Rows {
    /// Adds a row of the last pass, which captured it at `place`.
    fn push(&mut self, engine: &Engine, session: &Session, row: usize, place: usize) {
        self.captures.resize(CAPTURES.len(), Vec::new());
        self.experts.resize(BLOCKS, Vec::new());
        self.routed.resize(BLOCKS, Vec::new());
        let width = WIDTH as usize;
        for (block, all) in self.captures.iter_mut().enumerate() {
            // SAFETY: the pass has ended.
            all.extend(unsafe { session.captures().read::<f32>((place * CAPTURES.len() + block) * width, width) });
        }
        for block in 0..BLOCKS {
            // SAFETY: the pass has ended, and each block has a scratch of its own.
            let (experts, routed) = unsafe { (engine.experts().routes(block, row + 1).0, engine.experts().scores(block, row + 1)) };
            self.experts[block].extend(&experts[experts.len() / (row + 1) * row..]);
            self.routed[block].extend(&routed[routed.len() / (row + 1) * row..]);
        }
        self.hidden.extend(engine.hidden_after(row));
        self.scores.extend(engine.scores_after(row));
    }
}

/// Runs the passes of a reply at temperature 0 again, from the token `next` after the
/// prompt, and adds the kept rows. Every token of `text` has to be the best one of the
/// row before it. Gives the last one, which no pass read.
fn run_again(device: &Device, engine: &mut Engine, session: &mut Session, (text, mut next): (&[u32], u32), cycles: &[Cycle], rows: &mut Rows) -> u32 {
    let mut at = PROMPT.len();
    for cycle in cycles {
        let best = engine.verify(session, &cycle.tokens, &cycle.parents).unwrap().best;
        for &row in &cycle.kept {
            assert_eq!((cycle.tokens[row], text[at]), (next, next), "position {at}");
            rows.push(engine, session, row, row);
            next = best[row][0].id;
            at += 1;
        }
        let mut command = device.command().unwrap();
        // SAFETY: the command ends here, before another pass.
        unsafe { engine.keep(&mut command, session, &cycle.kept).unwrap() };
        command.commit().wait().unwrap();
    }
    assert_eq!((at + 1, text[at]), (text.len(), next));
    next
}

/// Runs the passes of a reply at temperature 0 again. Every token has to be the best
/// one of the row before it, and the kept rows have to be those of the scalar
/// reference after the same text. Plain steps are no measure for them: the recurrent
/// step sums the rows of a tree in another order, and the last bits can swap two
/// experts with almost the same score, which moves the rows of all later tokens.
fn is_right(device: &Device, engine: &mut Engine, small: &Small, given: &Given) {
    let Given { text, cycles, after, .. } = given;
    let (mut session, mut rows, mut next) = (engine.session().unwrap(), Rows::default(), 0);
    for &token in &PROMPT {
        let place = Session::place(session.tokens());
        next = engine.step(&mut session, token).unwrap().best[0].id;
        rows.push(engine, &session, 0, place);
    }
    let next = run_again(device, engine, &mut session, (text, next), cycles, &mut rows);
    let place = Session::place(session.tokens());
    assert_eq!(engine.step(&mut session, next).unwrap().best, *after, "the reply left another state");
    rows.push(engine, &session, 0, place);

    let Rows { captures, hidden, scores, experts, routed } = &rows;
    let mut expected = Expected::new(small.reference(), text, &CAPTURES);
    expected.limit = LIMIT;
    assert!(expected.agrees(Found { experts, routed, captures, hidden, scores }));
}

/// One test, because the model takes a while to write.
#[test]
fn replies_follow_the_plain_steps() {
    let small = Small::new(&PROMPT);
    let device = Device::open().unwrap();
    // Otherwise a pass of three rows also rounds to BF16, and swaps experts more often.
    // Each block keeps its routes, so that the test can read them.
    let experts = expert_step::Options { scratches: BLOCKS, ..expert_step::Options::default() };
    let mut engine = small::engine(&device, &small, engine::Settings { registers: true, experts, ..Default::default() });
    a_step_notes_when_the_host_works(&mut engine);
    let expected = plain(&mut engine, COUNT);

    // Without guesses every pass has one row, as a plain step.
    let given = reply(&device, &mut engine, Nothing, GREEDY, 0);
    is_right(&device, &mut engine, &small, &given);
    let counts = given.counts;
    assert_eq!((counts.cycles, counts.rows), (COUNT as u64 - 1, COUNT as u64 - 1));

    // Two tokens that are nearly tied can change places, and the guesses are wrong from
    // there on. The next reply then gets the text of this one to guess from.
    let (mut known, mut tries) = (expected, 0);
    let (known, cycles) = loop {
        let given = reply(&device, &mut engine, Told::new(&known), GREEDY, 0);
        is_right(&device, &mut engine, &small, &given);
        let Given { text, counts, cycles, .. } = given;
        assert!(counts.rows > 2 * counts.cycles, "the cycles had trees: {counts:?}");
        let same = text.iter().zip(&known).take_while(|(own, known)| own == known).count();
        let mut at = PROMPT.len() + 1;
        let right: Vec<_> = cycles.iter().map(|cycle| cycle.kept.len()).take_while(|kept| {
            at += kept;
            at <= same
        }).collect();
        eprintln!("the reply and the guessed text share {same} of {} tokens", text.len());
        if right.len() >= 4 && right.iter().sum::<usize>() >= 3 * right.len() {
            break (known, cycles);
        }
        tries += 1;
        assert!(tries < 4, "right guesses stay: {right:?}, {same} equal tokens, {counts:?}");
        known = text;
    };

    // Wrong guesses change the rows of a pass, and the text stays right.
    let wrong: Vec<_> = known.iter().map(|token| (token + 100) % small::VOCABULARY).collect();
    let given = reply(&device, &mut engine, Told::new(&wrong), GREEDY, 0);
    is_right(&device, &mut engine, &small, &given);

    // A seed repeats its reply.
    let sampled = [3, 3, 4].map(|seed| reply(&device, &mut engine, Told::new(&known), Settings::LAUNCH, seed));
    assert_eq!(sampled[0].text, sampled[1].text);
    assert_eq!(sampled[0].counts.rows, sampled[1].counts.rows);
    assert_ne!(sampled[0].text, sampled[2].text);

    // The recorded passes give the reply again, and every way to run them the same scores.
    let from = cycles.len() - 2;
    let guesser = Told::new(&known);
    let replayed = profile::replay(&device, &mut engine, guesser, &PROMPT, &cycles, from..cycles.len(), true).unwrap();
    assert_eq!(replayed.len(), 2);
    for (line, cycle) in replayed.iter().zip(&cycles[from..]) {
        let runs = line["runs"].as_array().unwrap();
        let rows: Vec<_> = runs.iter().map(|run| run["rows"].as_u64().unwrap() as usize).collect();
        let smaller = SIZES.into_iter().filter(|&size| size < cycle.tokens.len());
        assert_eq!(rows, smaller.chain([cycle.tokens.len()]).collect::<Vec<_>>());
        assert!(runs.iter().all(|run| run["fused"]["missing"] == 0 && run["again"]["missing"] == 0));
    }
}

/// The prompt pass gives the draft each row of its window once, and the reply goes on
/// from what the pass left: its rows are those of the scalar reference.
#[test]
fn a_reply_goes_on_from_the_prompt_pass() {
    const TOKENS: usize = 12;
    // The rows are up to 9.1e-3 off in the emulation, and 2.7e-2 with the experts that
    // plain steps take for the prompt.
    const LIMIT: f64 = 1.5e-2;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let small = Small::new(&PROMPT);
    let mut engine = small::engine(&device, &small, engine::Settings {
        registers: true, experts: expert_step::Options { scratches: BLOCKS, ..Default::default() }, ..Default::default()
    });
    let options = |window| Options { width: 64, group: 1, rooms: 2, borrow: false, window, ..Options::default() };

    let mut session = engine.session().unwrap();
    let mut best = read_prompt(&device, &mut engine, &mut session, &mut Nothing, &PROMPT, Some(&options(1)), &[]).unwrap();
    let mut expected = PROMPT.to_vec();
    for _ in 0..TOKENS {
        expected.push(best[0].id);
        best = engine.step(&mut session, best[0].id).unwrap().best;
    }

    // The second window begins after the start of the prompt.
    for window in [2048, 7] {
        // Passes of several rows round the state in another way than plain steps, and the two
        // best tokens can be 2e-3 apart. After such a swap the guesses are wrong, so the
        // reply runs a second time with its own text to guess from. That is also the check
        // that guesses change no token.
        let mut known = expected.clone();
        let counts = (0..2).find_map(|_| {
            let mut session = engine.session().unwrap();
            let mut guesser = Told { read: (PROMPT.len() - 1).saturating_sub(window), ..Told::new(&known) };
            let best = read_prompt(&device, &mut engine, &mut session, &mut guesser, &PROMPT, Some(&options(window)), &[]).unwrap();
            assert_eq!((guesser.read, session.tokens() as usize), (PROMPT.len(), PROMPT.len()));
            let reply = Reply {
                shape: Shape::new(0.0), costs: Costs::line(1e-6, 0.1), repeatable: true,
                tokens: TOKENS - 1, stops: Vec::new(),
            };
            let mut joined = Joined::new(&device, &mut engine, &mut session, guesser, GREEDY).unwrap();
            joined.record();
            let mut generation = Generation::start(joined, [&PROMPT[..], &[best[0].id]].concat(), reply, Seeded::new(0)).unwrap();
            while generation.next_tokens().unwrap().is_some() {}
            let (joined, text, counts) = generation.end().unwrap();
            let cycles = joined.cycles();

            // The prompt pass and plain steps can take different experts by rounding, so the
            // reference takes those of the pass. It leaves out the last block, which no later
            // row reads.
            let (mut session, mut rows) = (engine.session().unwrap(), Rows::default());
            let (last, before) = PROMPT.split_last().unwrap();
            let read = engine.prompt(&mut session, before, &Options { checks: true, ..options(window) }).unwrap();
            let next = engine.step(&mut session, *last).unwrap().best[0].id;
            rows.push(&engine, &session, 0, Session::place(session.tokens() - 1));
            run_again(&device, &mut engine, &mut session, (&text, next), &cycles, &mut rows);

            // The last token has no row.
            let text_read = &text[..text.len() - 1];
            let reference = small.reference();
            let mut experts = reference.run(text_read, KeyValues::Int8, &[]).unwrap().experts;
            let used = experts[0].len() / text_read.len();
            for (block, all) in experts.iter_mut().enumerate() {
                if let Some(chosen) = read.chosen.get(block) {
                    all[..chosen.len()].copy_from_slice(chosen);
                }
                all[before.len() * used..].copy_from_slice(&rows.experts[block]);
            }
            let run = reference.run_through(text_read, KeyValues::Int8, &[], &experts, |_| Ok(())).unwrap();
            let mut report = Report::default();
            report.compare_rounded("rows of the head after the prompt pass", LIMIT, &run.hidden[before.len() * WIDTH as usize..], &rows.hidden);
            println!("{report}");
            assert!(report.passed());
            let same = text == known;
            known = text;
            same.then_some(counts)
        }).expect("right guesses give the reply its own text again");
        assert!(counts.tokens >= 3 * counts.cycles, "right guesses stay: {counts:?}");
    }
}
