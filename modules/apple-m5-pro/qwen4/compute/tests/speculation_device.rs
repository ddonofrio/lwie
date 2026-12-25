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
use lwie_qwen4_metal::expert_step::{Mechanism, Options as Experts};
use lwie_qwen4_metal::handoff::POLLS;
use lwie_qwen4_metal::metal::{Command, Device, View, HARDWARE};
use lwie_qwen4_metal::output::sampler::Settings;
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::qwen4::WIDTH;
use lwie_qwen4_metal::reference::KeyValues;
use lwie_qwen4_metal::speculation::{
    self, read_prompt, Costs, Counts, Cycle, Engine as _, Generation, Guesser, Guesses, Joined, Later, Lattice, Nothing, Reply, Seeded,
    Shape, Share, Spent, CANDIDATES, LEVELS, SIZES,
};
use small::{Small, BLOCKS, CAPTURES};
use std::cell::RefCell;
use std::io;
use std::rc::Rc;
use std::time::Instant;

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
    /// Requests that it answers before one fails.
    answers: usize,
    /// Tokens of the text that it was told.
    followed: usize,
}

impl Told {
    fn new(text: &[u32]) -> Self {
        Self { text: text.to_vec(), known: 0, read: 0, followed: 0, answers: usize::MAX }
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

    fn later(&self) -> io::Result<Option<Later>> {
        Ok(Some(Later::default()))
    }

    fn encode_later(&mut self, _: &mut Command, _: &[u32], _: &View, _: usize) -> io::Result<()> {
        Ok(())
    }

    fn request(&mut self, text: &[u32], rows: &[usize]) -> io::Result<Option<Vec<u32>>> {
        self.answers = self.answers.checked_sub(1).ok_or_else(|| io::Error::other("no answer"))?;
        assert_eq!(self.followed, text.len(), "the text comes before the run");
        self.known = text.len();
        self.read += rows.len();
        assert_eq!(self.read, text.len() - 1, "every row comes once");
        Ok(Some(Vec::new()))
    }
}

/// The rows of some tokens, one after another.
#[derive(Clone, PartialEq)]
struct Rows {
    captures: Vec<Vec<f32>>,
    hidden: Vec<f32>,
    scores: Vec<f32>,
    experts: Vec<Vec<u32>>,
    routed: Vec<Vec<f32>>,
}

impl Rows {
    fn new() -> Self {
        Self {
            captures: vec![Vec::new(); CAPTURES.len()], hidden: Vec::new(), scores: Vec::new(),
            experts: vec![Vec::new(); BLOCKS], routed: vec![Vec::new(); BLOCKS],
        }
    }

    /// Adds a row of the last pass, which captured it at `place`.
    fn read(&mut self, engine: &Engine, session: &Session, row: usize, place: usize) {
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

    fn extend(&mut self, more: &Self) {
        self.captures.iter_mut().zip(&more.captures).for_each(|(all, more)| all.extend(more));
        self.experts.iter_mut().zip(&more.experts).for_each(|(all, more)| all.extend(more));
        self.routed.iter_mut().zip(&more.routed).for_each(|(all, more)| all.extend(more));
        self.hidden.extend(&more.hidden);
        self.scores.extend(&more.scores);
    }
}

/// The loop's engine, which also keeps the rows that stay, as the passes gave them.
struct Watched<'a, G: Guesser> {
    joined: Joined<'a, G>,
    /// The rows of the last pass.
    pass: Vec<Rows>,
    /// The caller has them too, for a loop that it drops.
    stayed: Rc<RefCell<Rows>>,
}

impl<'a, G: Guesser> Watched<'a, G> {
    fn new(joined: Joined<'a, G>) -> Self {
        Self { joined, pass: Vec::new(), stayed: Rc::new(RefCell::new(Rows::new())) }
    }

    fn keep(&mut self, kept: &[usize]) {
        kept.iter().for_each(|&row| self.stayed.borrow_mut().extend(&self.pass[row]));
        self.pass.clear();
    }
}

impl<G: Guesser> speculation::Engine for Watched<'_, G> {
    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        self.joined.draft(text, kept)
    }

    fn prepare(&mut self, size: usize) -> io::Result<()> {
        self.joined.prepare(size)
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        self.joined.guesses()
    }

    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()> {
        self.pass = vec![Rows::new(); tokens.len()];
        self.joined.verify(tokens, parents)
    }

    fn finish(&mut self) -> io::Result<u64> {
        let missing = self.joined.finish()?;
        let (engine, session) = self.joined.parts()?;
        self.pass.iter_mut().enumerate().for_each(|(row, rows)| rows.read(engine, session, row, row));
        Ok(missing)
    }

    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        self.joined.odds(row)
    }

    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        self.joined.settle(kept)
    }

    fn whole(&self) -> bool {
        speculation::Engine::whole(&self.joined)
    }

    fn abandon(&mut self) -> io::Result<()> {
        self.joined.abandon()
    }
}

/// How the cycles reach the device.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Way {
    /// Each command after the results of the one before.
    Plain,
    /// The same, with the choice of rows of `Ahead`.
    Whole,
    /// Each command before its turn. The looks of the gates of the draft, of the
    /// pass and of its n-gram rows, before they give up.
    Ahead([u32; 3]),
}

const PATIENT: Way = Way::Ahead([POLLS; 3]);

fn join<'a, G: Guesser>(device: &Device, engine: &'a mut Engine, session: &'a mut Session, guesser: G, sampler: Settings, way: Way) -> Joined<'a, G> {
    let joined = Joined::new(device, engine, session, guesser, sampler).unwrap();
    match way {
        Way::Plain => joined,
        Way::Whole => joined.whole(),
        Way::Ahead(patience) => {
            let mut joined = joined.ahead().unwrap();
            joined.set_patience(patience);
            joined
        }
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

struct Said {
    text: Vec<u32>,
    counts: Counts,
    spent: Spent,
    cycles: Vec<Cycle>,
    /// One for each token of the text. The last one comes from a step after the
    /// cycles, which goes on from the state that they left.
    rows: Rows,
}

fn reply(device: &Device, engine: &mut Engine, guesser: impl Guesser, sampler: Settings, seed: u64, way: Way) -> Said {
    reply_of(device, engine, guesser, sampler, seed, (&PROMPT, None, Shape::new(sampler.temperature)), way)
}

/// `first` is the token after the prompt, if not the model's best.
fn reply_of(
    device: &Device, engine: &mut Engine, mut guesser: impl Guesser, sampler: Settings, seed: u64,
    (prompt, first, shape): (&[u32], Option<u32>, Shape), way: Way,
) -> Said {
    let mut session = engine.session().unwrap();
    let best = read_prompt(device, engine, &mut session, &mut guesser, prompt, None, &[]).unwrap();
    let text = [prompt, &[first.unwrap_or(best[0].id)]].concat();
    // Rows are cheap, so a cycle takes as many as the tree has.
    let costs = Costs::line(1e-6, 0.1);
    let reply = Reply { shape, costs, repeatable: true, tokens: COUNT - 1, stops: Vec::new() };
    let mut joined = join(device, engine, &mut session, guesser, sampler, way);
    joined.record();
    let mut generation = Generation::start(Watched::new(joined), text, reply, Seeded::new(seed)).unwrap();
    while let Some(tokens) = generation.next_tokens().unwrap() {
        assert!(!tokens.is_empty());
    }
    let (Watched { joined, stayed, .. }, text, counts) = generation.end().unwrap();
    let spent = joined.spent();
    assert_eq!(spent.repeated, 0);
    let cycles = joined.cycles();
    if matches!(way, Way::Ahead(_)) {
        assert!(cycles.is_empty());
    } else {
        timeline_is_whole(&cycles, &counts);
    }
    // The last token of a reply was never read.
    assert_eq!((text.len(), session.tokens() as usize), (prompt.len() + COUNT, prompt.len() + COUNT - 1));

    let rows = with_ends(engine, &mut session, prompt, &stayed.borrow(), *text.last().unwrap());
    Said { text, counts, spent, cycles, rows }
}

/// The rows of a prompt that plain steps read, those that `stayed` after it, and that
/// of one more step with `last`.
fn with_ends(engine: &mut Engine, session: &mut Session, prompt: &[u32], stayed: &Rows, last: u32) -> Rows {
    let mut end = Rows::new();
    let place = Session::place(session.tokens());
    engine.step(session, last).unwrap();
    end.read(engine, session, 0, place);
    // These steps come last, because they bring experts into the store.
    let (mut rows, mut again) = (Rows::new(), engine.session().unwrap());
    for &token in prompt {
        let place = Session::place(again.tokens());
        engine.step(&mut again, token).unwrap();
        rows.read(engine, &again, 0, place);
    }
    rows.extend(stayed);
    rows.extend(&end);
    rows
}

/// Ends `text` with its last token as the reply's first, so guesses copied from it start
/// at once.
fn copying(text: &[u32]) -> (&[u32], Option<u32>, Shape) {
    let (last, prompt) = text.split_last().unwrap();
    (prompt, Some(*last), Shape { lookup: Some(3), trust: 0.0, ..Shape::new(0.0) })
}

/// The rows are those of the scalar reference after the same text. Plain steps are no
/// measure for them: passes of other sizes round in other ways, which can swap two
/// experts with almost the same score, and that moves the rows of all later tokens.
fn is_right(small: &Small, text: &[u32], rows: &Rows) {
    let Rows { captures, hidden, scores, experts, routed } = rows;
    let mut expected = Expected::new(small.reference(), text, &CAPTURES);
    expected.limit = LIMIT;
    assert!(expected.agrees(Found { experts, routed, captures, hidden, scores }));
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

/// Every token of a reply at temperature 0 after the first is the best one of the row
/// before it, and the rows are right.
fn is_greedy(small: &Small, Said { text, rows, .. }: &Said) {
    best_of_its_row(text, rows, COUNT);
    is_right(small, text, rows);
}

/// Each of the last `count` tokens after the first of them is the best of the row before it.
fn best_of_its_row(text: &[u32], rows: &Rows, count: usize) {
    for (at, scores) in rows.scores.chunks(small::VOCABULARY as usize).enumerate().take(text.len() - 1).skip(text.len() - count) {
        let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(scores[text[at + 1] as usize], best, "position {}", at + 1);
    }
}

/// A pass of 16 rows whose rows all stay, as a long copied run gives. No reply above
/// keeps more than the draft's levels.
fn a_whole_pass_stays(device: &Device, engine: &mut Engine, small: &Small, text: &[u32]) {
    let (known, end) = (20, 36);
    let mut told = Told::new(text);
    let mut session = engine.session().unwrap();
    read_prompt(device, engine, &mut session, &mut told, &text[..known], None, &[]).unwrap();
    let mut joined = Watched::new(Joined::new(device, engine, &mut session, told, GREEDY).unwrap());
    let kept: Vec<_> = (0..end - known).collect();
    let chain: Vec<_> = kept.iter().map(|row| row.checked_sub(1)).collect();
    joined.draft(&text[..=known], &[]).unwrap();
    joined.guesses().unwrap();
    joined.verify(&text[known..end], &chain).unwrap();
    joined.finish().unwrap();
    joined.draft(&text[..=end], &kept).unwrap();
    joined.guesses().unwrap();
    joined.verify(&text[end..=end], &[None]).unwrap();
    joined.finish().unwrap();
    joined.settle(&[0]).unwrap();
    let stayed = joined.stayed.clone();
    drop(joined);
    assert_eq!(session.tokens() as usize, end + 1);

    let rows = with_ends(engine, &mut session, &text[..known], &stayed.borrow(), text[end + 1]);
    is_right(small, &text[..end + 2], &rows);
}

/// One test, because the model takes a while to write.
#[test]
fn replies_follow_the_plain_steps() {
    let small = Small::new(&PROMPT);
    let device = Device::open().unwrap();
    // Otherwise a pass of three rows also rounds to BF16, and swaps experts more often.
    let mut engine = small::engine(&device, &small, settings(true));
    a_step_notes_when_the_host_works(&mut engine);
    let expected = plain(&mut engine, COUNT);

    // Without guesses every pass has one row, as a plain step.
    let said = reply(&device, &mut engine, Nothing, GREEDY, 0, Way::Plain);
    is_greedy(&small, &said);
    let counts = said.counts;
    assert_eq!((counts.cycles, counts.rows), (COUNT as u64 - 1, COUNT as u64 - 1));

    let said = reply(&device, &mut engine, Told::new(&expected), GREEDY, 0, Way::Plain);
    is_greedy(&small, &said);
    let Said { text, counts, cycles, .. } = said;
    assert!(counts.rows > 2 * counts.cycles, "the cycles had trees: {counts:?}");
    // Two tokens that are nearly tied can change places, and the guesses are wrong from there on.
    let same = text.iter().zip(&expected).take_while(|(own, plain)| own == plain).count();
    let mut at = PROMPT.len() + 1;
    let right: Vec<_> = cycles.iter().map(|cycle| cycle.kept.len()).take_while(|kept| {
        at += kept;
        at <= same
    }).collect();
    eprintln!("the reply and the plain steps share {same} of {} tokens", text.len());
    assert!(right.len() >= 4 && right.iter().sum::<usize>() >= 3 * right.len(), "right guesses stay: {right:?}, {same} equal tokens, {counts:?}");

    // Wrong guesses change the rows of a pass, and the text stays right.
    let wrong: Vec<_> = expected.iter().map(|token| (token + 100) % small::VOCABULARY).collect();
    is_greedy(&small, &reply(&device, &mut engine, Told::new(&wrong), GREEDY, 0, Way::Plain));

    a_whole_pass_stays(&device, &mut engine, &small, &expected);

    // Guesses copied from a prompt that repeats, beside the draft's and without them.
    // This model does not go on with them, so the pass above stands for kept ones.
    let twice = [PROMPT; 2].concat();
    let copying = copying(&twice);
    let said = reply_of(&device, &mut engine, Told::new(&wrong), GREEDY, 0, copying, Way::Plain);
    is_greedy(&small, &said);
    let counts = said.counts;
    assert!(counts.matches > 0, "{counts:?}");
    let said = reply_of(&device, &mut engine, Nothing, GREEDY, 0, copying, Way::Plain);
    is_greedy(&small, &said);
    let counts = said.counts;
    assert!(counts.matches > 0 && counts.rows > counts.cycles, "{counts:?}");

    // A seed repeats its reply.
    let sampled = [3, 3, 4].map(|seed| reply(&device, &mut engine, Told::new(&expected), Settings::LAUNCH, seed, Way::Plain));
    is_right(&small, &sampled[0].text, &sampled[0].rows);
    assert_eq!(sampled[0].text, sampled[1].text);
    assert_eq!(sampled[0].counts.rows, sampled[1].counts.rows);
    assert!(sampled[0].rows == sampled[1].rows, "a seed gives other bits");
    assert_ne!(sampled[0].text, sampled[2].text);

    // The recorded passes give the reply again, and every way to run them the same scores.
    let from = cycles.len() - 2;
    let guesser = Told::new(&expected);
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
    let mut engine = small::engine(&device, &small, settings(true));
    let options = |window| Options { width: 64, group: 1, rooms: 2, borrow: false, window, ..Options::default() };

    let reply = || Reply {
        shape: Shape::new(0.0), costs: Costs::line(1e-6, 0.1), repeatable: true,
        tokens: TOKENS - 1, stops: Vec::new(),
    };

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
            let joined = Watched::new(Joined::new(&device, &mut engine, &mut session, guesser, GREEDY).unwrap());
            let mut generation = Generation::start(joined, [&PROMPT[..], &[best[0].id]].concat(), reply(), Seeded::new(0)).unwrap();
            while generation.next_tokens().unwrap().is_some() {}
            let (Watched { stayed, .. }, text, counts) = generation.end().unwrap();
            let rows = with_ends(&mut engine, &mut session, &PROMPT, &stayed.borrow(), *text.last().unwrap());
            best_of_its_row(&text, &rows, TOKENS);

            // The prompt pass and the plain steps in `rows` can take different experts by
            // rounding, so the reference takes those of the pass. It leaves out the last
            // block, which no later row reads.
            let mut again = engine.session().unwrap();
            let read = engine.prompt(&mut again, &PROMPT[..PROMPT.len() - 1], &Options { checks: true, ..options(window) }).unwrap();
            let mut experts = rows.experts.clone();
            experts.iter_mut().zip(&read.chosen).for_each(|(all, chosen)| all[..chosen.len()].copy_from_slice(chosen));
            let run = small.reference().run_through(&text, KeyValues::Int8, &[], &experts, |_| Ok(())).unwrap();
            let after = PROMPT.len() * WIDTH as usize;
            let mut report = Report::default();
            report.compare_rounded("rows of the head after the prompt", LIMIT, &run.hidden[after..], &rows.hidden[after..]);
            println!("{report}");
            assert!(report.passed());
            let same = text == known;
            known = text;
            same.then_some(counts)
        }).expect("right guesses give the reply its own text again");
        assert!(counts.tokens >= 3 * counts.cycles, "right guesses stay: {counts:?}");

        // As a request has it, where the head skips tokens and nobody reads all the scores.
        engine.form = engine::Form::default();
        let mut session = engine.session().unwrap();
        let mut guesser = Told { read: (PROMPT.len() - 1).saturating_sub(window), ..Told::new(&known) };
        let best = read_prompt(&device, &mut engine, &mut session, &mut guesser, &PROMPT, Some(&options(window)), &[]).unwrap();
        let joined = Joined::new(&device, &mut engine, &mut session, guesser, GREEDY).unwrap();
        let mut generation = Generation::start(joined, [&PROMPT[..], &[best[0].id]].concat(), reply(), Seeded::new(0)).unwrap();
        while generation.next_tokens().unwrap().is_some() {}
        assert_eq!(generation.end().unwrap().1, known, "skipping tokens changes the reply");
        engine.form = small::form();
    }
}

/// Each block keeps its routes, so that a test can read them.
fn settings(registers: bool) -> engine::Settings {
    engine::Settings { registers, experts: Experts { scratches: BLOCKS, ..Experts::default() }, ..Default::default() }
}

/// With `registers`, an engine has one arithmetic for every number of rows, which a
/// pass ahead fills. It has no expert yet, so its first passes miss all. None where no kernel waits for the host.
fn waiting_engine(device: &Device, small: &Small, registers: bool) -> Option<Engine> {
    let mut engine = small::engine(device, small, settings(registers));
    if engine.experts().mechanism() != Mechanism::Spin {
        println!("No kernel waits for the host here: {:?}", engine.experts().reason());
        let mut session = engine.session().unwrap();
        assert!(Joined::new(device, &mut engine, &mut session, Nothing, GREEDY).unwrap().ahead().is_err());
        return None;
    }
    Some(engine)
}

/// One look comes before the host has read a pass. A pass that never looks is always
/// lost, and runs again.
const LATE: [Way; 4] = [Way::Ahead([1, POLLS, POLLS]), Way::Ahead([POLLS, 0, POLLS]), Way::Ahead([POLLS, POLLS, 0]), Way::Ahead([1, 0, 0])];

/// Whether a gate gives up depends on the clock, and a reply with a seed must not. So
/// the kernels are the usual ones here, whose rounding follows the rows of a pass.
#[test]
fn a_seed_repeats_its_reply_when_gates_give_up() {
    let (small, device) = (Small::new(&PROMPT), Device::open().unwrap());
    let mut control: Option<Said> = None;
    let Some(mut engine) = waiting_engine(&device, &small, false) else { return };
    let known = plain(&mut engine, COUNT);
    for way in [PATIENT].into_iter().chain(LATE) {
        engine = waiting_engine(&device, &small, false).unwrap();
        let said = reply(&device, &mut engine, Told::new(&known), Settings::LAUNCH, 3, way);
        let (counts, spent) = (&said.counts, said.spent);
        println!("{way:?}: {} missing, {spent:?}", counts.missing_experts);
        let Some(control) = &control else {
            assert!(spent.lost == 0 && counts.missing_experts > 0);
            is_right(&small, &said.text, &said.rows);
            control = Some(said);
            continue;
        };
        let of = &control.counts;
        assert!(spent.lost > 0);
        assert_eq!(said.text, control.text, "{way:?}");
        assert!(said.rows == control.rows, "{way:?} gives other bits");
        assert_eq!((counts.cycles, counts.rows, counts.kept), (of.cycles, of.rows, of.kept), "{way:?}");
        if way != LATE[2] {
            // A pass without its tree asks for experts that nobody needs. Neither
            // these nor their uses come into the store, so the rest misses the same.
            assert_eq!(counts.missing_experts, of.missing_experts, "{way:?}");
        }
    }
}

/// The same rows and the same draws give the same tokens, whether a command comes
/// before its turn or after it, and also when gates give up. The first
/// passes of every reply miss experts.
#[test]
fn commands_before_their_turn_change_no_token() {
    let (small, device) = (Small::new(&PROMPT), Device::open().unwrap());
    let Some(mut engine) = waiting_engine(&device, &small, true) else { return };
    // A pass ahead writes the recurrent state by its size, and the control by its
    // tree. Rows round alike in both when every pass writes it.
    engine.form.patience = 0;
    let expected = plain(&mut engine, COUNT);

    let said = reply(&device, &mut engine, Nothing, GREEDY, 0, PATIENT);
    is_greedy(&small, &said);
    let Said { text, counts, spent, .. } = said;
    assert_eq!((text, counts.cycles), (expected.clone(), COUNT as u64 - 1));
    assert_eq!((spent.lost, spent.misfits, spent.filled), (0, 0, [0, 0, 0, 7, 0]), "{spent:?}");

    // Guesses copied from a prompt that repeats, which the pass takes as its first rows.
    let twice = [PROMPT; 2].concat();
    let [control, ahead] = [Way::Whole, PATIENT].map(|way| {
        reply_of(&device, &mut engine, Told::new(&expected), GREEDY, 0, copying(&twice), way)
    });
    is_greedy(&small, &control);
    assert!(control.counts.matches > 0, "{:?}", control.counts);
    assert_eq!((&ahead.text, ahead.counts.rows, ahead.counts.matches), (&control.text, control.counts.rows, control.counts.matches));
    assert!(ahead.rows == control.rows, "commands before their turn give other bits");

    for (sampler, seed) in [(GREEDY, 0), (Settings::LAUNCH, 3)] {
        let run = |way| {
            let mut engine = waiting_engine(&device, &small, true).unwrap();
            engine.form.patience = 0;
            reply(&device, &mut engine, Told::new(&expected), sampler, seed, way)
        };
        let control = run(Way::Whole);
        is_right(&small, &control.text, &control.rows);
        let counts = control.counts;
        assert!(counts.missing_experts > 0);
        for way in [PATIENT].into_iter().chain(LATE) {
            let Said { text, counts: own, spent, rows, .. } = run(way);
            println!("{way:?}, seed {seed}: {spent:?}");
            assert_eq!(text, control.text, "{way:?}");
            assert!(rows == control.rows, "{way:?} gives other bits");
            assert_eq!((own.cycles, own.rows, own.kept), (counts.cycles, counts.rows, counts.kept), "{way:?}");
            assert_eq!(spent.lost > 0, way != PATIENT, "{way:?}: {spent:?}");
        }
    }
}

/// A stop token ends a reply while the next draft waits for it, and a guesser that
/// fails leaves a draft without words. The engine serves the next reply.
#[test]
fn a_stop_and_an_error_leave_no_command() {
    let (small, device) = (Small::new(&PROMPT), Device::open().unwrap());
    let Some(mut engine) = waiting_engine(&device, &small, true) else { return };
    let expected = plain(&mut engine, COUNT);
    let start = |session: &mut Session, engine: &mut Engine, guesser: &mut Told| {
        let best = read_prompt(&device, engine, session, guesser, &PROMPT, None, &[]).unwrap();
        [&PROMPT[..], &[best[0].id]].concat()
    };
    let costs = Costs::line(1e-6, 0.1);
    let asked = Reply { shape: Shape::new(0.0), costs, repeatable: true, tokens: COUNT - 1, stops: Vec::new() };

    let place = PROMPT.len() + 9;
    let end = PROMPT.len() + 1 + expected[PROMPT.len() + 1..].iter().position(|token| *token == expected[place]).unwrap();
    let mut session = engine.session().unwrap();
    let mut guesser = Told::new(&expected);
    let text = start(&mut session, &mut engine, &mut guesser);
    let joined = join(&device, &mut engine, &mut session, guesser, GREEDY, PATIENT);
    let reply = Reply { stops: vec![expected[place]], ..asked.clone() };
    let mut generation = Generation::start(joined, text, reply, Seeded::new(0)).unwrap();
    while generation.next_tokens().unwrap().is_some() {}
    let (joined, text, _) = generation.end().unwrap();
    drop(joined);
    assert_eq!(text, expected[..=end]);
    assert_eq!(session.tokens() as usize, end);

    for answers in 0..4 {
        let mut session = engine.session().unwrap();
        let mut guesser = Told { answers, ..Told::new(&expected) };
        let text = start(&mut session, &mut engine, &mut guesser);
        let joined = join(&device, &mut engine, &mut session, guesser, GREEDY, PATIENT);
        let failed = match Generation::start(joined, text, asked.clone(), Seeded::new(0)) {
            Err(error) => error,
            Ok(mut generation) => loop {
                match generation.next_tokens() {
                    Err(error) => break error,
                    Ok(tokens) => assert!(tokens.is_some(), "the guesser never failed"),
                }
            },
        };
        assert_eq!(failed.to_string(), "no answer");
    }
    assert_eq!(plain(&mut engine, COUNT), expected);
}

/// A reader that leaves, and one that never comes back.
#[test]
fn a_reply_that_ends_early_leaves_no_command_and_a_whole_session() {
    let (small, device) = (Small::new(&PROMPT), Device::open().unwrap());
    let Some(mut engine) = waiting_engine(&device, &small, true) else { return };
    let expected = plain(&mut engine, COUNT);
    for (way, drops) in [(PATIENT, false), (PATIENT, true), (Way::Ahead([1, 0, 0]), false)] {
        for cycles in 0..3 {
            let mut session = engine.session().unwrap();
            let mut guesser = Told::new(&expected);
            let best = read_prompt(&device, &mut engine, &mut session, &mut guesser, &PROMPT, None, &[]).unwrap();
            let text = [&PROMPT[..], &[best[0].id]].concat();
            let costs = Costs::line(1e-6, 0.1);
            let asked = Reply { shape: Shape::new(0.0), costs, repeatable: true, tokens: COUNT - 1, stops: Vec::new() };
            let joined = join(&device, &mut engine, &mut session, guesser, GREEDY, way);
            let watched = Watched::new(joined);
            let stayed = watched.stayed.clone();
            let mut generation = Generation::start(watched, text, asked, Seeded::new(0)).unwrap();
            for _ in 0..cycles {
                generation.next_tokens().unwrap().unwrap();
            }
            let start = Instant::now();
            if drops {
                drop(generation);
            } else {
                drop(generation.end().unwrap());
            }
            println!("{cycles} cycles, {way:?}: over after {:?}", start.elapsed());
            // The session goes on from the rows that the reply kept.
            let kept = session.tokens() as usize;
            let rows = with_ends(&mut engine, &mut session, &PROMPT, &stayed.borrow(), expected[kept]);
            is_right(&small, &expected[..=kept], &rows);
        }
    }
}
