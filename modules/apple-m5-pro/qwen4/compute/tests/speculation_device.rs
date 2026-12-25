//! The speculation loop over the engine, on the small made model.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;
#[path = "../examples/speculate/profile.rs"]
mod profile;

use lwie_qwen4_metal::engine::{self, Engine};
use lwie_qwen4_metal::metal::{Command, Device, View, HARDWARE};
use lwie_qwen4_metal::output::sampler::Settings;
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::speculation::{
    read_prompt, Costs, Counts, Cycle, Engine as _, Generation, Guesser, Guesses, Joined, Lattice, Nothing, Reply, Seeded, Shape, CANDIDATES,
    LEVELS, SIZES,
};
use small::Small;
use std::io;

const PROMPT: [u32; 11] = [11, 4095, 11, 4095, 7, 90, 5, 0, 2048, 11, 7];
const COUNT: usize = 48;
/// How far rounding may move a score of this model, whose best ones are about 7. The
/// recurrent step sums the rows of a tree in another order than plain steps, and the
/// last bits can swap two experts with almost the same score.
const ROUNDING: f32 = 0.1;
const GREEDY: Settings = Settings { temperature: 0.0, ..Settings::LAUNCH };

/// Guesses a known text, but gives another token the first place at every third
/// position. The right one is then the second child, on a branch of its own.
#[derive(Clone)]
struct Told {
    text: Vec<u32>,
    known: usize,
    /// Tokens whose rows it was given.
    read: usize,
}

impl Told {
    fn new(text: &[u32]) -> Self {
        Self { text: text.to_vec(), known: 0, read: 0 }
    }
}

impl Guesser for Told {
    fn encode(&mut self, command: &mut Command, text: &[u32], captures: &View, rows: &[usize]) -> io::Result<()> {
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

fn reply(device: &Device, engine: &mut Engine, guesser: impl Guesser, sampler: Settings, seed: u64) -> (Vec<u32>, Counts, Vec<Cycle>) {
    reply_of(device, engine, guesser, sampler, seed, (&PROMPT, None, Shape::new(sampler.temperature)))
}

/// `first` is the token after the prompt, if not the model's best.
fn reply_of(
    device: &Device, engine: &mut Engine, mut guesser: impl Guesser, sampler: Settings, seed: u64, (prompt, first, shape): (&[u32], Option<u32>, Shape),
) -> (Vec<u32>, Counts, Vec<Cycle>) {
    let mut session = engine.session().unwrap();
    let best = read_prompt(device, engine, &mut session, &mut guesser, prompt, None, &[]).unwrap();
    let text = [prompt, &[first.unwrap_or(best[0].id)]].concat();
    // Rows are cheap, so a cycle takes as many as the tree has.
    let costs = Costs::line(1e-6, 0.1);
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
    assert_eq!((text.len(), session.tokens() as usize), (prompt.len() + COUNT, prompt.len() + COUNT - 1));

    // The next step goes on from the state that the cycles left.
    let last = *text.last().unwrap();
    let after = engine.step(&mut session, last).unwrap().best;
    goes_on_from(engine, &text, &after);
    (text, counts, cycles)
}

/// `after` are the best tokens of a step that ends `text`. Plain steps give them the
/// same scores up to rounding.
fn goes_on_from(engine: &mut Engine, text: &[u32], after: &[Candidate]) {
    let mut control = engine.session().unwrap();
    for &token in text {
        engine.step(&mut control, token).unwrap();
    }
    let scores = engine.scores();
    for best in after {
        let plain = scores[best.id as usize];
        assert!((best.score - plain).abs() <= ROUNDING, "{best:?} after the cycles and {plain} by plain steps");
    }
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

/// Every token of a reply at temperature 0 after the first is the best one of a plain step after the
/// same text, or as good as the best up to rounding.
fn is_plain(engine: &mut Engine, text: &[u32]) {
    let mut session = engine.session().unwrap();
    for (at, pair) in text.windows(2).enumerate() {
        let best = engine.step(&mut session, pair[0]).unwrap().best[0];
        let own = engine.scores()[pair[1] as usize];
        assert!(at < text.len() - COUNT || best.score - own <= ROUNDING, "position {}: {} has {own}, and {best:?} is the best", at + 1, pair[1]);
    }
}

/// A pass of 16 rows whose rows all stay, as a long copied run gives. No reply above
/// keeps more than the draft's levels.
fn a_whole_pass_stays(device: &Device, engine: &mut Engine, text: &[u32]) {
    let (known, end) = (20, 36);
    let mut told = Told::new(text);
    let mut session = engine.session().unwrap();
    read_prompt(device, engine, &mut session, &mut told, &text[..known], None, &[]).unwrap();
    let mut joined = Joined::new(device, engine, &mut session, told, GREEDY).unwrap();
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
    drop(joined);
    assert_eq!(session.tokens() as usize, end + 1);

    let after = engine.step(&mut session, text[end + 1]).unwrap().best;
    goes_on_from(engine, &text[..end + 2], &after);
}

/// One test, because the model takes a while to write.
#[test]
fn replies_follow_the_plain_steps() {
    let small = Small::new(&PROMPT);
    let device = Device::open().unwrap();
    // Otherwise a pass of three rows also rounds to BF16, and swaps experts more often.
    let mut engine = small::engine(&device, &small, engine::Settings { registers: true, ..Default::default() });
    a_step_notes_when_the_host_works(&mut engine);
    let expected = plain(&mut engine, COUNT);

    // Without guesses every pass has one row, as a plain step.
    let (text, counts, _) = reply(&device, &mut engine, Nothing, GREEDY, 0);
    is_plain(&mut engine, &text);
    assert_eq!((counts.cycles, counts.rows), (COUNT as u64 - 1, COUNT as u64 - 1));

    let (text, counts, cycles) = reply(&device, &mut engine, Told::new(&expected), GREEDY, 0);
    is_plain(&mut engine, &text);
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

    // Wrong guesses change the rows, and not the text.
    let wrong: Vec<_> = expected.iter().map(|token| (token + 100) % small::VOCABULARY).collect();
    let (text, _, _) = reply(&device, &mut engine, Told::new(&wrong), GREEDY, 0);
    is_plain(&mut engine, &text);

    a_whole_pass_stays(&device, &mut engine, &expected);

    // Guesses copied from a prompt that repeats, beside the draft's and without them.
    // This model does not go on with them, so the pass above stands for kept ones.
    let twice = [PROMPT; 2].concat();
    let (last, prompt) = twice.split_last().unwrap();
    let copying = (prompt, Some(*last), Shape { lookup: Some(3), trust: 0.0, ..Shape::new(0.0) });
    let (text, counts, _) = reply_of(&device, &mut engine, Told::new(&wrong), GREEDY, 0, copying);
    is_plain(&mut engine, &text);
    assert!(counts.matches > 0, "{counts:?}");
    let (text, counts, _) = reply_of(&device, &mut engine, Nothing, GREEDY, 0, copying);
    is_plain(&mut engine, &text);
    assert!(counts.matches > 0 && counts.rows > counts.cycles, "{counts:?}");

    // A seed repeats its reply.
    let sampled = [3, 3, 4].map(|seed| reply(&device, &mut engine, Told::new(&expected), Settings::LAUNCH, seed));
    assert_eq!(sampled[0].0, sampled[1].0);
    assert_eq!(sampled[0].1.rows, sampled[1].1.rows);
    assert_ne!(sampled[0].0, sampled[2].0);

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
/// from what the pass left. In registers every size of a pass gives the same bits.
#[test]
fn a_reply_goes_on_from_the_prompt_pass() {
    const TOKENS: usize = 12;
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units, so no prompt pass", device.name());
        return;
    }
    let small = Small::new(&PROMPT);
    let mut engine = small::engine(&device, &small, engine::Settings { registers: true, ..Default::default() });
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
        let mut session = engine.session().unwrap();
        let mut guesser = Told { read: (PROMPT.len() - 1).saturating_sub(window), ..Told::new(&expected) };
        let best = read_prompt(&device, &mut engine, &mut session, &mut guesser, &PROMPT, Some(&options(window)), &[]).unwrap();
        assert_eq!((guesser.read, session.tokens() as usize), (PROMPT.len(), PROMPT.len()));
        let reply = Reply {
            shape: Shape::new(0.0), costs: Costs::line(1e-6, 0.1), repeatable: true,
            tokens: TOKENS - 1, stops: Vec::new(),
        };
        let joined = Joined::new(&device, &mut engine, &mut session, guesser, GREEDY).unwrap();
        let mut generation = Generation::start(joined, [&PROMPT[..], &[best[0].id]].concat(), reply, Seeded::new(0)).unwrap();
        while generation.next_tokens().unwrap().is_some() {}
        let (_, text, counts) = generation.end().unwrap();
        assert_eq!(text, expected);
        assert!(counts.tokens >= 3 * counts.cycles, "right guesses stay: {counts:?}");
    }
}
