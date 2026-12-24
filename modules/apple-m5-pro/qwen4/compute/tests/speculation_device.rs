//! The speculation loop over the engine, on the small made model.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;
#[path = "../examples/speculate/profile.rs"]
mod profile;

use lwie_qwen4_metal::engine::{self, Engine};
use lwie_qwen4_metal::metal::{Command, Device, View};
use lwie_qwen4_metal::output::sampler::Settings;
use lwie_qwen4_metal::speculation::{
    read_prompt, Costs, Counts, Cycle, Generation, Guesser, Guesses, Joined, Lattice, Nothing, Reply, Seeded, Shape, CANDIDATES,
    LEVELS, SIZES,
};
use small::Small;
use std::io;

const PROMPT: [u32; 11] = [11, 4095, 11, 4095, 7, 90, 5, 0, 2048, 11, 7];
const COUNT: usize = 48;
/// The share of a row's best score by which a pass of another size can miss it, as
/// in `verify.rs`.
const LIMIT: f32 = 1e-2;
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

fn reply(device: &Device, engine: &mut Engine, mut guesser: impl Guesser, sampler: Settings, seed: u64) -> (Vec<u32>, Counts, Vec<Cycle>) {
    let mut session = engine.session().unwrap();
    let best = read_prompt(device, engine, &mut session, &mut guesser, &PROMPT).unwrap();
    let text = [&PROMPT[..], &[best[0].id]].concat();
    // Rows are cheap, so a cycle takes as many as the tree has.
    let costs = Costs { row: 1e-6, rate: 0.1, sizes: [0.0; SIZES.len()] };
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

    // The next step goes on from the state that the cycles left.
    let last = *text.last().unwrap();
    let after = engine.step(&mut session, last).unwrap().best;
    let mut control = engine.session().unwrap();
    let mut expected = Vec::new();
    for &token in &text {
        expected = engine.step(&mut control, token).unwrap().best;
    }
    assert!((after[0].score - expected[0].score).abs() <= LIMIT * expected[0].score.abs(), "{after:?} and {expected:?}");

    (text, counts, cycles)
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

/// Every token of a reply at temperature 0 is the best one by plain steps, or as
/// good within the rounding of another size of pass.
fn follows_plain_steps(engine: &mut Engine, text: &[u32]) {
    let mut session = engine.session().unwrap();
    for (position, pair) in text.windows(2).enumerate() {
        let best = engine.step(&mut session, pair[0]).unwrap().best[0];
        if position + 1 >= PROMPT.len() && best.id != pair[1] {
            let score = engine.scores()[pair[1] as usize];
            println!("position {}: {best:?} by plain steps, and token {} with {score} here", position + 1, pair[1]);
            assert!(best.score - score <= LIMIT * best.score.abs(), "position {}", position + 1);
        }
    }
}

/// One test, because the model takes a while to write.
#[test]
fn replies_follow_the_plain_steps() {
    let small = Small::new(&PROMPT);
    let device = Device::open().unwrap();
    // The same arithmetic for every number of rows. Otherwise the rounding of a larger
    // pass can change an expert of this made model, and then a score by any amount.
    let mut engine = small::engine(&device, &small, engine::Settings { registers: true, ..Default::default() });
    let expected = plain(&mut engine, COUNT);

    // Without guesses every pass has one row, as a plain step.
    let (text, counts, _) = reply(&device, &mut engine, Nothing, GREEDY, 0);
    assert_eq!(text, expected);
    assert_eq!((counts.cycles, counts.rows), (COUNT as u64 - 1, COUNT as u64 - 1));

    let (text, counts, cycles) = reply(&device, &mut engine, Told::new(&expected), GREEDY, 0);
    follows_plain_steps(&mut engine, &text);
    println!("{counts:?}");
    assert!(counts.rows > 2 * counts.cycles, "the cycles had trees: {counts:?}");
    if text == expected {
        assert!(counts.tokens >= 3 * counts.cycles, "right guesses stay: {counts:?}");
    }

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

    // Wrong guesses change the rows, and not the text.
    let wrong: Vec<_> = expected.iter().map(|token| (token + 100) % small::VOCABULARY).collect();
    let (text, _, _) = reply(&device, &mut engine, Told::new(&wrong), GREEDY, 0);
    follows_plain_steps(&mut engine, &text);

    // A seed repeats its reply.
    let sampled = [3, 3, 4].map(|seed| reply(&device, &mut engine, Told::new(&expected), Settings::LAUNCH, seed));
    assert_eq!(sampled[0].0, sampled[1].0);
    assert_eq!(sampled[0].1.rows, sampled[1].1.rows);
    assert_ne!(sampled[0].0, sampled[2].0);
}
