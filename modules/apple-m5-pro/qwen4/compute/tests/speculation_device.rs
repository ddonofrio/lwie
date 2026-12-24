//! The speculation loop over the engine, on the small made model.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/small.rs"]
mod small;

use lwie_qwen4_metal::engine::{self, Engine};
use lwie_qwen4_metal::metal::{Command, Device, View, HARDWARE};
use lwie_qwen4_metal::output::sampler::Settings;
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::speculation::{
    read_prompt, Costs, Counts, Generation, Guesser, Guesses, Joined, Lattice, Nothing, Reply, Seeded, Shape, CANDIDATES,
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

fn reply(device: &Device, engine: &mut Engine, mut guesser: impl Guesser, sampler: Settings, seed: u64) -> (Vec<u32>, Counts) {
    let mut session = engine.session().unwrap();
    let best = read_prompt(device, engine, &mut session, &mut guesser, &PROMPT, None, &[]).unwrap();
    let text = [&PROMPT[..], &[best[0].id]].concat();
    // Rows are cheap, so a cycle takes as many as the tree has.
    let costs = Costs { row: 1e-6, rate: 0.1, sizes: [0.0; SIZES.len()] };
    let shape = Shape::new(sampler.temperature);
    let reply = Reply { shape, costs, repeatable: true, tokens: COUNT - 1, stops: Vec::new() };
    let joined = Joined::new(device, engine, &mut session, guesser, sampler).unwrap();
    let mut generation = Generation::start(joined, text, reply, Seeded::new(seed)).unwrap();
    while let Some(tokens) = generation.next_tokens().unwrap() {
        assert!(!tokens.is_empty());
    }
    let (joined, text, counts) = generation.end().unwrap();
    assert_eq!(joined.spent().repeated, 0);
    drop(joined);
    // The last token of a reply was never read.
    assert_eq!((text.len(), session.tokens() as usize), (PROMPT.len() + COUNT, PROMPT.len() + COUNT - 1));

    // The next step goes on from the state that the cycles left.
    let last = *text.last().unwrap();
    let after = engine.step(&mut session, last).unwrap().best;
    let mut control = engine.session().unwrap();
    for &token in &text {
        engine.step(&mut control, token).unwrap();
    }
    let scores = engine.scores();
    for best in after {
        let plain = scores[best.id as usize];
        assert!((best.score - plain).abs() <= ROUNDING, "{best:?} after the reply and {plain} by plain steps");
    }
    (text, counts)
}

/// Every token of a reply at temperature 0 is the best one of a plain step after the
/// same text, or as good as the best up to rounding.
fn is_plain(engine: &mut Engine, text: &[u32]) {
    let mut session = engine.session().unwrap();
    for (at, pair) in text.windows(2).enumerate() {
        let best = engine.step(&mut session, pair[0]).unwrap().best[0];
        let own = engine.scores()[pair[1] as usize];
        assert!(at + 1 < PROMPT.len() || best.score - own <= ROUNDING, "position {}: {} has {own}, and {best:?} is the best", at + 1, pair[1]);
    }
}

/// One test, because the model takes a while to write.
#[test]
fn replies_follow_the_plain_steps() {
    let small = Small::new(&PROMPT);
    let device = Device::open().unwrap();
    // Otherwise a pass of three rows also rounds to BF16, and swaps experts more often.
    let mut engine = small::engine(&device, &small, engine::Settings { registers: true, ..Default::default() });
    let expected = plain(&mut engine, COUNT);

    // Without guesses every pass has one row, as a plain step.
    let (text, counts) = reply(&device, &mut engine, Nothing, GREEDY, 0);
    is_plain(&mut engine, &text);
    assert_eq!((counts.cycles, counts.rows), (COUNT as u64 - 1, COUNT as u64 - 1));

    let (text, counts) = reply(&device, &mut engine, Told::new(&expected), GREEDY, 0);
    is_plain(&mut engine, &text);
    assert!(counts.rows > 2 * counts.cycles, "the cycles had trees: {counts:?}");
    assert!(counts.tokens >= 3 * counts.cycles, "right guesses stay: {counts:?}");

    // Wrong guesses change the rows, and not the text.
    let wrong: Vec<_> = expected.iter().map(|token| (token + 100) % small::VOCABULARY).collect();
    let (text, _) = reply(&device, &mut engine, Told::new(&wrong), GREEDY, 0);
    is_plain(&mut engine, &text);

    // A seed repeats its reply.
    let sampled = [3, 3, 4].map(|seed| reply(&device, &mut engine, Told::new(&expected), Settings::LAUNCH, seed));
    assert_eq!(sampled[0].0, sampled[1].0);
    assert_eq!(sampled[0].1.rows, sampled[1].1.rows);
    assert_ne!(sampled[0].0, sampled[2].0);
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
            shape: Shape::new(0.0), costs: Costs { row: 1e-6, rate: 0.1, sizes: [0.0; SIZES.len()] }, repeatable: true,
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
