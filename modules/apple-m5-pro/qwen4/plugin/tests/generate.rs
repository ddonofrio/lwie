//! The speculation loop as a request uses it, over a target that counts.

use compute::speculation::{Engine, Guesses, Lattice, Recorded, Seeded, Share, CANDIDATES, LEVELS};
use compute::tokenizer::IM_END;
use lwie_module_qwen4::generate::{asked, reply, report, Retries};
use lwie_module_qwen4::serve::Sampling;
use std::{
    io,
    time::{Duration, Instant},
};

/// After a token comes the next number, and after `last` the end of the turn. The draft
/// guesses the same without the end.
struct Counter {
    last: u32,
    /// What the target has read after the prompt.
    read: Vec<u32>,
    text: Vec<u32>,
    pass: Vec<u32>,
    prompt: usize,
}

impl Counter {
    fn new(last: u32, prompt: &[u32]) -> Self {
        Self {
            last,
            read: prompt.to_vec(),
            text: Vec::new(),
            pass: Vec::new(),
            prompt: prompt.len(),
        }
    }

    fn keep(&mut self, kept: &[usize]) {
        self.read.extend(kept.iter().map(|&row| self.pass[row]));
    }
}

impl Engine for Counter {
    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        assert_eq!(self.read, text[..text.len() - 1]);
        self.text = text.to_vec();
        Ok(())
    }
    fn prepare(&mut self, _: usize) -> io::Result<()> {
        Ok(())
    }
    fn guesses(&mut self) -> io::Result<Guesses> {
        let last = self.text[self.text.len() - 1];
        let ids = std::array::from_fn(|level| {
            std::array::from_fn(|place| last + 1 + level as u32 + 1000 * place as u32)
        });
        // The first candidate of each level is almost certain.
        let scores = (0..Lattice::SCORES).map(|at| if at % CANDIDATES == 0 { 20.0 } else { 0.0 });
        assert_eq!(Lattice::SCORES, LEVELS * CANDIDATES * CANDIDATES);
        Ok(Guesses {
            ids,
            scores: scores.collect(),
        })
    }
    fn verify(&mut self, tokens: &[u32], _: &[Option<usize>]) -> io::Result<()> {
        self.pass = tokens.to_vec();
        Ok(())
    }
    fn finish(&mut self) -> io::Result<u64> {
        Ok(0)
    }
    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        let token = self.pass[row];
        let next = if token == self.last {
            IM_END
        } else {
            token + 1
        };
        Ok(vec![(next, 1.0)])
    }
    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        Ok(())
    }
}

const PROMPT: [u32; 3] = [7, 8, 9];

/// The delivered tokens, the text of the engine and its cycles. `take` is where the
/// caller stops, as the delivery does at its last token.
fn run(last: u32, budget: usize, take: usize) -> (Vec<u32>, Vec<u32>, u64) {
    let sampling = Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        seed: 3,
        repeatable: true,
        passes: false,
    };
    let mut given = Vec::new();
    let mut deliver = |id| {
        assert!(given.len() < take, "a token after the last one");
        given.push(id);
        id != IM_END && given.len() < take.min(budget)
    };
    let engine = Counter::new(last, &PROMPT);
    let draws = Seeded::new(sampling.seed);
    let (recorded, text, counts) = reply(
        Recorded::new(engine, true),
        &PROMPT,
        10,
        asked(&sampling, 0, budget),
        draws,
        &mut deliver,
    )
    .unwrap();
    let passes = recorded.passes.unwrap();
    let engine = recorded.engine;
    assert_eq!(passes.len() as u64, counts.cycles);
    // The kept rows of all the passes are the tokens that the target has read.
    let kept: usize = passes.iter().map(|pass| pass.kept.len()).sum();
    assert_eq!(kept, engine.read.len() - PROMPT.len());
    for pass in &passes {
        assert_eq!((pass.parents[0], pass.kept[0]), (-1, 0));
        let path = pass.kept.windows(2);
        assert!(path
            .into_iter()
            .all(|pair| pass.parents[pair[1] as usize] == pair[0] as i8));
    }
    assert_eq!(engine.read, text[..text.len() - 1]);
    let told = report(&counts);
    assert_eq!(told["cycles"], counts.cycles);
    assert_eq!(
        (&told["matches"], told["copied"].as_array().unwrap().len()),
        (&0.into(), 15)
    );
    (given, text[engine.prompt..].to_vec(), counts.cycles)
}

#[test]
fn a_reply_ends_with_the_turn() {
    let (given, text, cycles) = run(40, 1000, 1000);
    assert_eq!(given, (10..=40).chain([IM_END]).collect::<Vec<_>>());
    assert_eq!(text, given);
    assert!(cycles < 31, "{cycles} cycles use no guess");
}

#[test]
fn a_reply_ends_at_its_budget() {
    for budget in 1..40 {
        let (given, text, _) = run(1000, budget, 1000);
        assert_eq!(given, (10..10 + budget as u32).collect::<Vec<_>>());
        assert_eq!(text, given);
    }
}

#[test]
fn a_caller_that_leaves_gets_no_more_tokens() {
    for take in 1..20 {
        let (given, text, cycles) = run(1000, 1000, take);
        assert_eq!(given, (10..10 + take as u32).collect::<Vec<_>>());
        assert!(text.starts_with(&given) && text.len() < take + 2 * LEVELS);
        assert_eq!(cycles == 0, take == 1, "the first token needs no cycle");
    }
}

#[test]
fn retries_leave_longer_and_longer_pauses() {
    let start = Instant::now();
    let after = |pauses: u32| start + pauses * Retries::FIRST_PAUSE;
    let mut retries = Retries::new(start);
    assert!(retries.due(start));
    retries.failed(start);
    assert!(!retries.due(after(1) - Duration::from_millis(1)) && retries.due(after(1)));
    retries.failed(after(1));
    assert!(!retries.due(after(2)) && retries.due(after(3)));
}
