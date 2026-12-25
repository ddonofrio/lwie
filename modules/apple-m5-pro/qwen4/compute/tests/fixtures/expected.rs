//! Compares the rows of an engine with those of the scalar reference, and tells a
//! near-tie of two experts from a wrong kernel.
#![allow(dead_code)]

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::qwen4::WIDTH;
use lwie_qwen4_metal::reference::{KeyValues, Reference, Run, Stage};

/// The experts round their rows to BF16, and the error goes through the
/// blocks after them.
const LIMIT: f64 = 1e-2;
const ROW: usize = WIDTH as usize;
const EXPERTS: usize = 256;

/// What the reference gives for a text.
pub struct Expected<'a> {
    pub reference: Reference<'a>,
    pub run: Run,
    /// The root mean square that the errors of an output may have. Two experts may swap
    /// if their router scores are as close: an error of that size in a row moves the
    /// difference of two scores by 0.8 to 1.0 times it, as a standard deviation.
    pub limit: f64,
    text: Vec<u32>,
    captures: Vec<usize>,
}

/// What an engine gives for the same text, a row for each token.
#[derive(Clone, Copy)]
pub struct Found<'a> {
    /// For each block, the experts of each token, from `ExpertStep::routes`.
    pub experts: &'a [Vec<u32>],
    pub captures: &'a [Vec<f32>],
    pub hidden: &'a [f32],
    pub scores: &'a [f32],
}

impl<'a> Expected<'a> {
    pub fn new(reference: Reference<'a>, text: &[u32], captures: &[usize]) -> Self {
        let run = reference.run(text, KeyValues::Int8, captures).unwrap();
        Self { reference, run, limit: LIMIT, text: text.to_vec(), captures: captures.to_vec() }
    }

    /// The reference with the experts that an engine took. A swap changes the rows of
    /// the later tokens too, through the state and the attention, so only this run can
    /// hold all of them to the limit. Also the block and token of each swap with how
    /// far apart the scores of the swapped experts are, and how many choices are so close
    /// that rounding may swap them.
    fn through(&self, experts: &[Vec<u32>]) -> (Run, Vec<(usize, usize, f32)>, usize) {
        let (mut swaps, mut ties) = (Vec::new(), 0);
        let see = |stage: Stage<'_>| {
            let Stage::ExpertMix { block, mixed, .. } = stage else { return Ok(()) };
            let found = &experts[block];
            let used = found.len() / self.text.len();
            for (token, (row, found)) in mixed.output.chunks(ROW).zip(found.chunks(used)).enumerate() {
                // The reference would run an expert that is there twice as the engine did.
                assert!((1..used).all(|slot| !found[..slot].contains(&found[slot])), "block {block}, token {token}: {found:?}");
                let (order, scores) = self.reference.best_experts(block, row, EXPERTS)?;
                ties += usize::from(f64::from(scores[used - 1] - scores[used]) <= self.limit);
                let score = |expert: &u32| scores[order.iter().position(|one| one == expert).unwrap()];
                let lost = order[..used].iter().filter(|one| !found.contains(one)).map(score).reduce(f32::max);
                let won = found.iter().filter(|one| !order[..used].contains(one)).map(score).reduce(f32::min);
                if let (Some(lost), Some(won)) = (lost, won) {
                    swaps.push((block, token, lost - won));
                }
            }
            Ok(())
        };
        let run = self.reference.run_through(&self.text, KeyValues::Int8, &self.captures, experts, see).unwrap();
        (run, swaps, ties)
    }

    /// Whether the rows are those of the reference with the same experts. Rounding may
    /// swap two experts with almost the same score.
    pub fn agrees(&self, found: Found<'_>) -> bool {
        let (run, swaps, ties) = self.through(found.experts);
        let mut report = Report::default();
        for ((block, expected), found) in self.captures.iter().zip(&run.captures).zip(found.captures) {
            report.compare_rounded(format!("rows after block {block}"), self.limit, expected, found);
        }
        report.compare_rounded("rows of the head", self.limit, &run.hidden, found.hidden);
        report.compare_rounded("scores", self.limit, &self.reference.logits(&run.hidden).unwrap(), found.scores);
        println!("{report}");
        println!("Swaps as block, token and distance of the scores, among {ties} near ties: {swaps:?}");
        report.passed() && swaps.iter().all(|(_, _, apart)| f64::from(*apart) <= self.limit)
    }
}
