//! Compares the rows of an engine with those of the scalar reference, and tells a
//! swap of two nearly tied experts from a wrong kernel.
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
    /// The root mean square that the errors of an output may have. Such an error
    /// can also swap two experts whose router scores are this close, and the row
    /// after them is then another. Scores of chosen experts are 0.1 to 1.5.
    pub limit: f64,
    text: Vec<u32>,
    captures: Vec<usize>,
}

/// What an engine gives for the same text, a row for each token.
#[derive(Clone, Copy)]
pub struct Found<'a> {
    /// For each block, the experts of each token, from `ExpertStep::routes`.
    pub experts: &'a [Vec<u32>],
    /// The scores of all experts that this choice comes from, from `ExpertStep::scores`.
    pub routed: &'a [Vec<f32>],
    pub captures: &'a [Vec<f32>],
    pub hidden: &'a [f32],
    pub scores: &'a [f32],
}

impl<'a> Expected<'a> {
    pub fn new(reference: Reference<'a>, text: &[u32], captures: &[usize]) -> Self {
        let run = reference.run(text, KeyValues::Int8, captures).unwrap();
        Self { reference, run, limit: LIMIT, text: text.to_vec(), captures: captures.to_vec() }
    }

    /// Whether the rows are those of the reference. Rounding can swap two experts with
    /// almost the same score. That changes the rows of the later tokens too, through the
    /// state and the attention, so the reference takes the experts of the engine. These
    /// have to be exactly the best of the engine's own scores, and the scores are held to
    /// the limit like any other output. So a swap needs no limit of its own.
    pub fn agrees(&self, found: Found<'_>) -> bool {
        let (mut report, mut exact, mut swaps) = (Report::default(), true, Vec::new());
        let see = |stage: Stage<'_>| {
            let Stage::ExpertMix { block, mixed, .. } = stage else { return Ok(()) };
            let (order, sorted) = self.reference.best_experts(block, &mixed.output, EXPERTS)?;
            let mut expected = vec![0.0; sorted.len()];
            for (at, (expert, score)) in order.iter().zip(&sorted).enumerate() {
                expected[at / EXPERTS * EXPERTS + *expert as usize] = *score;
            }
            report.compare_rounded(format!("scores of the experts in block {block}"), self.limit, &expected, &found.routed[block]);

            let taken = &found.experts[block];
            let used = taken.len() / self.text.len();
            for (token, (taken, scores)) in taken.chunks(used).zip(found.routed[block].chunks(EXPERTS)).enumerate() {
                let mut best: Vec<_> = (0..EXPERTS as u32).collect();
                best.sort_by(|&one, &other| scores[other as usize].total_cmp(&scores[one as usize]).then(one.cmp(&other)));
                exact &= best[..used] == *taken;
                if taken.iter().any(|expert| !order[token * EXPERTS..][..used].contains(expert)) {
                    swaps.push((block, token));
                }
            }
            Ok(())
        };
        let run = self.reference.run_through(&self.text, KeyValues::Int8, &self.captures, found.experts, see).unwrap();
        for ((block, expected), found) in self.captures.iter().zip(&run.captures).zip(found.captures) {
            report.compare_rounded(format!("rows after block {block}"), self.limit, expected, found);
        }
        report.compare_rounded("rows of the head", self.limit, &run.hidden, found.hidden);
        report.compare_rounded("scores", self.limit, &self.reference.logits(&run.hidden).unwrap(), found.scores);
        println!("{report}");
        println!("Swaps as block and token: {swaps:?}. The experts are the best of their scores: {exact}");
        report.passed() && exact
    }
}
