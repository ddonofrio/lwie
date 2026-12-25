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

/// What the reference gives for a text.
pub struct Expected<'a> {
    pub reference: Reference<'a>,
    pub run: Run,
    /// The root mean square that the errors of an output may have. Such an error
    /// can also swap two experts whose router scores are this close, and the row
    /// after them is then another. Scores of chosen experts are 0.1 to 1.5.
    pub limit: f64,
    captures: Vec<usize>,
    scores: Vec<f32>,
    /// For each block, the rows that its router reads.
    inputs: Vec<Vec<f32>>,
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
        let scores = reference.logits(&run.hidden).unwrap();
        let mut inputs = Vec::new();
        let keep = |stage: Stage<'_>| {
            if let Stage::ExpertMix { mixed, .. } = stage {
                inputs.push(mixed.output.clone());
            }
            Ok(())
        };
        reference.walk(text, KeyValues::Int8, keep).unwrap();
        Self { reference, run, limit: LIMIT, captures: captures.to_vec(), scores, inputs }
    }

    fn tokens(&self) -> usize {
        self.run.hidden.len() / ROW
    }

    /// The first block where a token has other experts than in the reference, or
    /// the number of blocks, and how far apart the scores of the swapped experts are.
    pub fn swap(&self, experts: &[Vec<u32>], token: usize) -> (usize, f32) {
        for (block, (expected, found)) in self.run.experts.iter().zip(experts).enumerate() {
            assert_eq!(expected.len(), found.len(), "block {block}");
            let count = expected.len() / self.tokens();
            let (expected, found) = (&expected[token * count..][..count], &found[token * count..][..count]);
            let (order, scores) = self.reference.best_experts(block, &self.inputs[block][token * ROW..][..ROW], 256).unwrap();
            let score = |expert: &u32| scores[order.iter().position(|one| one == expert).unwrap()];
            let lost = expected.iter().filter(|one| !found.contains(one)).map(score).reduce(f32::max);
            let won = found.iter().filter(|one| !expected.contains(one)).map(score).reduce(f32::min);
            if let (Some(lost), Some(won)) = (lost, won) {
                return (block, lost - won);
            }
        }
        (self.run.experts.len(), 0.0)
    }

    /// Whether the rows are those of the reference. A token counts up to the block
    /// where rounding swapped two of its experts, and at most `most` tokens may
    /// have a swap.
    pub fn agrees(&self, found: Found<'_>, most: usize) -> bool {
        let blocks = self.run.experts.len();
        assert_eq!(found.experts.len(), blocks);
        let swaps: Vec<_> = (0..self.tokens()).map(|token| self.swap(found.experts, token)).collect();
        let kept = |blocks: usize, rows: &[f32]| -> Vec<f32> {
            let same = swaps.iter().zip(rows.chunks(rows.len() / swaps.len())).filter(|((block, _), _)| *block >= blocks);
            same.flat_map(|(_, row)| row.to_vec()).collect()
        };
        let mut report = Report::default();
        let mut compare = |name: String, blocks, expected: &[f32], found: &[f32]| {
            assert_eq!(expected.len(), found.len(), "{name}");
            report.compare_rounded(name, self.limit, &kept(blocks, expected), &kept(blocks, found));
        };
        for ((block, expected), found) in self.captures.iter().zip(&self.run.captures).zip(found.captures) {
            compare(format!("rows after block {block}"), block + 1, expected, found);
        }
        compare("rows of the head".into(), blocks, &self.run.hidden, found.hidden);
        compare("scores".into(), blocks, &self.scores, found.scores);
        println!("{report}");
        let swapped: Vec<_> = swaps.iter().enumerate().filter(|(_, (block, _))| *block < blocks).collect();
        println!("Tokens with a swap, its block and the distance of the scores: {swapped:?}");
        report.passed() && swapped.len() <= most && swapped.iter().all(|(_, (_, apart))| f64::from(*apart) <= self.limit)
    }
}
