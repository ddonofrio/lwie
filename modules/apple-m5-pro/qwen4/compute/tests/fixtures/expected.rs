//! Compares the rows of an engine with those of the scalar reference, and tells a
//! swap of two nearly tied experts from a wrong kernel.
#![allow(dead_code)]

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::qwen4::WIDTH;
use lwie_qwen4_metal::reference::{KeyValues, Reference, Run, Stage};

/// The experts and the mixes round their rows to BF16, and the error goes through the blocks after
/// them. The same rounding in the reference alone, over 40 texts of 14 tokens, gives
/// root mean squares of up to 1.2e-2, and a largest error of up to 1.9e-1.
///
/// So this limit finds blocks that are joined wrongly, or a pass that takes the wrong rows. The
/// arithmetic of a block is held by `BLOCK_LIMIT`.
const LIMIT: f64 = 2e-2;
const ROW: usize = WIDTH as usize;
const EXPERTS: usize = 256;

/// What the reference gives for a text.
pub struct Expected<'a> {
    pub reference: Reference<'a>,
    pub run: Run,
    /// The root mean square that the errors of an output may have.
    pub limit: f64,
    text: Vec<u32>,
    captures: Vec<usize>,
}

/// How far what a block adds may be from the reference, when both start from the same
/// streams. In passes of 1 to 14 rows, rounding to BF16 gives up to 5.9e-3 on
/// the M5 Pro and 5.8e-3 in the emulation. GitHub's Mac has shown less than 8e-3.
const BLOCK_LIMIT: f64 = 9e-3;
/// The same for the final mix alone, which gives up to 1.7e-3 on both.
const HEAD_LIMIT: f64 = 3e-3;

/// Compares each block alone: the reference starts it from the engine's own streams, so
/// no error goes from one block into the next. `streams` has those before each block and
/// after the last one, and `experts` the choices of each block, both for every token from
/// the start of the text on.
pub fn blocks_agree(
    reference: &Reference<'_>,
    text: &[u32],
    streams: &[Vec<f32>],
    experts: &[Vec<u32>],
    hidden: &[f32],
) -> bool {
    let mut report = Report::default();
    report.compare(
        "streams of the embedding",
        0.0,
        &reference.embed(text).unwrap(),
        &streams[0],
    );
    for (block, (pair, experts)) in streams.windows(2).zip(experts).enumerate() {
        let mut expected = pair[0].clone();
        reference
            .block(
                block,
                text,
                &mut expected,
                KeyValues::Int8,
                Some(experts),
                |_| Ok(()),
            )
            .unwrap();
        // What the block adds, because the streams that it only passes on hide an error.
        let added = |after: &[f32]| {
            after
                .iter()
                .zip(&pair[0])
                .map(|(after, before)| after - before)
                .collect::<Vec<_>>()
        };
        report.compare_rounded(
            format!("what block {block} adds"),
            BLOCK_LIMIT,
            &added(&expected),
            &added(&pair[1]),
        );
    }
    let last = streams.last().expect("there are blocks");
    report.compare_rounded(
        "rows of the head",
        HEAD_LIMIT,
        &reference.output_mix(last).unwrap(),
        hidden,
    );
    println!("{report}");
    report.passed()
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
        Self {
            reference,
            run,
            limit: LIMIT,
            text: text.to_vec(),
            captures: captures.to_vec(),
        }
    }

    /// Whether the rows are those of the reference. Rounding can swap two experts with
    /// almost the same score. That changes the rows of the later tokens too, through the
    /// state and the attention, so the reference takes the experts of the engine. These
    /// have to be exactly the best of the engine's own scores, and the scores are held to
    /// the limit like any other output. So a swap needs no limit of its own.
    pub fn agrees(&self, found: Found<'_>) -> bool {
        let (mut report, mut exact, mut swaps) = (Report::default(), true, Vec::new());
        let see = |stage: Stage<'_>| {
            let Stage::ExpertMix { block, mixed, .. } = stage else {
                return Ok(());
            };
            let (order, sorted) = self.reference.best_experts(block, &mixed.output, EXPERTS)?;
            let mut expected = vec![0.0; sorted.len()];
            for (at, (expert, score)) in order.iter().zip(&sorted).enumerate() {
                expected[at / EXPERTS * EXPERTS + *expert as usize] = *score;
            }
            report.compare_rounded(
                format!("scores of the experts in block {block}"),
                self.limit,
                &expected,
                &found.routed[block],
            );

            let taken = &found.experts[block];
            let used = taken.len() / self.text.len();
            for (token, (taken, scores)) in taken
                .chunks(used)
                .zip(found.routed[block].chunks(EXPERTS))
                .enumerate()
            {
                let mut best: Vec<_> = (0..EXPERTS as u32).collect();
                best.sort_by(|&one, &other| {
                    scores[other as usize]
                        .total_cmp(&scores[one as usize])
                        .then(one.cmp(&other))
                });
                exact &= best[..used] == *taken;
                if taken
                    .iter()
                    .any(|expert| !order[token * EXPERTS..][..used].contains(expert))
                {
                    swaps.push((block, token));
                }
            }
            Ok(())
        };
        let run = self
            .reference
            .run_through(
                &self.text,
                KeyValues::Int8,
                &self.captures,
                found.experts,
                see,
            )
            .unwrap();
        for ((block, expected), found) in
            self.captures.iter().zip(&run.captures).zip(found.captures)
        {
            report.compare_rounded(
                format!("rows after block {block}"),
                self.limit,
                expected,
                found,
            );
        }
        report.compare_rounded("rows of the head", self.limit, &run.hidden, found.hidden);
        report.compare_rounded(
            "scores",
            self.limit,
            &self.reference.logits(&run.hidden).unwrap(),
            found.scores,
        );
        println!("{report}");
        println!("Swaps as block and token: {swaps:?}. The experts are the best of their scores: {exact}");
        report.passed() && exact
    }
}
