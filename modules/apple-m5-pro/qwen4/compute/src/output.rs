//! From the final rows to tokens: the scores of the vocabulary, the best of each
//! row and the sampler. `../../head.md` explains the parts.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod head;
pub mod parts;
pub mod penalties;
pub mod sampler;

use std::cmp::Ordering;

/// The most tokens that the device selects for a row.
pub const MOST_KEPT: usize = 128;

/// The limit of the relative error of `Selection::encode_whole`. A thread adds
/// fewer than 1,000 single numbers, each with half a unit of rounding at most.
pub const WHOLE_ERROR: f64 = 1e-4;

/// The ID of an empty place in a selection, whose score is minus infinity.
pub const NO_TOKEN: u32 = u32::MAX;

/// Tokens that share a word of a mask and a block of the selection.
pub const BLOCK: usize = 32;

pub const SOURCE: &str = include_str!("output/select.metal");

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub id: u32,
    pub score: f32,
}

/// The best `keep` tokens of a row of scores, or all of them if there are fewer:
/// the higher score first, and the lower ID first among equals. A NaN is no score.
/// `admitted` has a bit for each token, the lowest of the first word for token 0.
///
/// This is the scalar form of the selection, and serves a row that the tokens
/// selected on the device do not decide.
pub fn best_of(scores: &[f32], admitted: Option<&[u32]>, keep: usize) -> Vec<Candidate> {
    let order = |a: &Candidate, b: &Candidate| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(Ordering::Equal)
            .then(a.id.cmp(&b.id))
    };
    let mut all: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(id, score)| {
            !score.is_nan()
                && admitted.is_none_or(|words| words[id / BLOCK] >> (id % BLOCK) & 1 == 1)
        })
        .map(|(id, &score)| Candidate {
            id: id as u32,
            score,
        })
        .collect();
    if keep == 0 {
        return Vec::new();
    }
    if keep < all.len() {
        all.select_nth_unstable_by(keep - 1, order);
        all.truncate(keep);
    }
    all.sort_unstable_by(order);
    all
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use {
    device::Selection,
    head::{Head, Scored, MOST_SKIPPING, MOST_SOUGHT},
};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Candidate, BLOCK, MOST_KEPT, NO_TOKEN, SOURCE};
    use crate::dense_product::Rows;
    use crate::metal::{Command, Device, Pipeline, View};
    use std::io;

    const WORD: usize = size_of::<u32>();
    /// SIMD groups in a threadgroup of the first kernel.
    const SIMDS: usize = 4;
    const SELECT_THREADS: usize = 256;

    /// The kernels that select the best tokens of rows of scores.
    #[derive(Debug)]
    pub struct Selection {
        blocks: Pipeline,
        /// For up to 32 tokens, up to 64 and up to 128.
        tokens: [Pipeline; 3],
        /// Adds the weights of the whole vocabulary.
        whole: Pipeline,
        /// The best key of each block, for each row.
        keys: View,
        vocabulary: usize,
        rows: usize,
        /// Blocks that a threadgroup of the first kernel reads.
        span: usize,
    }

    impl Selection {
        /// For passes of up to `rows` rows.
        pub fn new(device: &Device, vocabulary: usize, rows: usize) -> io::Result<Self> {
            Self::compile(device, vocabulary, rows, SIMDS)
        }

        /// With `simds` SIMD groups in a threadgroup of the first kernel.
        pub fn compile(
            device: &Device,
            vocabulary: usize,
            rows: usize,
            simds: usize,
        ) -> io::Result<Self> {
            // The first level of the kernel for 32 tokens holds that many groups of blocks.
            if vocabulary == 0 || rows == 0 || vocabulary > BLOCK.pow(4) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("No selection of {rows} rows over {vocabulary} tokens"),
                ));
            }
            let compile = |most: usize, name: &str, threads| {
                device
                    .library(SOURCE, &[("SIMDS", simds as i64), ("MOST", most as i64)])?
                    .pipeline(name, threads)
            };
            Ok(Self {
                blocks: compile(32, "lwie_best_blocks", simds * 32)?,
                tokens: [
                    compile(32, "lwie_best_tokens", SELECT_THREADS)?,
                    compile(64, "lwie_best_tokens", SELECT_THREADS)?,
                    compile(MOST_KEPT, "lwie_best_tokens", SELECT_THREADS)?,
                ],
                whole: compile(32, "lwie_whole_weight", SELECT_THREADS)?,
                keys: device
                    .buffer(rows * vocabulary.div_ceil(BLOCK) * WORD)?
                    .whole(),
                vocabulary,
                rows,
                span: simds * 32,
            })
        }

        /// Bytes that `best` needs for a selection.
        pub const fn bytes(keep: usize, rows: usize) -> usize {
            rows * keep * 2 * WORD
        }

        /// Writes the best `keep` tokens of each row into `best`, which `read`
        /// reads. `admitted` has a word for each 32 tokens, row after row, as
        /// `best_of` reads them.
        ///
        /// Has a barrier inside, and none before or after. Two selections of one
        /// command need a barrier between them, because they share their keys.
        pub fn encode(
            &self,
            command: &mut Command,
            scores: Rows<'_>,
            admitted: Option<&View>,
            keep: usize,
            best: &View,
            rows: usize,
        ) {
            self.encode_blocks(command, scores, admitted, rows);
            command.barrier();
            self.encode_tokens(command, scores, admitted, keep, best, rows);
        }

        /// The first kernel of `encode`: the best key of each block. The timing runs
        /// the two apart.
        pub fn encode_blocks(
            &self,
            command: &mut Command,
            scores: Rows<'_>,
            admitted: Option<&View>,
            rows: usize,
        ) {
            let constants = self.constants(scores, admitted, 1, rows);
            let groups = rows * self.vocabulary.div_ceil(BLOCK).div_ceil(self.span);
            // The place of the mask is never empty.
            command.dispatch(
                &self.blocks,
                &[scores.view, admitted.unwrap_or(scores.view), &self.keys],
                &constants,
                groups,
            );
        }

        /// The second kernel, which reads the keys of the first.
        pub fn encode_tokens(
            &self,
            command: &mut Command,
            scores: Rows<'_>,
            admitted: Option<&View>,
            keep: usize,
            best: &View,
            rows: usize,
        ) {
            assert!(
                Self::bytes(keep, rows) <= best.length(),
                "No room for {keep} tokens in {rows} rows"
            );
            let constants = self.constants(scores, admitted, keep, rows);
            let mask = admitted.unwrap_or(scores.view);
            command.dispatch(
                &self.tokens[usize::from(keep > 32) + usize::from(keep > 64)],
                &[scores.view, mask, &self.keys, best],
                &constants,
                rows,
            );
        }

        /// Adds the weights of every token of each row, relative to its best one, as
        /// `sampler::Settings::odds_within` takes them. A row has one single number
        /// in `weights`. Needs the keys of `encode_blocks` behind a barrier, so it can
        /// run beside `encode_tokens`.
        pub fn encode_whole(
            &self,
            command: &mut Command,
            scores: Rows<'_>,
            admitted: Option<&View>,
            temperature: f32,
            weights: &View,
            rows: usize,
        ) {
            assert!(
                rows * WORD <= weights.length(),
                "No room for {rows} weights"
            );
            let [vocabulary, blocks, count, stride, keep, masked] =
                self.constants(scores, admitted, 1, rows);
            let constants = [
                vocabulary,
                blocks,
                count,
                stride,
                keep,
                masked,
                temperature.to_bits(),
            ];
            command.dispatch(
                &self.whole,
                &[
                    scores.view,
                    admitted.unwrap_or(scores.view),
                    &self.keys,
                    weights,
                ],
                &constants,
                rows,
            );
        }

        /// The best key of each block, which `encode_blocks` writes and `encode_tokens` reads.
        pub(super) fn keys(&self) -> &View {
            &self.keys
        }

        /// Panics when an operand is too small.
        fn constants(
            &self,
            scores: Rows<'_>,
            admitted: Option<&View>,
            keep: usize,
            rows: usize,
        ) -> [u32; 6] {
            let blocks = self.vocabulary.div_ceil(BLOCK);
            assert!(
                (1..=MOST_KEPT).contains(&keep) && (1..=self.rows).contains(&rows),
                "No selection of {keep} tokens in {rows} rows"
            );
            assert!(
                scores.stride >= self.vocabulary
                    && ((rows - 1) * scores.stride + self.vocabulary) * WORD
                        <= scores.view.length()
            );
            assert!(admitted.is_none_or(|words| rows * blocks * WORD <= words.length()));
            [
                self.vocabulary,
                blocks,
                rows,
                scores.stride,
                keep,
                admitted.is_some().into(),
            ]
            .map(|value| value as u32)
        }

        /// The tokens of one row, best first. There are fewer than `keep` when the
        /// row admits fewer.
        ///
        /// # Safety
        /// No command writes `best` during the call.
        pub unsafe fn read(best: &View, keep: usize, row: usize) -> Vec<Candidate> {
            // SAFETY: the caller leaves the bytes alone.
            let words: Vec<u32> = unsafe { best.read(row * keep * 2, keep * 2) };
            words
                .as_chunks::<2>()
                .0
                .iter()
                .take_while(|[id, _]| *id != NO_TOKEN)
                .map(|&[id, score]| Candidate {
                    id,
                    score: f32::from_bits(score),
                })
                .collect()
        }
    }
}
