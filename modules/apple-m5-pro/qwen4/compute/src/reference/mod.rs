//! The scalar forward pass of the trunk and of the prediction block, in f32 on the CPU.
//!
//! Its purpose is to be right and readable: device code is compared with it, and
//! it records what later work needs. `../../REFERENCE.md` cites the source of
//! every formula and states the order of every sum.
//!
//! One call runs one text sequence from its start. The pass goes block by block
//! over all positions, so each block's weights are read once.

mod blocks;
mod draft;
mod opinion;
pub mod record;
pub(crate) mod weights;

use crate::gguf::{Directory, Tensor, Value};
use crate::qwen4::{self, LayoutError, Prediction, Trunk};
use std::{io, path::Path};
use weights::Weights;

pub use blocks::{
    ngram_rows, AttentionOutput, ExpertsOutput, Mixed, RecurrentOutput, Stored, NO_EXPERT,
};
pub use draft::DraftStep;
pub use opinion::{round_to_q4, Form};

/// Blocks whose output the DFlash2 draft of Splash reads.
pub const DRAFT_BLOCKS: [usize; 5] = [19, 23, 27, 31, 35];

/// Experts recorded for each guess of the next block's routes.
pub const NEXT_EXPERTS: usize = 16;

/// The sizes and constants that the formulas use.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub width: usize,
    pub streams: usize,
    pub epsilon: f32,
    pub experts_used: usize,
    pub expert_width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head: usize,
    /// Leading values of a head that are rotated.
    pub rope_dimensions: usize,
    pub rope_base: f64,
    pub indexer_heads: usize,
    pub indexer_head: usize,
    /// Consecutive tokens in a block of the sparse selection.
    pub pool: usize,
    /// Tokens in the selected blocks of one position.
    pub budget: usize,
    pub recurrent_head: usize,
    pub recurrent_key_heads: usize,
    pub recurrent_value_heads: usize,
    /// Taps of both convolutions.
    pub taps: usize,
    pub ngram_block: usize,
    pub ngram_size: usize,
    pub ngram_heads: usize,
    pub end_token: u32,
}

impl Config {
    /// The supported file's values. `qwen4::bind` has checked the integer keys, and
    /// this checks the other keys that change a formula.
    pub fn supported(directory: &Directory) -> Result<Self, LayoutError> {
        let fail = |key: &str, expected: &str| {
            let found = directory.metadata.get(&format!("qwen4exp.{key}"));
            let shown = found.map_or("missing".into(), |value| format!("{value:?}"));
            Err(LayoutError(format!(
                "Metadata qwen4exp.{key} is {shown}; expected {expected}"
            )))
        };
        let get = |key: &str| directory.metadata.get(&format!("qwen4exp.{key}"));

        const EPSILON: f32 = 1e-6;
        if !matches!(get("attention.layer_norm_rms_epsilon"), Some(Value::Float(value)) if *value as f32 == EPSILON)
        {
            return fail("attention.layer_norm_rms_epsilon", "1e-6");
        }
        // Text gives the three position axes the same value, so only the number
        // of rotated pairs that they cover changes the result.
        let sections = "sections of 32 rotated pairs over the first three axes";
        match get("rope.dimension_sections") {
            Some(Value::Integers(values))
                if values.iter().take(3).sum::<u64>() == 32
                    && values.iter().skip(3).all(|&pairs| pairs == 0) => {}
            _ => return fail("rope.dimension_sections", sections),
        }
        // llama.cpp reads these keys when a file has them. The supported formulas
        // use the neutral value of each.
        for (key, neutral) in [
            ("expert_weights_scale", 1.0),
            ("rope.scaling.factor", 1.0),
            ("attention.scale", 0.0),
        ] {
            if !matches!(get(key), None | Some(Value::Float(0.0)))
                && get(key) != Some(&Value::Float(neutral))
            {
                return fail(key, "no value");
            }
        }
        // 1 is llama.cpp's softmax.
        if !matches!(get("expert_gating_func"), None | Some(Value::Integer(1))) {
            return fail("expert_gating_func", "no value or 1");
        }
        if get("rope.scaling.type").is_some_and(|value| *value != Value::Text("none".into())) {
            return fail("rope.scaling.type", "no value");
        }
        let attends =
            |block: usize| block % qwen4::ATTENTION_INTERVAL == qwen4::ATTENTION_INTERVAL - 1;
        // The prediction block, the last one, has full attention too.
        let blocks =
            || (0..=qwen4::LAYERS).map(|block| attends(block) || block == qwen4::PREDICTION_BLOCK);
        let recurrent = blocks().map(|attends| u64::from(!attends)).collect();
        if get("attention.recurrent_layers") != Some(&Value::Integers(recurrent)) {
            return fail(
                "attention.recurrent_layers",
                "0 in every fourth block and in block 40, and 1 in the others",
            );
        }
        const POOL: u64 = 4;
        let ratios = blocks()
            .map(|attends| if attends { POOL } else { 0 })
            .collect();
        if get("attention.compress_ratios") != Some(&Value::Integers(ratios)) {
            return fail(
                "attention.compress_ratios",
                "4 in every fourth block and in block 40, and 0 in the others",
            );
        }
        Ok(Self {
            width: qwen4::WIDTH as usize,
            streams: qwen4::STREAMS as usize,
            epsilon: EPSILON,
            experts_used: 8,
            expert_width: qwen4::EXPERT_WIDTH as usize,
            heads: qwen4::HEADS as usize,
            kv_heads: qwen4::KV_HEADS as usize,
            head: qwen4::HEAD as usize,
            rope_dimensions: 64,
            rope_base: 1e7,
            indexer_heads: qwen4::INDEXER_HEADS as usize,
            indexer_head: qwen4::INDEXER_HEAD as usize,
            pool: POOL as usize,
            budget: 2048,
            recurrent_head: qwen4::RECURRENT_HEAD as usize,
            recurrent_key_heads: 16,
            recurrent_value_heads: qwen4::RECURRENT_RANK as usize,
            taps: qwen4::CONVOLUTION as usize,
            ngram_block: qwen4::NGRAM_BLOCK,
            ngram_size: qwen4::NGRAM_SIZE,
            ngram_heads: qwen4::NGRAM_HEADS,
            end_token: 248_044,
        })
    }
}

/// How the attention blocks keep keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyValues {
    F32,
    /// Codes from -127 to 127 with one scale for each token, head and side, as
    /// Splash stores them.
    Int8,
    /// `Int8`, with the index key of each block of tokens rounded to BF16. The
    /// engine stores them so, and close scores can then choose other blocks.
    Int8Bf16,
}

/// Which of the experts that a row chose run. The best one always does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rule {
    /// Those whose weight is at least this.
    Under(f32),
    /// This many, the best first.
    Best(usize),
    /// The fewest whose weights add up to this.
    Share(f32),
}

/// Leaves the weakest experts of a row out, to measure what that costs. The model
/// runs them all, so nothing else in the crate uses this.
#[derive(Debug, Clone, PartialEq)]
pub struct Weakest {
    pub rule: Rule,
    /// Scales the weights that stay, so that they add up to one again.
    pub scaled: bool,
    /// The trunk's blocks that do so. `None` means all of them.
    pub blocks: Option<Vec<usize>>,
}

impl Weakest {
    /// Gives the experts that do not run a weight of zero. `weights` are one row's, the
    /// best first, and add up to one.
    pub fn apply(&self, weights: &mut [f32]) {
        let kept = match self.rule {
            Rule::Under(limit) => weights
                .iter()
                .take_while(|&&weight| weight >= limit)
                .count(),
            Rule::Best(count) => count.min(weights.len()),
            Rule::Share(share) => {
                let mut before = 0.0;
                weights
                    .iter()
                    .take_while(|&&weight| {
                        let needed = before < f64::from(share);
                        before += f64::from(weight);
                        needed
                    })
                    .count()
            }
        }
        .max(1);
        weights[kept..].fill(0.0);
        if self.scaled {
            let sum: f32 = weights.iter().sum();
            weights.iter_mut().for_each(|weight| *weight /= sum);
        }
    }
}

#[derive(Debug)]
pub struct Reference<'a> {
    config: Config,
    trunk: Trunk<'a>,
    prediction: Prediction<'a>,
    weights: Weights,
    weakest: Option<Weakest>,
}

/// What one run gives. Rows are in token order.
#[derive(Debug)]
pub struct Run {
    /// For each block, the experts of each token, best first.
    pub experts: Vec<Vec<u32>>,
    /// The weight of each of `experts`.
    pub expert_weights: Vec<Vec<f32>>,
    /// For each block but the first, its `NEXT_EXPERTS` best experts for the row
    /// that the experts of the block before it read, best first. Splash reads
    /// experts ahead with this guess.
    pub next_experts: Vec<Vec<u32>>,
    /// The raw router score of each of `next_experts`.
    pub next_scores: Vec<Vec<f32>>,
    /// For each requested block, the row that the next block's mixer reads.
    pub captures: Vec<Vec<f32>>,
    /// All the streams after the last block. The prediction block reads them.
    pub residual: Vec<f32>,
    /// The final mix, which the head reads.
    pub hidden: Vec<f32>,
}

/// One stage of a pass with what it reads and gives, a row for each token.
#[derive(Debug, Clone, Copy)]
pub enum Stage<'a> {
    Embedding {
        tokens: &'a [u32],
        streams: &'a [f32],
    },
    /// The n-gram embedding, which is added to the streams.
    Ngrams {
        tokens: &'a [u32],
        before: &'a [f32],
        after: &'a [f32],
    },
    MixerMix {
        block: usize,
        streams: &'a [f32],
        mixed: &'a Mixed,
    },
    /// The recurrent step or the attention of a block.
    Mixer {
        block: usize,
        input: &'a [f32],
        output: &'a [f32],
    },
    ExpertMix {
        block: usize,
        streams: &'a [f32],
        mixed: &'a Mixed,
    },
    Experts {
        block: usize,
        input: &'a [f32],
        experts: &'a ExpertsOutput,
    },
    /// The final mix. `Reference::logits` gives the scores of `hidden`.
    OutputMix {
        streams: &'a [f32],
        hidden: &'a [f32],
    },
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl<'a> Reference<'a> {
    /// `files` are the paths of the parts that the tensors name.
    pub fn new<P: AsRef<Path>>(
        config: Config,
        trunk: Trunk<'a>,
        prediction: Prediction<'a>,
        files: &[P],
    ) -> io::Result<Self> {
        Ok(Self {
            config,
            trunk,
            prediction,
            weights: Weights::open(files)?,
            weakest: None,
        })
    }

    /// Leaves the weakest experts out in every later run. The prediction block keeps all.
    pub fn leave_out(&mut self, weakest: Option<Weakest>) {
        self.weakest = weakest;
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn blocks(&self) -> usize {
        self.trunk.layers.len()
    }

    pub fn vocabulary(&self) -> usize {
        self.trunk.output.dimensions[1] as usize
    }

    /// Runs a sequence from its start. `captures` lists blocks before the last one.
    pub fn run(
        &self,
        tokens: &[u32],
        key_values: KeyValues,
        captures: &[usize],
    ) -> io::Result<Run> {
        self.collect(tokens, key_values, captures, None, |_| Ok(()))
    }

    /// The same with given experts, as `Run::experts` lists them, in place of the best
    /// ones. `see` gets every stage, as in `walk`.
    pub fn run_through(
        &self,
        tokens: &[u32],
        key_values: KeyValues,
        captures: &[usize],
        experts: &[Vec<u32>],
        see: impl FnMut(Stage<'_>) -> io::Result<()>,
    ) -> io::Result<Run> {
        let used = tokens.len() * self.config.experts_used;
        if experts.len() != self.blocks() || experts.iter().any(|block| block.len() != used) {
            return Err(invalid(format!(
                "Each of the {} blocks needs {used} experts",
                self.blocks()
            )));
        }
        self.collect(tokens, key_values, captures, Some(experts), see)
    }

    fn collect(
        &self,
        tokens: &[u32],
        key_values: KeyValues,
        captures: &[usize],
        given: Option<&[Vec<u32>]>,
        mut see: impl FnMut(Stage<'_>) -> io::Result<()>,
    ) -> io::Result<Run> {
        if let Some(block) = captures.iter().find(|&&block| block + 1 >= self.blocks()) {
            return Err(invalid(format!(
                "Block {block} has no next block to capture from"
            )));
        }
        let mut run = Run {
            experts: Vec::new(),
            expert_weights: Vec::new(),
            next_experts: Vec::new(),
            next_scores: Vec::new(),
            captures: vec![Vec::new(); captures.len()],
            residual: Vec::new(),
            hidden: Vec::new(),
        };
        self.pass(tokens, key_values, given, |stage| {
            see(stage)?;
            match stage {
                Stage::MixerMix { block, mixed, .. } => {
                    for (capture, _) in run
                        .captures
                        .iter_mut()
                        .zip(captures)
                        .filter(|(_, at)| **at + 1 == block)
                    {
                        capture.clone_from(&mixed.output);
                    }
                }
                Stage::ExpertMix { block, mixed, .. } if block + 1 < self.blocks() => {
                    let (chosen, scores) =
                        self.best_experts(block + 1, &mixed.output, NEXT_EXPERTS)?;
                    run.next_experts.push(chosen);
                    run.next_scores.push(scores);
                }
                Stage::Experts { experts, .. } => {
                    run.experts.push(experts.chosen.clone());
                    run.expert_weights.push(experts.weights.clone());
                }
                Stage::OutputMix { streams, hidden } => {
                    run.residual = streams.to_vec();
                    run.hidden = hidden.to_vec();
                }
                _ => {}
            }
            Ok(())
        })?;
        Ok(run)
    }

    /// Runs a sequence from its start and shows each stage as it ends, in the
    /// order of the pass. Nothing is kept, so the memory is that of one block.
    pub fn walk(
        &self,
        tokens: &[u32],
        key_values: KeyValues,
        see: impl FnMut(Stage<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        self.pass(tokens, key_values, None, see)
    }

    fn pass(
        &self,
        tokens: &[u32],
        key_values: KeyValues,
        given: Option<&[Vec<u32>]>,
        mut see: impl FnMut(Stage<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut streams = self.embed(tokens)?;
        see(Stage::Embedding {
            tokens,
            streams: &streams,
        })?;
        for block in 0..self.blocks() {
            self.block(
                block,
                tokens,
                &mut streams,
                key_values,
                given.map(|given| &given[block][..]),
                &mut see,
            )?;
        }
        let hidden = self.output_mix(&streams)?;
        see(Stage::OutputMix {
            streams: &streams,
            hidden: &hidden,
        })
    }

    /// Runs one block over `streams`, which are those before it for every token from the
    /// start of the text on, and leaves those after it. `given` and `see` are those of
    /// `run_through`.
    pub fn block(
        &self,
        block: usize,
        tokens: &[u32],
        streams: &mut [f32],
        key_values: KeyValues,
        given: Option<&[u32]>,
        mut see: impl FnMut(Stage<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        let layer = &self.trunk.layers[block];
        if block == self.config.ngram_block {
            let before = streams.to_vec();
            self.add_ngrams(tokens, streams)?;
            see(Stage::Ngrams {
                tokens,
                before: &before,
                after: streams,
            })?;
        }
        let mixed = self.mix(&layer.mixer_mix, streams)?;
        see(Stage::MixerMix {
            block,
            streams,
            mixed: &mixed,
        })?;
        let output = self.mixer(block, &mixed.output, key_values)?;
        see(Stage::Mixer {
            block,
            input: &mixed.output,
            output: &output,
        })?;
        self.combine(streams, &mixed, &output);

        let mixed = self.mix(&layer.expert_mix, streams)?;
        see(Stage::ExpertMix {
            block,
            streams,
            mixed: &mixed,
        })?;
        let weakest = self.weakest.as_ref().filter(|weakest| {
            weakest
                .blocks
                .as_ref()
                .is_none_or(|blocks| blocks.contains(&block))
        });
        let experts = self.route(
            &layer.experts,
            &mixed.output,
            &Form::default(),
            given,
            weakest,
        )?;
        see(Stage::Experts {
            block,
            input: &mixed.output,
            experts: &experts,
        })?;
        self.combine(streams, &mixed, &experts.output);
        if streams.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Block {block} gives a non-finite value"),
            ));
        }
        Ok(())
    }

    /// The final mix over the streams after the last block.
    pub fn output_mix(&self, streams: &[f32]) -> io::Result<Vec<f32>> {
        Ok(self.mix(&self.trunk.output_mix, streams)?.output)
    }

    /// The streams before the first block: copies of each token's embedding.
    pub fn embed(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let embeddings = self.embeddings(tokens)?;
        Ok(embeddings
            .chunks_exact(self.config.width)
            .flat_map(|row| row.repeat(self.config.streams))
            .collect())
    }

    fn embeddings(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        let vocabulary = self.trunk.embedding.dimensions[1];
        if let Some(token) = tokens.iter().find(|&&token| u64::from(token) >= vocabulary) {
            return Err(invalid(format!(
                "Token {token} is outside the vocabulary of {vocabulary}"
            )));
        }
        let mut rows = vec![0.0; tokens.len() * self.config.width];
        for (&token, row) in tokens.iter().zip(rows.chunks_exact_mut(self.config.width)) {
            self.weights
                .rows(self.trunk.embedding, token as usize, row)?;
        }
        Ok(rows)
    }

    /// The scores of the whole vocabulary for each row of `Run::hidden`.
    pub fn logits(&self, hidden: &[f32]) -> io::Result<Vec<f32>> {
        self.multiply(self.trunk.output, hidden)
    }

    /// Multiplies each row of `input` by a whole matrix.
    pub fn multiply(&self, tensor: &Tensor, input: &[f32]) -> io::Result<Vec<f32>> {
        let rows = tensor.dimensions.get(1).map_or(1, |&rows| rows as usize);
        self.weights.multiply(tensor, 0, rows, input)
    }
}
