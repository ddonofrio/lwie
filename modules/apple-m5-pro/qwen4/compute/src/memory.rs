//! What each part of the engine may hold, and how many experts fit in the rest.
//!
//! The ceiling is a bound on the footprint of the process. Keys and values grow
//! with the context, and the expert store gives them the room.

use crate::engine::state_bytes;
use crate::qwen4::{ATTENTION_INTERVAL, EXPERTS, LAYERS};
use std::{fmt, io};

/// Process footprint that the engine stays under: the peak of Splash's processes
/// on a request of 100,000 tokens, 19.03 GB in `benchmarks/results/qwen4-splash-baseline`,
/// plus the 1 GB that the project allows. A new baseline changes it here.
pub const CEILING: u64 = 20_030_000_000;
/// Left empty for the image model, as much as Splash holds for it.
pub const IMAGE_RESERVE: u64 = 901_939_200;
pub const CONTEXT: u64 = 131_072;

/// One routed expert in the file and in every layout of the store.
pub const EXPERT_BYTES: u64 = 1_703_936;
/// All the routed experts of the trunk.
pub const ALL_EXPERTS: u64 = LAYERS as u64 * EXPERTS;
/// A prompt goes through all the experts of a block, so the store never holds fewer.
pub const FEWEST_SLOTS: u64 = EXPERTS;

/// Keys, values, their scales and the index keys of one token in the ten attention blocks.
pub const KEY_VALUE_BYTES: u64 = 11_040;
/// Tokens that one extent of keys and values holds. The context grows by extents.
pub const EXTENT_TOKENS: u64 = 4096;
/// Splash's process keeps its size up to about this context and then grows with keys
/// and values: 17.87 GB on short prompts, 18.12 at 32,000 tokens and 18.86 at 100,000.
pub const SHORT_TOKENS: u64 = 3 * EXTENT_TOKENS;
/// `Limits::short_saving` of the module. With the tables read from their files it keeps the
/// process within 1 GB of Splash's, with 50 MB of it given to the copy of a prompt's state.
pub const SHORT_SAVING: u64 = 384_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub ceiling: u64,
    pub image_reserve: u64,
    /// Tokens that the context can reach.
    pub context: u64,
    /// A smaller store than the bytes allow, for a model with fewer experts or a test.
    pub most_slots: u64,
    /// Bytes under the ceiling that stay unused while the context holds up to
    /// `SHORT_TOKENS` tokens. Keys and values past them take these first, so that the
    /// store keeps its slots until the process reaches the ceiling.
    pub short_saving: u64,
    /// Reads the rows of the token embedding from the file.
    pub stream_embedding: bool,
    /// Reads the rows of the draft's two tables from their file.
    pub stream_draft: bool,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            ceiling: CEILING,
            image_reserve: IMAGE_RESERVE,
            context: CONTEXT,
            most_slots: ALL_EXPERTS,
            short_saving: 0,
            stream_embedding: false,
            stream_draft: false,
        }
    }
}

/// The bytes of the parts that keep their size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parts {
    /// `dense::Layout::total`.
    pub dense: u64,
    pub draft: u64,
    /// Recurrent state, histories and the rows of a cycle.
    pub state: u64,
    /// Rows of the n-gram table. A larger cache found as many on replies (QWEN4-37).
    pub ngram_cache: u64,
    /// Scores, norms and selection of the output head, for passes of up to 16 rows.
    pub head: u64,
    /// Scores and lists of the blocks that attention chooses in a long context.
    pub choice: u64,
    /// The host process, pipelines, command memory, the tokenizer and memory held
    /// for a moment, such as experts and n-gram rows on their way from the SSD.
    pub process: u64,
}

impl Parts {
    /// The design's sizes beside the dense weights of the file. Each ticket that
    /// builds a part replaces its size with the one it measures.
    pub fn planned(dense: u64) -> Self {
        Self {
            dense,
            draft: 406_208_512,
            state: state_bytes((LAYERS - LAYERS / ATTENTION_INTERVAL) as u64),
            ngram_cache: 32 << 20,
            head: 20_503_360,
            choice: 3_350_528,
            process: 100_000_000,
        }
    }

    pub fn named(&self) -> [(&'static str, u64); 7] {
        [
            ("dense", self.dense),
            ("draft", self.draft),
            ("state", self.state),
            ("ngram_cache", self.ngram_cache),
            ("head", self.head),
            ("choice", self.choice),
            ("process", self.process),
        ]
    }

    fn total(&self) -> Option<u64> {
        self.named()
            .iter()
            .try_fold(0_u64, |sum, (_, bytes)| sum.checked_add(*bytes))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub limits: Limits,
    pub parts: Parts,
    /// What experts, keys and values share.
    shared: u64,
}

impl Plan {
    /// Fails when a context leaves too few slots.
    pub fn new(limits: Limits, parts: Parts) -> io::Result<Self> {
        let taken = parts
            .total()
            .and_then(|bytes| bytes.checked_add(limits.image_reserve));
        let shared = taken
            .and_then(|bytes| limits.ceiling.checked_sub(bytes))
            .ok_or_else(|| {
                invalid(format!(
                    "A memory ceiling of {} bytes does not hold the fixed parts of the model",
                    limits.ceiling
                ))
            })?;
        let plan = Self {
            limits,
            parts,
            shared,
        };
        let needed = key_value_bytes(limits.context)
            .and_then(|bytes| bytes.checked_add(FEWEST_SLOTS * EXPERT_BYTES));
        if needed.is_none_or(|bytes| bytes > shared) {
            return Err(invalid(format!(
                "A context of {} tokens leaves fewer than {FEWEST_SLOTS} expert slots under a memory ceiling of {} bytes",
                limits.context, limits.ceiling
            )));
        }
        if limits.most_slots >= FEWEST_SLOTS && plan.slots(SHORT_TOKENS) < FEWEST_SLOTS {
            return Err(invalid(format!(
                "A short saving of {} bytes leaves fewer than {FEWEST_SLOTS} expert slots",
                limits.short_saving
            )));
        }
        Ok(plan)
    }

    /// Expert slots while the context holds `tokens`, at most the planned context.
    pub fn slots(&self, tokens: u64) -> u64 {
        self.slots_beside(tokens, 0)
    }

    /// Expert slots when `bytes` more are taken for something else.
    pub fn slots_beside(&self, tokens: u64, bytes: u64) -> u64 {
        let held = key_value_bytes(tokens.min(self.limits.context))
            .expect("`new` checked the whole context");
        // What a context of this size leaves unused under the ceiling.
        let grown = held.saturating_sub(key_value_bytes(SHORT_TOKENS).expect("three extents"));
        let unused = self.limits.short_saving.saturating_sub(grown);
        ((self.shared - held)
            .saturating_sub(bytes)
            .saturating_sub(unused)
            / EXPERT_BYTES)
            .min(self.limits.most_slots)
            .min(ALL_EXPERTS)
    }
}

pub const fn extent_bytes() -> u64 {
    EXTENT_TOKENS * KEY_VALUE_BYTES
}

/// The whole extents that `tokens` take, or none past 64 bits.
pub fn key_value_bytes(tokens: u64) -> Option<u64> {
    tokens.div_ceil(EXTENT_TOKENS).checked_mul(extent_bytes())
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl fmt::Display for Plan {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (name, bytes) in self.parts.named() {
            writeln!(out, "{name:<16} {bytes:>14}")?;
        }
        writeln!(
            out,
            "{:<16} {:>14}",
            "image_reserve", self.limits.image_reserve
        )?;
        writeln!(out, "{:<16} {:>14}", "ceiling", self.limits.ceiling)?;
        for tokens in [0, self.limits.context] {
            writeln!(out, "slots at {tokens} tokens: {}", self.slots(tokens))?;
        }
        Ok(())
    }
}
