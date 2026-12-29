//! The device memory of a draft, known before any of it is allocated.

use super::links;
use super::list::LISTED;
use super::pack::packed_bytes;
use super::{
    Folder, Vocabulary, BLOCK, CANDIDATES, DYNAMIC, HEAD, HEADS, INNER, KV, KV_HEADS, LEVELS,
    MOST_ROWS, QKV, RANK, WIDTH, WINDOW,
};
use crate::decode::Format;
use crate::qwen4::VOCABULARY;

const F32: usize = size_of::<f32>();
/// Positions whose sines and cosines the host keeps ready.
pub const ROPE_ROWS: usize = 2 * MOST_ROWS;
/// Slots of the window that a threadgroup of attention scores, and those groups
/// with the one of the block's own rows.
pub const TILES: usize = WINDOW / 128 + 1;
/// The step of `kernels.metal`: eight words and the rows that join.
pub const STEP_WORDS: usize = 8 + MOST_ROWS;

/// Eight rows for the matrix units, as `kernels.metal` lays them out: each value
/// in two BF16 numbers, a sum for each run of 64, and a sum of squares.
pub const fn split_bytes(inputs: usize) -> usize {
    33 * inputs
}

/// The buffers that the kernels hand rows through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Work {
    Step,
    Rope,
    /// The first rows of a run: the stream, and then its split form.
    Open,
    Captures,
    Context,
    ContextKv,
    Stream,
    /// The input of a part of a layer. Two take turns.
    InputA,
    InputB,
    Dynamic,
    /// What a product inside a part reads.
    Middle,
    Qkv,
    /// The queries of the block in BF16, for the matrix units.
    Queries,
    Partial,
    Marks,
    Hidden,
    Keys,
    /// The token of each row of the table of listed tokens, and those to copy.
    Listed,
    Changed,
    Logits,
    TileBests,
    Ids,
    Scores,
    Table,
    Odds,
}

impl Work {
    pub const ALL: [Self; 25] = [
        Self::Step,
        Self::Rope,
        Self::Open,
        Self::Captures,
        Self::Context,
        Self::ContextKv,
        Self::Stream,
        Self::InputA,
        Self::InputB,
        Self::Dynamic,
        Self::Middle,
        Self::Qkv,
        Self::Queries,
        Self::Partial,
        Self::Marks,
        Self::Hidden,
        Self::Keys,
        Self::Listed,
        Self::Changed,
        Self::Logits,
        Self::TileBests,
        Self::Ids,
        Self::Scores,
        Self::Table,
        Self::Odds,
    ];

    pub fn bytes(self, layers: usize, targets: usize) -> usize {
        let blocks = MOST_ROWS / BLOCK;
        match self {
            Self::Step => STEP_WORDS * F32,
            Self::Rope => ROPE_ROWS * HEAD * F32,
            Self::Open => BLOCK * WIDTH * F32 + split_bytes(WIDTH),
            Self::Captures => blocks * split_bytes(targets * WIDTH),
            Self::Context => blocks * split_bytes(WIDTH),
            Self::ContextKv => layers * MOST_ROWS * KV * F32,
            Self::Stream => BLOCK * WIDTH * F32,
            Self::InputA | Self::InputB | Self::Middle => split_bytes(WIDTH),
            Self::Dynamic => BLOCK * DYNAMIC * F32,
            Self::Qkv => BLOCK * QKV * F32,
            Self::Queries => HEADS * BLOCK * HEAD * 2,
            Self::Partial => HEADS * BLOCK * TILES * HEAD * F32,
            Self::Marks => HEADS * BLOCK * TILES * 2 * F32,
            Self::Hidden => split_bytes(INNER),
            Self::Keys => BLOCK * RANK * F32,
            Self::Listed | Self::Changed => LISTED * size_of::<u32>(),
            Self::Logits => LEVELS * Vocabulary::Whole.rows() * F32,
            Self::TileBests => LEVELS * Vocabulary::Whole.rows() / 32 * F32,
            Self::Ids | Self::Scores => LEVELS * CANDIDATES * F32,
            Self::Table | Self::Odds => LEVELS * CANDIDATES * CANDIDATES * F32,
        }
    }
}

/// The matrices of one layer, in the order of their use.
const LAYER_MATRICES: [(usize, usize); 6] = [
    (DYNAMIC, WIDTH),
    (QKV, WIDTH),
    (WIDTH, HEADS * HEAD),
    (DYNAMIC, WIDTH),
    (2 * INNER, WIDTH),
    (WIDTH, INNER),
];
/// The norms of queries and keys, a norm for each part, and the taps of both.
const LAYER_VECTORS: usize = 2 * HEAD + 2 * WIDTH + 2 * 4 * WIDTH;

/// How the window's keys and values are stored, and what attends to them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Window {
    /// In the general registers. FP16 changes some of the last candidates.
    Fp32,
    Fp16,
    /// In the matrix units. Once the window is full, every row of the block leaves
    /// out its oldest tokens, one less than the block has rows.
    #[default]
    Bf16,
    Int8,
}

impl Window {
    pub const fn bits(self) -> usize {
        match self {
            Self::Fp32 => 32,
            Self::Fp16 | Self::Bf16 => 16,
            Self::Int8 => 8,
        }
    }

    pub const fn in_matrix_units(self) -> bool {
        matches!(self, Self::Bf16 | Self::Int8)
    }

    /// A key and a value for each slot, and in int8 their scales.
    const fn bytes(self) -> usize {
        let scale = if matches!(self, Self::Int8) { F32 } else { 0 };
        2 * KV_HEADS * WINDOW * (HEAD * self.bits() / 8 + scale)
    }
}

/// Every offset in the draft's memory is a multiple of this.
pub const ALIGNMENT: usize = 256;

/// Bytes of each of the draft's buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sizes {
    /// The matrices in 4 bits.
    pub matrices: usize,
    /// Norms and taps in FP32.
    pub vectors: usize,
    /// The two tables that link a guess with the one before it, in BF16, or what stays
    /// in memory of them.
    pub books: usize,
    /// Keys and values of the window.
    pub cache: usize,
    /// The head's rows of the listed tokens, in the order of the head.
    pub listed: usize,
    pub work: usize,
}

impl Sizes {
    pub fn new(folder: &Folder, window: Window) -> Self {
        let (layers, targets) = (folder.layers, folder.targets.len());
        let own: usize = LAYER_MATRICES
            .iter()
            .map(|&(outputs, inputs)| packed_bytes(outputs, inputs))
            .sum();
        Self {
            matrices: packed_bytes(WIDTH, targets * WIDTH)
                + layers * own
                + packed_bytes(RANK, WIDTH),
            vectors: (WIDTH + layers * LAYER_VECTORS) * F32,
            books: 2 * VOCABULARY as usize * RANK * 2,
            cache: layers * window.bytes(),
            listed: LISTED * WIDTH / Format::Q6_K.block_values() * Format::Q6_K.block_bytes(),
            work: Work::ALL
                .iter()
                .map(|part| part.bytes(layers, targets).next_multiple_of(ALIGNMENT))
                .sum(),
        }
    }

    /// With the kernels of a load.
    pub fn planned(folder: &Folder) -> Self {
        Self::new(folder, Window::default())
    }

    /// The bytes that a plan holds for a draft, with its two tables in their file or not.
    pub fn of_plan(folder: &Folder, streams: bool) -> u64 {
        let sizes = Self::planned(folder);
        (if streams { sizes.streaming() } else { sizes }).total() as u64
    }

    /// With the two tables in their file.
    pub fn streaming(self) -> Self {
        Self {
            books: links::BYTES,
            ..self
        }
    }

    pub fn total(&self) -> usize {
        self.matrices + self.vectors + self.books + self.cache + self.listed + self.work
    }
}
