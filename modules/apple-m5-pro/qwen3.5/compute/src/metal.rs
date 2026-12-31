//! Host-side ABI for the first packed Metal kernel. No Metal device is opened here.

use std::{io, mem::size_of};
use crate::q8::{Q8_BYTES, Q8_VALUES};

pub const Q8_MATVEC_SOURCE: &str = include_str!("q8_matvec.metal");
pub const Q8_MATVEC_ENTRY: &str = "lwie_q8_matvec";
/// Check the compiled pipeline's execution width before submitting this launch.
pub const Q8_SIMD_WIDTH: u32 = 32;
const ROWS_PER_GROUP: u32 = 4;

#[derive(Clone)]
pub struct Q8Dispatch {
    pub threadgroups: u32,
    pub threads_per_group: u32,
    pub weights_bytes: usize,
    pub input_bytes: usize,
    pub output_bytes: usize,
    rows: u32,
    blocks: u32,
}

impl Q8Dispatch {
    pub fn new(rows: usize, columns: usize) -> io::Result<Self> {
        fn invalid() -> io::Error {
            io::Error::new(io::ErrorKind::InvalidInput, "Invalid Metal Q8_0 matrix dimensions")
        }

        if rows == 0 || columns == 0 || columns % Q8_VALUES != 0 {
            return Err(invalid());
        }
        let blocks = columns / Q8_VALUES;
        let shader_rows = u32::try_from(rows).map_err(|_| invalid())?;
        let shader_blocks = u32::try_from(blocks).map_err(|_| invalid())?;
        let threadgroups = 1 + (shader_rows - 1) / ROWS_PER_GROUP;
        Ok(Self {
            threadgroups,
            threads_per_group: ROWS_PER_GROUP * Q8_SIMD_WIDTH,
            weights_bytes: rows.checked_mul(blocks).and_then(|n| n.checked_mul(Q8_BYTES))
                .ok_or_else(invalid)?,
            input_bytes: columns.checked_mul(size_of::<f32>()).ok_or_else(invalid)?,
            output_bytes: rows.checked_mul(size_of::<f32>()).ok_or_else(invalid)?,
            rows: shader_rows,
            blocks: shader_blocks,
        })
    }

    /// Byte payload for buffer 3. Buffers 0 through 2 hold weights, input and output.
    pub fn params_bytes(&self) -> [u8; 8] {
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&self.rows.to_le_bytes());
        bytes[4..].copy_from_slice(&self.blocks.to_le_bytes());
        bytes
    }
}

pub const DELTA_STEP_SOURCE: &str = include_str!("delta_step.metal");
pub const DELTA_STEP_ENTRY: &str = "lwie_delta_step";

pub const ATTENTION_STEP_SOURCE: &str = include_str!("attention_step.metal");
pub const ATTENTION_STEP_ENTRY: &str = "lwie_attention_step";

pub const CONV_STEP_SOURCE: &str = include_str!("conv_step.metal");
pub const CONV_STEP_ENTRY: &str = "lwie_conv_step";

pub const DELTA_INPUTS_SOURCE: &str = include_str!("delta_inputs.metal");
pub const DELTA_INPUTS_ENTRY: &str = "lwie_delta_inputs";
pub const DELTA_INPUTS_THREADGROUPS: u32 = 32;
pub const DELTA_INPUTS_THREADS_PER_GROUP: u32 = 32;

pub const DELTA_OUTPUT_SOURCE: &str = include_str!("delta_output.metal");
pub const DELTA_OUTPUT_ENTRY: &str = "lwie_delta_output";
pub const DELTA_OUTPUT_THREADGROUPS: u32 = 32;
pub const DELTA_OUTPUT_THREADS_PER_GROUP: u32 = 32;

/// Positions per chunk of the chunked attention reader. Chunks start at the
/// absolute positions ATTENTION_CHUNK * c whatever the context length; the
/// Metal source receives this value as `LWIE_ATTENTION_CHUNK`.
pub const ATTENTION_CHUNK: u32 = 64;
/// Threads of a group of `PairHigh` and of the high pass of paired sampling.
#[cfg(feature = "speculative")]
pub(crate) const PAIR_HIGH_THREADS: u32 = 256;
/// Floats per chunk partial: 256 unnormalized outputs, maximum, sum, padding.
pub const ATTENTION_RECORD_FLOATS: usize = 260;
/// Positions per span of the matrix attention reader (`attention-matrix`):
/// one threadgroup per span and K/V head, spans at the absolute positions
/// ATTENTION_SPAN * s. A multiple of 64; the Metal source receives it as
/// `LWIE_ATTENTION_SPAN`.
pub const ATTENTION_SPAN: u32 = 512;
/// Whether the matrix reader carries each softmax weight as two FP16 numbers
/// (hi + lo) instead of one; the Metal source receives it as
/// `LWIE_ATTENTION_MATRIX_SPLIT`.
pub const ATTENTION_MATRIX_SPLIT: bool = false;

/// The FP16 prefill's block attention: positions per threadgroup (each with
/// the four query heads of one K/V head) and keys per chunk. The Metal source
/// receives them as `LWIE_PREFILL_ATTENTION_BLOCK_ROWS` and `_KEYS`.
pub const PREFILL_ATTENTION_BLOCK_ROWS: u32 = 8;
pub const PREFILL_ATTENTION_BLOCK_KEYS: u32 = 64;

pub const ATTENTION_INPUTS_SOURCE: &str = include_str!("attention_inputs.metal");
pub const ATTENTION_INPUTS_ENTRY: &str = "lwie_attention_inputs";
pub const ATTENTION_INPUTS_THREADGROUPS: u32 = 20;
pub const ATTENTION_INPUTS_THREADS_PER_GROUP: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    pub buffer: usize,
    pub byte_offset: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel { Q8MatVec, PrepareHeads, Attention, Convolution, DeltaInputs, DeltaStep, DeltaOutput, ResidualRms, FfnGateUp, Embedding, ArgmaxTiles, ArgmaxFinal, #[cfg(feature = "batch-verify")] Q8Two,
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))] Q8Four,
    #[cfg(feature = "batch-verify")] FfnTwo,
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))] FfnFour,
    #[cfg(feature = "batch-verify")] BatchStateCopy,
    #[cfg(feature = "batch-verify")] Q8Eight,
    #[cfg(feature = "batch-verify")] FfnEight,
    #[cfg(feature = "prefill-blocked")]
    PrefillPack,
    #[cfg(feature = "prefill-blocked")]
    PrefillTile,
    #[cfg(feature = "prefill-blocked")]
    PrefillActivate,
    #[cfg(feature = "prefill-blocked")]
    PrefillConv,
    #[cfg(feature = "prefill-blocked")]
    PrefillDeltaInputs,
    #[cfg(feature = "prefill-blocked")]
    PrefillDeltaStep,
    #[cfg(feature = "prefill-blocked")]
    PrefillDeltaOutput,
    #[cfg(feature = "prefill-blocked")]
    PrefillPrepare,
    #[cfg(feature = "prefill-blocked")]
    PrefillKeys,
    #[cfg(feature = "prefill-blocked")]
    PrefillAttention,
    #[cfg(feature = "prefill-blocked")]
    PrefillAttentionHalf,
    #[cfg(feature = "prefill-blocked")]
    PrefillRms,
    #[cfg(feature = "prefill-blocked")]
    PrefillTileWide,
    #[cfg(feature="prefill-blocked")]
    PrefillCacheLive,
    #[cfg(feature="prefill-blocked")]
    PrefillEmbed,
    #[cfg(feature="prefill-blocked")]
    PrefillEmbedNorm,
    #[cfg(feature="prefill-hybrid")]
    PrefillTileInterleaved,
    #[cfg(feature="prefill-fp16")]
    PrefillHalfProjection,
    #[cfg(feature="prefill-fp16")] PrefillHalfTile64,
    #[cfg(feature="prefill-fp16")] PrefillHalfFfnRms,
    #[cfg(feature = "prefill-fp16")] PrefillStagedNorm,
    #[cfg(feature = "prefill-fp16")] PrefillStagedOutput,
    #[cfg(feature = "prefill-fp16")] PrefillAddedNorm,
    #[cfg(feature = "prefill-fp16")] PrefillRecurrentSolve,
    #[cfg(feature = "prefill-fp16")] PrefillRecurrentScan,
    #[cfg(feature = "prefill-fp16")] PrefillRecurrentKeep,
    #[cfg(feature = "prefill-fp16")] PrefillAddedFfnNorm,
    #[cfg(feature = "prefill-fp16")] PrefillHalfTile64Added,
    #[cfg(feature="prefill-fp16")] PrefillHalfTile128x32,
    #[cfg(feature="prefill-fp16")]
    PrefillHalfWeight,
    #[cfg(feature="prefill-fp16")]
    PrefillHalfInput,
    #[cfg(feature = "prefill-fp16")]
    PrefillDictionaryInputs,
    #[cfg(feature = "prefill-fp16")]
    PrefillDictionaryScatter,
    #[cfg(feature="prefill-fp16")]
    PrefillHalfUp,
    #[cfg(feature="prefill-fp16")]
    PrefillHalfDeltaTwo,
    #[cfg(feature = "prefill-fp16")]
    PrefillHalfDeltaFour,
    #[cfg(feature = "prefill-fp16")] PrefillPackedDelta,
    #[cfg(feature = "prefill-fp16")] PrefillPanelUp,
    #[cfg(feature = "prefill-fp16")] PrefillPanelDown,
    #[cfg(feature = "prefill-fp16")] PrefillPanelDownAdded,
    #[cfg(feature="prefill-fp16")]
    PrefillAttentionBlock,
    #[cfg(feature="prefill-fp16")]
    PrefillAttentionBlockHalf,
    #[cfg(feature="prefill-fp16")]
    PrefillAttentionBlockHalfHeadMajor,
    #[cfg(feature="prefill-fp16")]
    PrefillAttentionBlockHalfRegisters,
    #[cfg(feature="prefill-blocked")]
    PrefillAttentionPair,
    #[cfg(feature="prefill-blocked")]
    PrefillAttentionPairHalf,
    #[cfg(feature = "vocab-prune")]
    VocabNorm,
    #[cfg(feature = "vocab-prune")]
    VocabHigh,
    #[cfg(feature = "vocab-prune")]
    VocabSeedTile,
    #[cfg(feature = "vocab-prune")]
    VocabSeedAll,
    #[cfg(feature = "vocab-prune")]
    VocabExactSeed,
    #[cfg(feature = "vocab-prune")]
    VocabExactKept,
    #[cfg(feature = "ffn-down-tile")]
    FfnDownTile,
    #[cfg(feature = "kv-shared")]
    AttentionShared,
    #[cfg(feature = "recurrent-gates-fused")]
    RecurrentGatePair,
    #[cfg(feature = "kv-fp16")]
    PackKvF16,
    #[cfg(feature = "kv-fp16")]
    AttentionF16,
    #[cfg(feature = "kv-fp16")]
    AttentionSharedF16,
    #[cfg(feature = "attention-chunked")]
    AttentionChunks,
    #[cfg(feature = "attention-chunked")]
    AttentionChunksF16,
    #[cfg(feature = "attention-chunked")]
    AttentionMerge,
    #[cfg(feature = "attention-chunked")]
    AttentionChunksSplit,
    #[cfg(feature = "attention-chunked")]
    AttentionChunksSplitF16,
    /// The split reader with the weights of a position side by side.
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksSplitF16Packed,
    #[cfg(feature = "attention-chunked")]
    AttentionMergeSplit,
    #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksSplitF16Pair,
    #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionMergeSplitPair,
    /// The matrix reader's span kernel for 8, 16 or 32 query rows (up to 2,
    /// 4 or 8 positions), and its merge.
    #[cfg(feature = "attention-matrix")]
    AttentionMatrix8,
    #[cfg(feature = "attention-matrix")]
    AttentionMatrix16,
    #[cfg(feature = "attention-matrix")]
    AttentionMatrix32,
    #[cfg(feature = "attention-matrix")]
    AttentionMatrixMerge,
    #[cfg(feature = "speculative")]
    Spec(SpecLayout, SpecWidth),
    /// `Spec(RowBlocks, Two)` in the shape that wins for the recurrent mixers.
    #[cfg(feature = "speculative")]
    SpecRecurrentTwo,
    /// A projection of eight positions in the matrix units, which round.
    #[cfg(feature = "sequences")]
    SpecMatrix(SpecLayout, SpecWidth),
    /// The same over positions that `SpecRoundHalf` stored in FP16.
    #[cfg(feature = "sequences")]
    SpecStored(SpecLayout, SpecWidth),
    #[cfg(feature = "sequences")]
    SpecRoundHalf,
    /// The largest input of a projection, for the checks.
    #[cfg(all(test, feature = "sequences"))]
    SpecPeak,
    #[cfg(feature = "speculative")]
    SpecCopy,
    #[cfg(feature = "speculative")]
    SpecRankPair,
    #[cfg(feature = "speculative")]
    PairHigh,
    #[cfg(all(feature = "sequences", feature = "mtp"))]
    MtpHighPair,
    #[cfg(all(feature = "sequences", feature = "mtp"))]
    MtpHighSolo,
    #[cfg(feature = "speculative")]
    PairSeed,
    #[cfg(feature = "speculative")]
    PairExact,
    #[cfg(feature = "sequences")]
    SpecConvVerify,
    #[cfg(feature = "sequences")]
    SpecRingCommit,
    #[cfg(feature = "sequences")]
    SpecDeltaVerify,
    #[cfg(feature = "sequences")]
    SpecDeltaCommit,
    #[cfg(feature = "sequences")]
    FourHigh,
    #[cfg(feature = "sequences")]
    VerdictSeed,
    #[cfg(feature = "sequences")]
    FourExact,
    #[cfg(feature = "sequences")]
    EightHigh,
    #[cfg(feature = "sequences")]
    EightExact,
    #[cfg(feature = "speculative")]
    FirstProjectionLoad,
    #[cfg(feature = "speculative")]
    FirstProjectionStore,
    // MTP head: embed a token held on the GPU, copy one hidden row.
    #[cfg(feature = "mtp")]
    MtpEmbed,
    /// `MtpEmbed` from the resident rows, through the list of each ID's row.
    #[cfg(feature = "mtp")]
    MtpEmbedHeld,
    #[cfg(feature = "mtp")]
    MtpCopy,
    /// The head's input stage for a block of prompt positions.
    #[cfg(feature = "mtp")]
    MtpPrefillInput,
    // The exact top candidates for the sampler (`select_top.metal`).
    #[cfg(feature = "sampling")]
    TopRank,
    #[cfg(feature = "sampling")]
    TopExactSeed,
    #[cfg(feature = "sampling")]
    TopCutoff,
    #[cfg(feature = "sampling")]
    TopExactKept,
    #[cfg(feature = "sampling")]
    TopCompact,
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    PairSampleHigh,
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    PairSampleSeeds,
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    PairSampleCutoff,
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    PairSampleExact,
    /// A drafted row index of a per-request vocabulary turned into its token ID.
    #[cfg(feature = "mtp")]
    MtpMap,
}

/// Resident weight layout read by an exact multi-position projection.
#[cfg(feature = "speculative")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecLayout {
    /// Q8_0 row blocks, in `lwie_q8_matvec` order.
    RowBlocks,
    /// `split-ffn` gate and up planes with SiLU, in `lwie_ffn_gate_up` order.
    GateUp,
    /// `ffn-down-tile` tiles, in `lwie_down_reuse` order.
    DownTile,
    /// `vocab-prune` high and low planes for all rows, in `lwie_vocab_dot` order.
    Vocab,
}

/// Positions computed by one pass over the weights.
#[cfg(feature = "speculative")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecWidth { Two, Four, Five, Six, Eight, Sixteen, ThirtyTwo }

#[cfg(feature = "speculative")]
pub const SPEC_SOURCE: &str = include_str!("spec_q8.metal");

#[cfg(feature = "speculative")]
impl SpecLayout {
    pub const ALL: [Self; 4] = [Self::RowBlocks, Self::GateUp, Self::DownTile, Self::Vocab];
    pub(crate) const fn index(self) -> usize { self as usize }
    pub(crate) const fn template(self) -> &'static str {
        match self {
            Self::RowBlocks => "lwie_spec_rows",
            Self::GateUp => "lwie_spec_gate_up",
            Self::DownTile => "lwie_spec_down",
            Self::Vocab => "lwie_spec_vocab",
        }
    }
}

#[cfg(feature = "speculative")]
impl SpecWidth {
    /// The widths of the exact kernels.
    pub const ALL: [Self; 6] = [Self::Two, Self::Four, Self::Five, Self::Six, Self::Eight, Self::Sixteen];
    /// The widths of a joint pass. The last one exists in the matrix units only.
    #[cfg(feature = "sequences")]
    pub(crate) const JOINT: [Self; 7] =
        [Self::Two, Self::Four, Self::Five, Self::Six, Self::Eight, Self::Sixteen, Self::ThirtyTwo];
    pub(crate) const fn index(self) -> usize { self as usize }
    pub const fn positions(self) -> usize {
        match self { Self::Two => 2, Self::Four => 4, Self::Five => 5, Self::Six => 6,
            Self::Eight => 8, Self::Sixteen => 16, Self::ThirtyTwo => 32 }
    }
}

/// Entry points of the multi-position projections, by layout then width.
/// `spec_q8::instances` instantiates each with its shape from `spec_q8::SHAPES`.
#[cfg(feature = "speculative")]
pub(crate) const SPEC_ENTRIES: [[&str; 6]; 4] = [
    ["lwie_spec_rows_2", "lwie_spec_rows_4", "lwie_spec_rows_5", "lwie_spec_rows_6", "lwie_spec_rows_8", "lwie_spec_rows_16"],
    ["lwie_spec_gate_up_2", "lwie_spec_gate_up_4", "lwie_spec_gate_up_5", "lwie_spec_gate_up_6", "lwie_spec_gate_up_8", "lwie_spec_gate_up_16"],
    ["lwie_spec_down_2", "lwie_spec_down_4", "lwie_spec_down_5", "lwie_spec_down_6", "lwie_spec_down_8", "lwie_spec_down_16"],
    ["lwie_spec_vocab_2", "lwie_spec_vocab_4", "lwie_spec_vocab_5", "lwie_spec_vocab_6", "lwie_spec_vocab_8", "lwie_spec_vocab_16"],
];

/// Adapter contract for a serial Metal compute encoder. Set only the supplied
/// bindings, dispatch the exact geometry and propagate any backend error.
pub trait Encoder {
    /// Begin a prefill block with `positions` input rows, whose planes hold
    /// `stored`. The plan sets `full` only when the input fills a configured block.
    #[cfg(feature = "prefill-blocked")]
    fn begin_prefill_block(&mut self, _positions: u32, _stored: u32, _full: bool) {}

    /// Return true when the next full up projection will also produce
    /// the activation, in the up plane ready for the down projection.
    #[cfg(feature = "prefill-blocked")]
    fn fuse_prefill_up(&mut self, _gate: Slice, _positions: usize) -> bool { false }

    /// Stage the full feed-forward norm directly into the half input.
    /// The bindings are hidden, residual, RMS weight and logical norm. `rows`
    /// holds the live positions and those of the plane.
    #[cfg(feature = "prefill-fp16")]
    fn stage_ffn_half_norm(&mut self, _rows: [u32; 2], _slices: [Slice; 4]) -> io::Result<bool> {
        Ok(false)
    }

    /// The next prefill projection consumes the same immutable FP16 source
    /// as the preceding projection, if this encoder has it staged.
    #[cfg(feature = "prefill-blocked")]
    fn share_prefill_input(&mut self) {}

    /// Project the immutable first recurrent input through a bounded
    /// dictionary. A false result leaves the regular projections to the caller.
    #[cfg(feature = "prefill-fp16")]
    fn project_first_recurrent(&mut self, _weights: [Slice; 2], _norm: Slice,
        _dense: [Slice; 2], _temporary: [Slice; 2], _tokens: &[u32],
    ) -> io::Result<bool> { Ok(false) }

    fn dispatch(
        &mut self, kernel: Kernel, threadgroups: u32, threads_per_group: u32,
        buffers: &[Slice], inline: Option<(usize, &[u8])>,
    ) -> io::Result<()>;
    fn buffer_barrier(&mut self) -> io::Result<()>;
}

pub(crate) fn project_q8(encoder: &mut impl Encoder, shape: &Q8Dispatch, weights: Slice, input: Slice, result: Slice)
    -> io::Result<()>
{
    encoder.dispatch(
        Kernel::Q8MatVec, shape.threadgroups, shape.threads_per_group,
        &[weights, input, result], Some((3, &shape.params_bytes())),
    )
}

/// A prefill embedding launch carries at most 1 KiB of inline token IDs.
#[cfg(feature = "prefill-blocked")]
pub(crate) const EMBED_ROWS: usize = 256;

pub const RESIDUAL_RMS_ENTRY: &str = "lwie_residual_rms";
pub const RESIDUAL_RMS_SOURCE: &str = include_str!("residual_rms.metal");

pub const FFN_GATE_UP_ENTRY: &str = "lwie_ffn_gate_up";
pub const FFN_GATE_UP_SOURCE: &str = include_str!("ffn_gate_up.metal");

pub const EMBEDDING_ENTRY: &str = "lwie_embedding";
pub const EMBEDDING_SOURCE: &str = include_str!("embedding.metal");

pub const ARGMAX_TILES_ENTRY: &str = "lwie_argmax_tiles";
pub const ARGMAX_FINAL_ENTRY: &str = "lwie_argmax_final";
pub const ARGMAX_SOURCE: &str = include_str!("argmax.metal");

#[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
pub const Q8_BATCH_SOURCE: &str = include_str!("q8_batch.metal");
