//! Apple Silicon implementation of the borrowed Metal encoder contract.
//! Allocation, pipeline compilation and command-buffer submission are separate.

use crate::metal::{self, Encoder, Kernel, Slice};
use std::{ffi::c_void, io, ptr};

#[repr(C)]
#[derive(Clone, Copy)]
struct Binding {
    buffer: *const c_void,
    offset: usize,
}

extern "C" {
    fn lwie_metal_dispatch(
        encoder: *const c_void,
        pipeline: *const c_void,
        groups: u32,
        threads: u32,
        bindings: *const Binding,
        count: usize,
        bytes: *const u8,
        length: usize,
    ) -> i32;
    fn lwie_metal_buffer_barrier(encoder: *const c_void);
    fn lwie_metal_library(
        device: *const c_void,
        source: *const u8,
        length: usize,
        error: *mut u8,
        capacity: usize,
    ) -> *const c_void;
    #[cfg(feature = "prefill-fp16")]
    fn lwie_metal_library_4_1(
        device: *const c_void,
        source: *const u8,
        length: usize,
        error: *mut u8,
        capacity: usize,
    ) -> *const c_void;
    fn lwie_metal_pipeline(
        device: *const c_void,
        library: *const c_void,
        name: *const u8,
        length: usize,
        threads: u32,
        error: *mut u8,
        capacity: usize,
    ) -> *const c_void;
    #[cfg(any(feature = "prefill-fp16", feature = "sequences"))]
    fn lwie_metal_probe_lanes(queue: *const c_void, pipeline: *const c_void, threads: u32) -> i32;
    fn lwie_metal_release(object: *const c_void);
}

const PIPELINE_SPECS: &[(&str, &str, u32)] = &[
    (metal::Q8_MATVEC_ENTRY, metal::Q8_MATVEC_SOURCE, 128),
    (
        metal::ATTENTION_INPUTS_ENTRY,
        metal::ATTENTION_INPUTS_SOURCE,
        32,
    ),
    (
        metal::ATTENTION_STEP_ENTRY,
        metal::ATTENTION_STEP_SOURCE,
        128,
    ),
    (metal::CONV_STEP_ENTRY, metal::CONV_STEP_SOURCE, 128),
    (metal::DELTA_INPUTS_ENTRY, metal::DELTA_INPUTS_SOURCE, 32),
    (metal::DELTA_STEP_ENTRY, metal::DELTA_STEP_SOURCE, 128),
    (metal::DELTA_OUTPUT_ENTRY, metal::DELTA_OUTPUT_SOURCE, 32),
    (
        metal::RESIDUAL_RMS_ENTRY,
        metal::RESIDUAL_RMS_SOURCE,
        crate::residual_rms::THREADS,
    ),
    (metal::FFN_GATE_UP_ENTRY, metal::FFN_GATE_UP_SOURCE, 128),
    (metal::EMBEDDING_ENTRY, metal::EMBEDDING_SOURCE, 128),
    (metal::ARGMAX_TILES_ENTRY, metal::ARGMAX_SOURCE, 128),
    (metal::ARGMAX_FINAL_ENTRY, "", 128), // Both entries share the same source.
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_q8_two", metal::Q8_BATCH_SOURCE, 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_q8_four", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_ffn_two", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_ffn_four", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_batch_state_copy", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_q8_eight", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    ("lwie_ffn_eight", "", 128),
    #[cfg(feature = "vocab-prune")]
    ("lwie_vocab_norm", include_str!("vocab_prune.metal"), 128),
    #[cfg(feature = "vocab-prune")]
    ("lwie_vocab_high", "", 128),
    #[cfg(feature = "vocab-prune")]
    ("lwie_vocab_seed_tile", "", 128),
    #[cfg(feature = "vocab-prune")]
    ("lwie_vocab_seed_all", "", 128),
    #[cfg(feature = "vocab-prune")]
    ("lwie_vocab_exact_seed", "", 128),
    #[cfg(feature = "vocab-prune")]
    ("lwie_vocab_exact_kept", "", 128),
    #[cfg(feature = "ffn-down-tile")]
    (
        "lwie_ffn_down_tile",
        include_str!("ffn_down_tile.metal"),
        128,
    ),
    #[cfg(feature = "kv-shared")]
    (
        "lwie_attention_shared",
        include_str!("attention_shared.metal"),
        128,
    ),
    #[cfg(feature = "recurrent-gates-fused")]
    (
        "lwie_recurrent_gate_pair",
        include_str!("recurrent_gate_pair.metal"),
        128,
    ),
    #[cfg(feature = "kv-fp16")]
    (
        "lwie_pack_kv_f16",
        include_str!("attention_fp16.metal"),
        128,
    ),
    #[cfg(feature = "kv-fp16")]
    ("lwie_attention_step_f16", "", 128),
    #[cfg(feature = "kv-fp16")]
    ("lwie_attention_shared_f16", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_pack", include_str!("prefill.metal"), 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_tile_packed", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_activate", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_conv", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_delta_inputs", "", 32),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_delta_step", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_delta_output", "", 32),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_attention_inputs", "", 32),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_keys", "", 32),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_attention", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_attention_half", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_rms", "", 256),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_tile_wide", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_attention_pair", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_attention_pair_half", "", 128),
    #[cfg(feature = "prefill-hybrid")]
    ("lwie_prefill_tile_interleaved", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_cache_live", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_embed", "", 128),
    #[cfg(feature = "prefill-blocked")]
    ("lwie_prefill_embed_norm", "", 256),
    // Appended groups, each with its own base after BASE_LEN: first the
    // chunked attention readers.
    #[cfg(feature = "attention-chunked")]
    (
        "lwie_attention_chunks",
        include_str!("attention_chunked.metal"),
        128,
    ),
    #[cfg(feature = "attention-chunked")]
    ("lwie_attention_chunks_f16", "", 128),
    #[cfg(feature = "attention-chunked")]
    ("lwie_attention_merge", "", 64),
    #[cfg(feature = "attention-chunked")]
    ("lwie_attention_chunks_split", "", 128),
    #[cfg(feature = "attention-chunked")]
    ("lwie_attention_chunks_split_f16", "", 128),
    #[cfg(feature = "attention-chunked")]
    ("lwie_attention_merge_split", "", 64),
    #[cfg(all(
        feature = "sequences",
        feature = "attention-chunked",
        feature = "kv-fp16"
    ))]
    ("lwie_attention_chunks_split_f16_pair", "", 128),
    #[cfg(all(
        feature = "sequences",
        feature = "attention-chunked",
        feature = "kv-fp16"
    ))]
    ("lwie_attention_merge_split_pair", "", 64),
    // Exact multi-position projections: one group, layout-major, then width.
    // Pipelines::compile appends their template instantiations to the source.
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_rows_2",
        metal::SPEC_SOURCE,
        crate::spec_q8::SHAPES[0][0].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_rows_4",
        "",
        crate::spec_q8::SHAPES[0][1].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_rows_5",
        "",
        crate::spec_q8::SHAPES[0][2].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_rows_6",
        "",
        crate::spec_q8::SHAPES[0][3].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_rows_8",
        "",
        crate::spec_q8::SHAPES[0][4].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_rows_16",
        "",
        crate::spec_q8::SHAPES[0][5].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_gate_up_2",
        "",
        crate::spec_q8::SHAPES[1][0].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_gate_up_4",
        "",
        crate::spec_q8::SHAPES[1][1].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_gate_up_5",
        "",
        crate::spec_q8::SHAPES[1][2].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_gate_up_6",
        "",
        crate::spec_q8::SHAPES[1][3].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_gate_up_8",
        "",
        crate::spec_q8::SHAPES[1][4].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_gate_up_16",
        "",
        crate::spec_q8::SHAPES[1][5].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_down_2",
        "",
        crate::spec_q8::SHAPES[2][0].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_down_4",
        "",
        crate::spec_q8::SHAPES[2][1].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_down_5",
        "",
        crate::spec_q8::SHAPES[2][2].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_down_6",
        "",
        crate::spec_q8::SHAPES[2][3].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_down_8",
        "",
        crate::spec_q8::SHAPES[2][4].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_down_16",
        "",
        crate::spec_q8::SHAPES[2][5].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_vocab_2",
        "",
        crate::spec_q8::SHAPES[3][0].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_vocab_4",
        "",
        crate::spec_q8::SHAPES[3][1].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_vocab_5",
        "",
        crate::spec_q8::SHAPES[3][2].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_vocab_6",
        "",
        crate::spec_q8::SHAPES[3][3].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_vocab_8",
        "",
        crate::spec_q8::SHAPES[3][4].threads(),
    ),
    #[cfg(feature = "speculative")]
    (
        "lwie_spec_vocab_16",
        "",
        crate::spec_q8::SHAPES[3][5].threads(),
    ),
    #[cfg(feature = "speculative")]
    ("lwie_spec_copy", "", 256),
    #[cfg(feature = "speculative")]
    (
        "lwie_first_load",
        include_str!("first_projection.metal"),
        128,
    ),
    #[cfg(feature = "speculative")]
    ("lwie_first_store", "", 128),
    #[cfg(feature = "speculative")]
    ("lwie_spec_rank_pair", "", 32),
    #[cfg(feature = "speculative")]
    (
        "lwie_pair_high",
        include_str!("vocab_pair.metal"),
        crate::speculate::PAIR_HIGH_THREADS,
    ),
    #[cfg(feature = "speculative")]
    ("lwie_pair_seed", "", 64),
    #[cfg(feature = "speculative")]
    ("lwie_pair_exact", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_spec_conv_verify", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_spec_ring_commit", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_spec_delta_verify", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_spec_delta_commit", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_four_high", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_verdict_seed", "", 32),
    #[cfg(feature = "sequences")]
    ("lwie_four_exact", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_eight_high", "", 128),
    #[cfg(feature = "sequences")]
    ("lwie_eight_exact", "", 128),
    // The MTP head: an embedding whose token ID is on the GPU, a row copy.
    #[cfg(feature = "mtp")]
    ("lwie_mtp_embed", include_str!("mtp.metal"), 128),
    #[cfg(feature = "mtp")]
    ("lwie_mtp_copy", "", 128),
    #[cfg(feature = "mtp")]
    ("lwie_mtp_prefill_input", "", 256),
    #[cfg(feature = "mtp")]
    ("lwie_mtp_map", "", 32),
    #[cfg(feature = "mtp")]
    ("lwie_mtp_embed_held", "", 128),
    // The sampler's exact top candidates; the source follows vocab_prune.metal.
    #[cfg(feature = "sampling")]
    ("lwie_top_rank", include_str!("select_top.metal"), 1024),
    #[cfg(feature = "sampling")]
    ("lwie_top_exact_seed", "", 128),
    #[cfg(feature = "sampling")]
    ("lwie_top_cutoff", "", 128),
    #[cfg(feature = "sampling")]
    ("lwie_top_exact_kept", "", 128),
    #[cfg(feature = "sampling")]
    ("lwie_top_compact", "", 256),
];

/// Pipelines of the appended groups, in table order.
const CHUNKED_PIPELINES: usize = if cfg!(feature = "attention-chunked") {
    6
} else {
    0
} + if cfg!(all(
    feature = "sequences",
    feature = "attention-chunked",
    feature = "kv-fp16"
)) {
    2
} else {
    0
};
const SPEC_PIPELINES: usize = if cfg!(feature = "speculative") { 31 } else { 0 }
    + if cfg!(feature = "sequences") { 9 } else { 0 };
const MTP_PIPELINES: usize = if cfg!(feature = "mtp") { 5 } else { 0 };
const SAMPLE_PIPELINES: usize = if cfg!(feature = "sampling") { 5 } else { 0 };
/// The table up to the appended groups, which the older offsets count from.
const BASE_LEN: usize =
    PIPELINE_SPECS.len() - CHUNKED_PIPELINES - SPEC_PIPELINES - MTP_PIPELINES - SAMPLE_PIPELINES;

#[cfg(feature = "attention-chunked")]
const CHUNKED_PIPELINE_BASE: usize = BASE_LEN;
#[cfg(feature = "speculative")]
const SPEC_PIPELINE_BASE: usize = BASE_LEN + CHUNKED_PIPELINES;
#[cfg(feature = "mtp")]
const MTP_PIPELINE_BASE: usize = BASE_LEN + CHUNKED_PIPELINES + SPEC_PIPELINES;
#[cfg(feature = "sampling")]
const SAMPLE_PIPELINE_BASE: usize = BASE_LEN + CHUNKED_PIPELINES + SPEC_PIPELINES + MTP_PIPELINES;

#[cfg(feature = "vocab-prune")]
const VOCAB_PIPELINE_BASE: usize =
    if cfg!(any(feature = "batch-verify", feature = "prefill-blocked")) {
        19
    } else {
        12
    };

fn pipeline_index(kernel: Kernel) -> usize {
    let _standard_len = BASE_LEN
        - 18 * usize::from(cfg!(feature = "prefill-blocked"))
        - usize::from(cfg!(feature = "prefill-hybrid"));
    let _optional_cache_pipelines = 3 * usize::from(cfg!(feature = "kv-fp16"));
    match kernel {
        Kernel::Q8MatVec => 0,
        Kernel::PrepareHeads => 1,
        Kernel::Attention => 2,
        Kernel::Convolution => 3,
        Kernel::DeltaInputs => 4,
        Kernel::DeltaStep => 5,
        Kernel::DeltaOutput => 6,
        Kernel::ResidualRms => 7,
        Kernel::FfnGateUp => 8,
        Kernel::Embedding => 9,
        Kernel::ArgmaxTiles => 10,
        Kernel::ArgmaxFinal => 11,
        #[cfg(feature = "batch-verify")]
        Kernel::Q8Two => 12,
        #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
        Kernel::Q8Four => 13,
        #[cfg(feature = "batch-verify")]
        Kernel::FfnTwo => 14,
        #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
        Kernel::FfnFour => 15,
        #[cfg(feature = "batch-verify")]
        Kernel::BatchStateCopy => 16,
        #[cfg(feature = "batch-verify")]
        Kernel::Q8Eight => 17,
        #[cfg(feature = "batch-verify")]
        Kernel::FfnEight => 18,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillPack => _standard_len,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillTile => _standard_len + 1,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillActivate => _standard_len + 2,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillConv => _standard_len + 3,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillDeltaInputs => _standard_len + 4,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillDeltaStep => _standard_len + 5,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillDeltaOutput => _standard_len + 6,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillPrepare => _standard_len + 7,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillKeys => _standard_len + 8,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttention => _standard_len + 9,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttentionHalf => _standard_len + 10,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillRms => _standard_len + 11,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillTileWide => _standard_len + 12,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttentionPair => _standard_len + 13,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttentionPairHalf => _standard_len + 14,
        #[cfg(feature = "prefill-hybrid")]
        Kernel::PrefillTileInterleaved => _standard_len + 15,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillCacheLive => BASE_LEN - 3,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillEmbed => BASE_LEN - 2,
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillEmbedNorm => BASE_LEN - 1,
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfWeight
        | Kernel::PrefillHalfProjection
        | Kernel::PrefillHalfInput
        | Kernel::PrefillHalfUp
        | Kernel::PrefillHalfTile64
        | Kernel::PrefillHalfTile128x32
        | Kernel::PrefillHalfDeltaTwo
        | Kernel::PrefillHalfDeltaFour
        | Kernel::PrefillHalfFfnRms
        | Kernel::PrefillDictionaryInputs
        | Kernel::PrefillDictionaryScatter
        | Kernel::PrefillAttentionBlock
        | Kernel::PrefillAttentionBlockHalf
        | Kernel::PrefillAttentionBlockHalfHeadMajor
        | Kernel::PrefillAttentionBlockHalfRegisters => {
            unreachable!("FP16 prefill uses a separate Metal library")
        }
        #[cfg(feature = "attention-matrix")]
        Kernel::AttentionMatrix8
        | Kernel::AttentionMatrix16
        | Kernel::AttentionMatrix32
        | Kernel::AttentionMatrixMerge => {
            unreachable!("The matrix attention reader uses a separate Metal library")
        }
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabNorm => VOCAB_PIPELINE_BASE,
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabHigh => VOCAB_PIPELINE_BASE + 1,
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabSeedTile => VOCAB_PIPELINE_BASE + 2,
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabSeedAll => VOCAB_PIPELINE_BASE + 3,
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabExactSeed => VOCAB_PIPELINE_BASE + 4,
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabExactKept => VOCAB_PIPELINE_BASE + 5,
        #[cfg(feature = "ffn-down-tile")]
        Kernel::FfnDownTile => {
            _standard_len
                - 1
                - usize::from(cfg!(feature = "kv-shared"))
                - usize::from(cfg!(feature = "recurrent-gates-fused"))
                - _optional_cache_pipelines
        }
        #[cfg(feature = "kv-shared")]
        Kernel::AttentionShared => {
            _standard_len
                - 1
                - usize::from(cfg!(feature = "recurrent-gates-fused"))
                - _optional_cache_pipelines
        }
        #[cfg(feature = "recurrent-gates-fused")]
        Kernel::RecurrentGatePair => _standard_len - 1 - _optional_cache_pipelines,
        #[cfg(feature = "kv-fp16")]
        Kernel::PackKvF16 => _standard_len - 3,
        #[cfg(feature = "kv-fp16")]
        Kernel::AttentionF16 => _standard_len - 2,
        #[cfg(feature = "kv-fp16")]
        Kernel::AttentionSharedF16 => _standard_len - 1,
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunks => CHUNKED_PIPELINE_BASE,
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunksF16 => CHUNKED_PIPELINE_BASE + 1,
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionMerge => CHUNKED_PIPELINE_BASE + 2,
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunksSplit => CHUNKED_PIPELINE_BASE + 3,
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunksSplitF16 => CHUNKED_PIPELINE_BASE + 4,
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionMergeSplit => CHUNKED_PIPELINE_BASE + 5,
        #[cfg(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        ))]
        Kernel::AttentionChunksSplitF16Pair => CHUNKED_PIPELINE_BASE + 6,
        #[cfg(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        ))]
        Kernel::AttentionMergeSplitPair => CHUNKED_PIPELINE_BASE + 7,
        #[cfg(feature = "speculative")]
        Kernel::Spec(layout, width) => {
            SPEC_PIPELINE_BASE + layout.index() * crate::metal::SpecWidth::ALL.len() + width.index()
        }
        #[cfg(feature = "sequences")]
        Kernel::SpecMatrix(..) | Kernel::SpecStored(..) | Kernel::SpecRoundHalf => {
            unreachable!("the matrix products live in their own library")
        }
        #[cfg(all(test, feature = "sequences"))]
        Kernel::SpecPeak => unreachable!("a check compiles it"),
        #[cfg(feature = "speculative")]
        Kernel::SpecCopy => SPEC_PIPELINE_BASE + 24,
        #[cfg(feature = "speculative")]
        Kernel::SpecRankPair => SPEC_PIPELINE_BASE + 27,
        #[cfg(feature = "speculative")]
        Kernel::PairHigh => SPEC_PIPELINE_BASE + 28,
        #[cfg(all(feature = "sequences", feature = "mtp"))]
        Kernel::MtpHighPair => PIPELINE_SPECS.len(),
        #[cfg(all(feature = "sequences", feature = "mtp"))]
        Kernel::MtpHighSolo => PIPELINE_SPECS.len() + 1,
        #[cfg(feature = "speculative")]
        Kernel::PairSeed => SPEC_PIPELINE_BASE + 29,
        #[cfg(feature = "speculative")]
        Kernel::PairExact => SPEC_PIPELINE_BASE + 30,
        #[cfg(feature = "sequences")]
        Kernel::SpecConvVerify => SPEC_PIPELINE_BASE + 31,
        #[cfg(feature = "sequences")]
        Kernel::SpecRingCommit => SPEC_PIPELINE_BASE + 32,
        #[cfg(feature = "sequences")]
        Kernel::SpecDeltaVerify => SPEC_PIPELINE_BASE + 33,
        #[cfg(feature = "sequences")]
        Kernel::SpecDeltaCommit => SPEC_PIPELINE_BASE + 34,
        #[cfg(feature = "sequences")]
        Kernel::FourHigh => SPEC_PIPELINE_BASE + 35,
        #[cfg(feature = "sequences")]
        Kernel::VerdictSeed => SPEC_PIPELINE_BASE + 36,
        #[cfg(feature = "sequences")]
        Kernel::FourExact => SPEC_PIPELINE_BASE + 37,
        #[cfg(feature = "sequences")]
        Kernel::EightHigh => SPEC_PIPELINE_BASE + 38,
        #[cfg(feature = "sequences")]
        Kernel::EightExact => SPEC_PIPELINE_BASE + 39,
        #[cfg(feature = "speculative")]
        Kernel::FirstProjectionLoad => SPEC_PIPELINE_BASE + 25,
        #[cfg(feature = "speculative")]
        Kernel::FirstProjectionStore => SPEC_PIPELINE_BASE + 26,
        #[cfg(feature = "mtp")]
        Kernel::MtpEmbed => MTP_PIPELINE_BASE,
        #[cfg(feature = "mtp")]
        Kernel::MtpCopy => MTP_PIPELINE_BASE + 1,
        #[cfg(feature = "mtp")]
        Kernel::MtpPrefillInput => MTP_PIPELINE_BASE + 2,
        #[cfg(feature = "sampling")]
        Kernel::TopRank => SAMPLE_PIPELINE_BASE,
        #[cfg(feature = "sampling")]
        Kernel::TopExactSeed => SAMPLE_PIPELINE_BASE + 1,
        #[cfg(feature = "sampling")]
        Kernel::TopCutoff => SAMPLE_PIPELINE_BASE + 2,
        #[cfg(feature = "sampling")]
        Kernel::TopExactKept => SAMPLE_PIPELINE_BASE + 3,
        #[cfg(feature = "sampling")]
        Kernel::TopCompact => SAMPLE_PIPELINE_BASE + 4,
        #[cfg(all(feature = "sequences", feature = "sampling"))]
        Kernel::PairSampleHigh
        | Kernel::PairSampleSeeds
        | Kernel::PairSampleCutoff
        | Kernel::PairSampleExact => unreachable!("Paired sampling uses a separate library"),
        #[cfg(feature = "mtp")]
        Kernel::MtpMap => MTP_PIPELINE_BASE + 3,
        #[cfg(feature = "mtp")]
        Kernel::MtpEmbedHeld => MTP_PIPELINE_BASE + 4,
    }
}

/// The Metal entry point each kernel names, for checking `pipeline_index`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn entry(kernel: Kernel) -> &'static str {
    match kernel {
        Kernel::Q8MatVec => metal::Q8_MATVEC_ENTRY,
        Kernel::PrepareHeads => metal::ATTENTION_INPUTS_ENTRY,
        Kernel::Attention => metal::ATTENTION_STEP_ENTRY,
        Kernel::Convolution => metal::CONV_STEP_ENTRY,
        Kernel::DeltaInputs => metal::DELTA_INPUTS_ENTRY,
        Kernel::DeltaStep => metal::DELTA_STEP_ENTRY,
        Kernel::DeltaOutput => metal::DELTA_OUTPUT_ENTRY,
        Kernel::ResidualRms => metal::RESIDUAL_RMS_ENTRY,
        Kernel::FfnGateUp => metal::FFN_GATE_UP_ENTRY,
        Kernel::Embedding => metal::EMBEDDING_ENTRY,
        Kernel::ArgmaxTiles => metal::ARGMAX_TILES_ENTRY,
        Kernel::ArgmaxFinal => metal::ARGMAX_FINAL_ENTRY,
        #[cfg(feature = "batch-verify")]
        Kernel::Q8Two => "lwie_q8_two",
        #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
        Kernel::Q8Four => "lwie_q8_four",
        #[cfg(feature = "batch-verify")]
        Kernel::FfnTwo => "lwie_ffn_two",
        #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
        Kernel::FfnFour => "lwie_ffn_four",
        #[cfg(feature = "batch-verify")]
        Kernel::BatchStateCopy => "lwie_batch_state_copy",
        #[cfg(feature = "batch-verify")]
        Kernel::Q8Eight => "lwie_q8_eight",
        #[cfg(feature = "batch-verify")]
        Kernel::FfnEight => "lwie_ffn_eight",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillPack => "lwie_prefill_pack",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillTile => "lwie_prefill_tile_packed",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillActivate => "lwie_prefill_activate",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillConv => "lwie_prefill_conv",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillDeltaInputs => "lwie_prefill_delta_inputs",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillDeltaStep => "lwie_prefill_delta_step",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillDeltaOutput => "lwie_prefill_delta_output",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillPrepare => "lwie_prefill_attention_inputs",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillKeys => "lwie_prefill_keys",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttention => "lwie_prefill_attention",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttentionHalf => "lwie_prefill_attention_half",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillRms => "lwie_prefill_rms",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillTileWide => "lwie_prefill_tile_wide",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttentionPair => "lwie_prefill_attention_pair",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillAttentionPairHalf => "lwie_prefill_attention_pair_half",
        #[cfg(feature = "prefill-hybrid")]
        Kernel::PrefillTileInterleaved => "lwie_prefill_tile_interleaved",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillCacheLive => "lwie_prefill_cache_live",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillEmbed => "lwie_prefill_embed",
        #[cfg(feature = "prefill-blocked")]
        Kernel::PrefillEmbedNorm => "lwie_prefill_embed_norm",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfWeight => "lwie_prefill_half_weight",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfProjection => "lwie_prefill_half_projection",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfInput => "lwie_prefill_half_input",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfFfnRms => "lwie_prefill_half_ffn_rms",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillDictionaryInputs => "lwie_prefill_dictionary_inputs",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillDictionaryScatter => "lwie_prefill_dictionary_scatter",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfUp => "lwie_prefill_half_up",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfTile64 => "lwie_prefill_half_tile64",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfTile128x32 => "lwie_prefill_half_tile128x32",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfDeltaTwo => "lwie_prefill_half_delta_two",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfDeltaFour => "lwie_prefill_half_delta_four",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillAttentionBlock => "lwie_prefill_attention_block",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillAttentionBlockHalf => "lwie_prefill_attention_block_half",
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillAttentionBlockHalfHeadMajor => {
            "lwie_prefill_attention_block_half_head_major"
        }
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillAttentionBlockHalfRegisters => "lwie_prefill_attention_block_half_registers",
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabNorm => "lwie_vocab_norm",
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabHigh => "lwie_vocab_high",
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabSeedTile => "lwie_vocab_seed_tile",
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabSeedAll => "lwie_vocab_seed_all",
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabExactSeed => "lwie_vocab_exact_seed",
        #[cfg(feature = "vocab-prune")]
        Kernel::VocabExactKept => "lwie_vocab_exact_kept",
        #[cfg(feature = "ffn-down-tile")]
        Kernel::FfnDownTile => "lwie_ffn_down_tile",
        #[cfg(feature = "kv-shared")]
        Kernel::AttentionShared => "lwie_attention_shared",
        #[cfg(feature = "recurrent-gates-fused")]
        Kernel::RecurrentGatePair => "lwie_recurrent_gate_pair",
        #[cfg(feature = "kv-fp16")]
        Kernel::PackKvF16 => "lwie_pack_kv_f16",
        #[cfg(feature = "kv-fp16")]
        Kernel::AttentionF16 => "lwie_attention_step_f16",
        #[cfg(feature = "kv-fp16")]
        Kernel::AttentionSharedF16 => "lwie_attention_shared_f16",
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunks => "lwie_attention_chunks",
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunksF16 => "lwie_attention_chunks_f16",
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionMerge => "lwie_attention_merge",
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunksSplit => "lwie_attention_chunks_split",
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionChunksSplitF16 => "lwie_attention_chunks_split_f16",
        #[cfg(feature = "attention-chunked")]
        Kernel::AttentionMergeSplit => "lwie_attention_merge_split",
        #[cfg(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        ))]
        Kernel::AttentionChunksSplitF16Pair => "lwie_attention_chunks_split_f16_pair",
        #[cfg(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        ))]
        Kernel::AttentionMergeSplitPair => "lwie_attention_merge_split_pair",
        #[cfg(feature = "attention-matrix")]
        Kernel::AttentionMatrix8 => MATRIX_ENTRIES[0],
        #[cfg(feature = "attention-matrix")]
        Kernel::AttentionMatrix16 => MATRIX_ENTRIES[1],
        #[cfg(feature = "attention-matrix")]
        Kernel::AttentionMatrix32 => MATRIX_ENTRIES[2],
        #[cfg(feature = "attention-matrix")]
        Kernel::AttentionMatrixMerge => MATRIX_ENTRIES[3],
        #[cfg(feature = "speculative")]
        Kernel::Spec(layout, width) => metal::SPEC_ENTRIES[layout.index()][width.index()],
        #[cfg(feature = "sequences")]
        Kernel::SpecMatrix(layout, width) => {
            crate::spec_matrix::kernels(width).expect("a wide pass")[layout.index()].0
        }
        #[cfg(feature = "sequences")]
        Kernel::SpecStored(layout, width) => {
            crate::spec_matrix::STORED[crate::spec_matrix::table(width).expect("a wide pass")]
                [layout.index()]
            .0
        }
        #[cfg(feature = "sequences")]
        Kernel::SpecRoundHalf => crate::spec_matrix::ROUND_HALF_ENTRY,
        #[cfg(all(test, feature = "sequences"))]
        Kernel::SpecPeak => crate::spec_matrix::PEAK_ENTRY,
        #[cfg(feature = "speculative")]
        Kernel::SpecCopy => "lwie_spec_copy",
        #[cfg(feature = "speculative")]
        Kernel::SpecRankPair => "lwie_spec_rank_pair",
        #[cfg(feature = "speculative")]
        Kernel::PairHigh => "lwie_pair_high",
        #[cfg(all(feature = "sequences", feature = "mtp"))]
        Kernel::MtpHighPair => "lwie_mtp_high_pair",
        #[cfg(all(feature = "sequences", feature = "mtp"))]
        Kernel::MtpHighSolo => "lwie_mtp_high_solo",
        #[cfg(feature = "speculative")]
        Kernel::PairSeed => "lwie_pair_seed",
        #[cfg(feature = "speculative")]
        Kernel::PairExact => "lwie_pair_exact",
        #[cfg(feature = "sequences")]
        Kernel::SpecConvVerify => "lwie_spec_conv_verify",
        #[cfg(feature = "sequences")]
        Kernel::SpecRingCommit => "lwie_spec_ring_commit",
        #[cfg(feature = "sequences")]
        Kernel::SpecDeltaVerify => "lwie_spec_delta_verify",
        #[cfg(feature = "sequences")]
        Kernel::SpecDeltaCommit => "lwie_spec_delta_commit",
        #[cfg(feature = "sequences")]
        Kernel::FourHigh => "lwie_four_high",
        #[cfg(feature = "sequences")]
        Kernel::VerdictSeed => "lwie_verdict_seed",
        #[cfg(feature = "sequences")]
        Kernel::FourExact => "lwie_four_exact",
        #[cfg(feature = "sequences")]
        Kernel::EightHigh => "lwie_eight_high",
        #[cfg(feature = "sequences")]
        Kernel::EightExact => "lwie_eight_exact",
        #[cfg(feature = "speculative")]
        Kernel::FirstProjectionLoad => "lwie_first_load",
        #[cfg(feature = "speculative")]
        Kernel::FirstProjectionStore => "lwie_first_store",
        #[cfg(feature = "mtp")]
        Kernel::MtpEmbed => "lwie_mtp_embed",
        #[cfg(feature = "mtp")]
        Kernel::MtpCopy => "lwie_mtp_copy",
        #[cfg(feature = "mtp")]
        Kernel::MtpPrefillInput => "lwie_mtp_prefill_input",
        #[cfg(feature = "mtp")]
        Kernel::MtpMap => "lwie_mtp_map",
        #[cfg(feature = "mtp")]
        Kernel::MtpEmbedHeld => "lwie_mtp_embed_held",
        #[cfg(feature = "sampling")]
        Kernel::TopRank => "lwie_top_rank",
        #[cfg(feature = "sampling")]
        Kernel::TopExactSeed => "lwie_top_exact_seed",
        #[cfg(feature = "sampling")]
        Kernel::TopCutoff => "lwie_top_cutoff",
        #[cfg(feature = "sampling")]
        Kernel::TopExactKept => "lwie_top_exact_kept",
        #[cfg(feature = "sampling")]
        Kernel::TopCompact => "lwie_top_compact",
        #[cfg(all(feature = "sequences", feature = "sampling"))]
        Kernel::PairSampleHigh
        | Kernel::PairSampleSeeds
        | Kernel::PairSampleCutoff
        | Kernel::PairSampleExact => {
            crate::native_model::paired_sampling::ENTRIES
                .iter()
                .find(|row| row.0 == kernel)
                .unwrap()
                .1
        }
    }
}

pub(crate) struct OwnedMetal(pub(crate) *const c_void);

impl Drop for OwnedMetal {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { lwie_metal_release(self.0) };
        }
    }
}

/// Entry points of the matrix attention reader's library, in `Pipelines::matrix` order.
#[cfg(feature = "attention-matrix")]
const MATRIX_ENTRIES: [&str; 4] = [
    "lwie_attention_matrix_8",
    "lwie_attention_matrix_16",
    "lwie_attention_matrix_32",
    "lwie_attention_matrix_merge",
];

#[cfg(feature = "attention-matrix")]
fn matrix_index(kernel: Kernel) -> Option<usize> {
    match kernel {
        Kernel::AttentionMatrix8 => Some(0),
        Kernel::AttentionMatrix16 => Some(1),
        Kernel::AttentionMatrix32 => Some(2),
        Kernel::AttentionMatrixMerge => Some(3),
        _ => None,
    }
}

/// The kernels of the FP16 prefill's TensorOps library, with their threadgroup widths.
#[cfg(feature = "prefill-fp16")]
const HALF_ENTRIES: &[(Kernel, u32)] = &[
    (Kernel::PrefillHalfWeight, 128),
    (Kernel::PrefillHalfProjection, 128),
    (Kernel::PrefillHalfInput, 128),
    (Kernel::PrefillHalfUp, 64),
    (Kernel::PrefillDictionaryInputs, 128),
    (Kernel::PrefillDictionaryScatter, 128),
    (Kernel::PrefillHalfTile64, 64),
    (Kernel::PrefillHalfTile128x32, 128),
    (Kernel::PrefillHalfDeltaTwo, 128),
    (Kernel::PrefillAttentionBlock, 128),
    (Kernel::PrefillAttentionBlockHalf, 128),
    (Kernel::PrefillAttentionBlockHalfHeadMajor, 128),
];

#[cfg(feature = "prefill-fp16")]
struct HalfPipelines {
    states: [OwnedMetal; HALF_ENTRIES.len()],
    delta_four: Option<OwnedMetal>,
    ffn_rms: Option<OwnedMetal>,
    #[cfg(test)]
    cooperative_up: bool,
}

#[cfg(all(test, feature = "prefill-fp16"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RegisterCompile {
    Normal,
    WrongMap,
    LibraryUnavailable,
}

#[cfg(all(test, feature = "prefill-fp16"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegisterProbe {
    Unchecked,
    Unavailable,
    WrongMap,
    Verified,
}

// Optional MTP entries occupy the tail of the same dispatch table. The
// usual library compile loop fills only the required entries.
const PIPELINE_SLOTS: usize =
    PIPELINE_SPECS.len() + 2 * cfg!(all(feature = "sequences", feature = "mtp")) as usize;

pub(crate) struct Pipelines {
    #[cfg(all(feature = "sequences", feature = "mtp"))]
    mtp_vocab: Option<Result<std::rc::Rc<()>, ()>>,
    states: [OwnedMetal; PIPELINE_SLOTS],
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    pub(crate) paired_sampling: Option<[OwnedMetal; 4]>,
    /// The matrix attention reader: Metal tensor operations, compiled in a
    /// library of its own so that the baseline library does not depend on them.
    #[cfg(feature = "attention-matrix")]
    matrix: [OwnedMetal; 4],
    /// The matrix products of joint passes, by layout, once a caller asks for them:
    /// the kernels of `spec_matrix::TABLES`, then those of `STORED`, and the rounding.
    #[cfg(feature = "sequences")]
    spec_matrix: Option<([[OwnedMetal; 4]; 6], OwnedMetal)>,
    #[cfg(all(test, feature = "sequences"))]
    spec_peak: Option<OwnedMetal>,
    #[cfg(feature = "prefill-fp16")]
    half: Option<HalfPipelines>,
    #[cfg(feature = "prefill-fp16")]
    half_checked: bool,
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    recurrent_inputs: Option<OwnedMetal>,
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    recurrent_inputs_checked: bool,
    #[cfg(feature = "prefill-fp16")]
    registers: Option<OwnedMetal>,
    #[cfg(feature = "prefill-fp16")]
    registers_checked: bool,
    #[cfg(all(test, feature = "prefill-fp16"))]
    register_compile: RegisterCompile,
    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) register_probe: RegisterProbe,
    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) register_setup_attempts: usize,
    #[cfg(feature = "prefill-fp16")]
    device_q: Option<Result<[OwnedMetal; 2], ()>>,
    #[cfg(all(test, feature = "prefill-fp16"))]
    device_q_compile: RegisterCompile,
    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) device_q_setup_attempts: usize,
}

impl Pipelines {
    /// Compile one library and cache all pipelines before encoding any tokens.
    ///
    /// # Safety
    /// The caller must pass a live MTLDevice for the duration of this call.
    pub(crate) unsafe fn compile(device: *const c_void) -> io::Result<Self> {
        if device.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Missing Metal device",
            ));
        }
        let mut source = String::new();
        if cfg!(feature = "split-ffn") {
            source.push_str("#define LWIE_SPLIT_FFN 1\n");
        }
        if cfg!(feature = "attention-chunked") {
            source.push_str(&format!(
                "#define LWIE_ATTENTION_CHUNK {}\n",
                metal::ATTENTION_CHUNK
            ));
        }
        for &(_, code, _) in PIPELINE_SPECS {
            source.push_str(code);
            source.push('\n');
        }
        #[cfg(feature = "speculative")]
        source.push_str(&crate::spec_q8::instances());
        let mut error = [0_u8; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return Err(setup_error("Metal library", &error));
        }

        let mut states = std::array::from_fn(|_| OwnedMetal(ptr::null()));
        for (index, (name, _, threads)) in PIPELINE_SPECS.iter().copied().enumerate() {
            error.fill(0);
            let handle = unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    threads,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if handle.is_null() {
                return Err(setup_error(name, &error));
            }
            states[index] = OwnedMetal(handle);
        }
        Ok(Self {
            #[cfg(all(feature = "sequences", feature = "mtp"))]
            mtp_vocab: None,
            states,
            #[cfg(all(feature = "sequences", feature = "sampling"))]
            paired_sampling: None,
            #[cfg(feature = "attention-matrix")]
            matrix: unsafe { Self::compile_matrix(device)? },
            #[cfg(feature = "sequences")]
            spec_matrix: None,
            #[cfg(all(test, feature = "sequences"))]
            spec_peak: None,
            #[cfg(feature = "prefill-fp16")]
            half: None,
            #[cfg(feature = "prefill-fp16")]
            half_checked: false,
            #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
            recurrent_inputs: None,
            #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
            recurrent_inputs_checked: false,
            #[cfg(feature = "prefill-fp16")]
            registers: None,
            #[cfg(feature = "prefill-fp16")]
            registers_checked: false,
            #[cfg(all(test, feature = "prefill-fp16"))]
            register_compile: RegisterCompile::Normal,
            #[cfg(all(test, feature = "prefill-fp16"))]
            register_probe: RegisterProbe::Unchecked,
            #[cfg(all(test, feature = "prefill-fp16"))]
            register_setup_attempts: 0,
            #[cfg(feature = "prefill-fp16")]
            device_q: None,
            #[cfg(all(test, feature = "prefill-fp16"))]
            device_q_compile: RegisterCompile::Normal,
            #[cfg(all(test, feature = "prefill-fp16"))]
            device_q_setup_attempts: 0,
        })
    }

    /// # Safety
    /// The caller must pass a live MTLDevice for the duration of this call.
    #[cfg(feature = "attention-matrix")]
    unsafe fn compile_matrix(device: *const c_void) -> io::Result<[OwnedMetal; 4]> {
        let source = format!(
            "#define LWIE_ATTENTION_SPAN {}\n#define LWIE_ATTENTION_MATRIX_SPLIT {}\n{}",
            metal::ATTENTION_SPAN,
            u32::from(metal::ATTENTION_MATRIX_SPLIT),
            include_str!("attention_matrix.metal")
        );
        let mut error = [0_u8; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return Err(setup_error("Matrix attention library", &error));
        }
        let mut result = std::array::from_fn(|_| OwnedMetal(ptr::null()));
        for (i, name) in MATRIX_ENTRIES.iter().enumerate() {
            let threads = if i == 3 { 64 } else { 128 };
            let handle = unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    threads,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if handle.is_null() {
                return Err(setup_error(name, &error));
            }
            result[i] = OwnedMetal(handle);
        }
        Ok(result)
    }

    #[cfg(feature = "prefill-fp16")]
    unsafe fn compile_half(
        device: *const c_void,
        queue: *const c_void,
        delta_four_source: Option<&str>,
        #[cfg(test)] force_up_layout_mismatch: bool,
    ) -> Option<HalfPipelines> {
        // Metal TensorOps is optional. Do not make the baseline library
        // depend on these headers, even when this Cargo feature is enabled.
        let source = format!("#define LWIE_PREFILL_ATTENTION_BLOCK_ROWS {}\n#define LWIE_PREFILL_ATTENTION_BLOCK_KEYS {}\n{}\n{}",
            metal::PREFILL_ATTENTION_BLOCK_ROWS, metal::PREFILL_ATTENTION_BLOCK_KEYS,
            include_str!("prefill_half.metal"), include_str!("prefill_attention_block.metal"));
        #[cfg(test)]
        let source = if force_up_layout_mismatch {
            format!("#define LWIE_TEST_UP_LAYOUT_MISMATCH 1\n{source}")
        } else {
            source
        };
        let expanded = delta_four_source.map(|extra| format!("{source}\n{extra}"));
        // Only a capacity that can hold a complete block plus the reserved
        // token can use this entry. Both optional kernels share the prepared
        // TensorOps library. If source creation fails, use the existing path.
        let with_ffn_rms = expanded.as_ref().and_then(|base| {
            let ffn_rms = include_str!("prefill_half_rms.metal");
            #[cfg(test)]
            let ffn_rms = match std::env::var("LWIE_TEST_HALF_FFN_RMS").as_deref() {
                Ok("source-unavailable") => "#error unavailable optional half FFN RMS",
                Ok("entry-unavailable") => "",
                _ => ffn_rms,
            };
            let combined = format!("{base}\n{ffn_rms}");
            unsafe { Self::compile_half_source(device, queue, &combined, true, true) }
        });
        with_ffn_rms.or_else(|| unsafe {
            Self::compile_half_sources(device, queue, &source, expanded.as_deref())
        })
    }

    #[cfg(feature = "prefill-fp16")]
    unsafe fn compile_half_sources(
        device: *const c_void,
        queue: *const c_void,
        source: &str,
        expanded: Option<&str>,
    ) -> Option<HalfPipelines> {
        let compile = |text, with_delta_four| unsafe {
            Self::compile_half_source(device, queue, text, with_delta_four, false)
        };
        expanded
            .and_then(|text| compile(text, true))
            .or_else(|| compile(source, false))
    }

    #[cfg(feature = "prefill-fp16")]
    unsafe fn compile_half_source(
        device: *const c_void,
        queue: *const c_void,
        source: &str,
        has_delta_four: bool,
        has_ffn_rms: bool,
    ) -> Option<HalfPipelines> {
        let mut error = [0u8; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return None;
        }
        let mut pipeline = |name: &str, threads| {
            error.fill(0);
            let handle = OwnedMetal(unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    threads,
                    error.as_mut_ptr(),
                    error.len(),
                )
            });
            (!handle.0.is_null()).then_some(handle)
        };
        let mut states = std::array::from_fn(|_| OwnedMetal(ptr::null()));
        #[cfg(test)]
        let mut cooperative_up = false;
        for (index, &(kernel, threads)) in HALF_ENTRIES.iter().enumerate() {
            if kernel == Kernel::PrefillHalfUp {
                let verified =
                    pipeline("lwie_prefill_half_up_layout", threads).is_some_and(|probe| unsafe {
                        lwie_metal_probe_lanes(queue, probe.0, threads) == 1
                    });
                let selected = if verified {
                    pipeline(entry(kernel), threads)
                } else {
                    None
                };
                #[cfg(test)]
                {
                    cooperative_up = selected.is_some();
                }
                states[index] =
                    selected.or_else(|| pipeline("lwie_prefill_half_up_scalar", threads))?;
            } else {
                states[index] = pipeline(entry(kernel), threads)?;
            }
        }
        Some(HalfPipelines {
            states,
            delta_four: has_delta_four
                .then(|| pipeline(entry(Kernel::PrefillHalfDeltaFour), 128))
                .flatten(),
            ffn_rms: has_ffn_rms
                .then(|| {
                    pipeline(
                        entry(Kernel::PrefillHalfFfnRms),
                        crate::residual_rms::THREADS,
                    )
                })
                .flatten(),
            #[cfg(test)]
            cooperative_up,
        })
    }

    #[cfg(feature = "prefill-fp16")]
    pub(crate) unsafe fn try_enable_half_prefill(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
        full_delta_block: bool,
    ) {
        if !self.half_checked {
            self.half = unsafe {
                Self::compile_half(
                    device,
                    queue,
                    full_delta_block.then_some(include_str!("prefill_half_delta_four.metal")),
                    #[cfg(test)]
                    std::env::var_os("LWIE_TEST_UP_LAYOUT_MISMATCH").is_some(),
                )
            };
            self.half_checked = true;
        }
    }

    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) fn cooperative_up(&self) -> Option<bool> {
        self.half.as_ref().map(|half| half.cooperative_up)
    }

    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn supports_half_prefill(&self) -> bool {
        self.half.is_some()
    }

    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn supports_half_ffn_rms(&self) -> bool {
        self.half
            .as_ref()
            .is_some_and(|half| half.ffn_rms.is_some())
    }

    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) fn half_ffn_rms_handle(&self) -> *const c_void {
        self.half
            .as_ref()
            .and_then(|half| half.ffn_rms.as_ref())
            .map_or(ptr::null(), |p| p.0)
    }

    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn supports_half_delta_four(&self) -> bool {
        self.half
            .as_ref()
            .is_some_and(|half| half.delta_four.is_some())
    }

    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) fn exchange_half_delta_four(
        &mut self,
        replacement: Option<OwnedMetal>,
    ) -> Option<OwnedMetal> {
        self.half
            .as_mut()
            .and_then(|half| std::mem::replace(&mut half.delta_four, replacement))
    }

    /// Prepare the optional owner before requests. Keep failure local to this path.
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    pub(crate) unsafe fn try_enable_recurrent_inputs(&mut self, device: *const c_void) {
        if self.recurrent_inputs_checked {
            return;
        }
        self.recurrent_inputs_checked = true;
        self.recurrent_inputs = unsafe {
            Self::compile_recurrent_inputs(
                device,
                include_str!("prefill_recurrent_inputs_owned.metal"),
            )
        };
    }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    unsafe fn compile_recurrent_inputs(device: *const c_void, source: &str) -> Option<OwnedMetal> {
        let mut error = [0; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return None;
        }
        let name = "lwie_prefill_recurrent_inputs_owned";
        let pipeline = OwnedMetal(unsafe {
            lwie_metal_pipeline(
                device,
                library.0,
                name.as_ptr(),
                name.len(),
                128,
                error.as_mut_ptr(),
                error.len(),
            )
        });
        (!pipeline.0.is_null()).then_some(pipeline)
    }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    pub(crate) fn supports_recurrent_inputs(&self) -> bool {
        self.recurrent_inputs.is_some()
    }

    #[cfg(all(
        test,
        feature = "prefill-fp16",
        feature = "sequences",
        feature = "sampling",
        feature = "mtp"
    ))]
    pub(crate) fn recurrent_inputs_handle(&self) -> *const c_void {
        self.recurrent_inputs
            .as_ref()
            .map_or(ptr::null(), |pipeline| pipeline.0)
    }

    #[cfg(all(
        test,
        feature = "prefill-fp16",
        feature = "sequences",
        feature = "sampling",
        feature = "mtp"
    ))]
    pub(crate) fn exchange_recurrent_inputs(
        &mut self,
        pipeline: Option<OwnedMetal>,
    ) -> Option<OwnedMetal> {
        std::mem::replace(&mut self.recurrent_inputs, pipeline)
    }

    /// Compile and check the optional register layout once while enabling FP16 prefill.
    /// The caller must pass the live device and its queue.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) unsafe fn try_enable_prefill_registers(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
    ) {
        if self.registers_checked {
            return;
        }
        self.registers_checked = true;
        #[cfg(test)]
        {
            self.register_setup_attempts += 1;
        }
        self.registers = unsafe { self.compile_prefill_registers(device, queue) };
    }

    #[cfg(feature = "prefill-fp16")]
    unsafe fn compile_prefill_registers(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
    ) -> Option<OwnedMetal> {
        #[cfg(test)]
        {
            self.register_probe = RegisterProbe::Unavailable;
        }
        const THREADS: u32 = 128;
        if metal::PREFILL_ATTENTION_BLOCK_ROWS != 8 || metal::PREFILL_ATTENTION_BLOCK_KEYS != 64 {
            return None;
        }
        let prefix = "";
        #[cfg(test)]
        let prefix = match self.register_compile {
            RegisterCompile::Normal => prefix,
            RegisterCompile::WrongMap => {
                "#define LWIE_TEST_REGISTER_LAYOUT_MISMATCH 1
"
            }
            RegisterCompile::LibraryUnavailable => {
                "#error Forced unavailable register library
"
            }
        };
        let source = format!(
            "{prefix}{}",
            include_str!("prefill_attention_registers.metal")
        );
        let mut error = [0; 1024];
        #[cfg(test)]
        let start = std::time::Instant::now();
        let library = OwnedMetal(unsafe {
            lwie_metal_library_4_1(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        #[cfg(test)]
        let library_ms = start.elapsed().as_secs_f64() * 1e3;
        if library.0.is_null() {
            #[cfg(test)]
            eprintln!("register attention setup unavailable library_ms={library_ms:.3}");
            return None;
        }
        let mut pipeline = |name: &str| {
            error.fill(0);
            let handle = OwnedMetal(unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    THREADS,
                    error.as_mut_ptr(),
                    error.len(),
                )
            });
            (!handle.0.is_null()).then_some(handle)
        };
        let probe = pipeline("lwie_prefill_attention_block_half_registers_probe")?;
        if unsafe { lwie_metal_probe_lanes(queue, probe.0, THREADS) } != 1 {
            #[cfg(test)]
            {
                self.register_probe = RegisterProbe::WrongMap;
                eprintln!(
                    "register attention setup rejected library_ms={library_ms:.3} total_ms={:.3}",
                    start.elapsed().as_secs_f64() * 1e3
                );
            }
            return None;
        }
        #[cfg(test)]
        let probe_ready_ms = start.elapsed().as_secs_f64() * 1e3;
        let reader = pipeline(entry(Kernel::PrefillAttentionBlockHalfRegisters))?;
        #[cfg(test)]
        {
            self.register_probe = RegisterProbe::Verified;
            eprintln!("register attention startup library_ms={library_ms:.3} probe_ready_ms={probe_ready_ms:.3} total_ms={:.3}",
                start.elapsed().as_secs_f64() * 1e3);
        }
        Some(reader)
    }

    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) fn set_register_compile(&mut self, mode: RegisterCompile) {
        self.register_compile = mode;
        self.registers = None;
        self.registers_checked = false;
        self.register_probe = RegisterProbe::Unchecked;
    }

    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn supports_prefill_registers(&self) -> bool {
        self.registers.is_some()
    }

    /// Prepare the optional device-query producer and reader as one feature.
    /// The caller passes the live Metal device and its queue.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) unsafe fn try_enable_prefill_device_q(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
    ) {
        if self.device_q.is_some() || !self.supports_prefill_registers() {
            return;
        }
        #[cfg(test)]
        {
            self.device_q_setup_attempts += 1;
        }
        self.device_q = Some(unsafe { self.compile_prefill_device_q(device, queue) }.ok_or(()));
    }

    #[cfg(feature = "prefill-fp16")]
    unsafe fn compile_prefill_device_q(
        &self,
        device: *const c_void,
        queue: *const c_void,
    ) -> Option<[OwnedMetal; 2]> {
        const THREADS: u32 = 128;
        let prefix = "";
        #[cfg(test)]
        let prefix = match self.device_q_compile {
            RegisterCompile::Normal => prefix,
            RegisterCompile::WrongMap => "#define LWIE_TEST_REGISTER_LAYOUT_MISMATCH 1\n",
            RegisterCompile::LibraryUnavailable => {
                "#error Forced unavailable device-query library\n"
            }
        };
        let source = format!(
            "{prefix}{}\n{}",
            include_str!("prefill_attention_registers.metal"),
            include_str!("prefill_attention_device_q.metal")
        );
        let mut error = [0; 1024];
        #[cfg(test)]
        let started = std::time::Instant::now();
        let library = OwnedMetal(unsafe {
            lwie_metal_library_4_1(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        #[cfg(test)]
        eprintln!(
            "device-query library_ms={:.3} available={}",
            started.elapsed().as_secs_f64() * 1e3,
            !library.0.is_null()
        );
        if library.0.is_null() {
            return None;
        }
        let mut pipeline = |name: &str| {
            error.fill(0);
            let handle = OwnedMetal(unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    THREADS,
                    error.as_mut_ptr(),
                    error.len(),
                )
            });
            (!handle.0.is_null()).then_some(handle)
        };
        let map = pipeline("lwie_prefill_attention_device_q_probe")?;
        let verified = unsafe { lwie_metal_probe_lanes(queue, map.0, THREADS) } == 1;
        #[cfg(test)]
        eprintln!(
            "device-query map_ready_ms={:.3} verified={verified}",
            started.elapsed().as_secs_f64() * 1e3
        );
        if !verified {
            return None;
        }
        let producer = pipeline("lwie_prefill_pack_device_q")?;
        let reader = pipeline("lwie_prefill_attention_block_half_device_q")?;
        #[cfg(test)]
        eprintln!(
            "device-query ready_ms={:.3}",
            started.elapsed().as_secs_f64() * 1e3
        );
        Some([producer, reader])
    }

    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn supports_prefill_device_q(&self) -> bool {
        matches!(self.device_q, Some(Ok(_)))
    }

    #[cfg(all(test, feature = "prefill-fp16"))]
    pub(crate) fn set_device_q_compile(&mut self, mode: RegisterCompile) {
        self.device_q_compile = mode;
        self.device_q = None;
    }

    /// The caller passes a live MTLDevice. Compile only for explicit setup.
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    pub(crate) unsafe fn compile_paired_sampling(
        device: *const c_void,
    ) -> io::Result<[OwnedMetal; 4]> {
        let source = concat!(
            include_str!("spec_q8.metal"),
            "\n",
            include_str!("paired_sampling.metal"),
        );
        let mut error = [0; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return Err(setup_error("Paired sampling library", &error));
        }
        let mut states = std::array::from_fn(|_| OwnedMetal(ptr::null()));
        for (i, &(_, name, threads)) in crate::native_model::paired_sampling::ENTRIES
            .iter()
            .enumerate()
        {
            error.fill(0);
            let pipeline = unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    threads,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if pipeline.is_null() {
                return Err(setup_error(name, &error));
            }
            states[i] = OwnedMetal(pipeline);
        }
        Ok(states)
    }

    /// Compile the matrix products of joint passes, unless they are ready. An
    /// error leaves every other pipeline as it was: the source does not compile
    /// here, or the units place their operands elsewhere.
    ///
    /// # Safety
    /// The caller passes the live device of these pipelines and a queue of it.
    #[cfg(feature = "sequences")]
    pub(crate) unsafe fn enable_spec_matrix(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
    ) -> io::Result<()> {
        if self.spec_matrix.is_some() {
            return Ok(());
        }
        unsafe { self.compile_spec_matrix(device, queue, &crate::spec_matrix::library()) }
    }

    /// Compile the kernel behind `Kernel::SpecPeak`.
    ///
    /// # Safety
    /// The caller passes the live device of these pipelines.
    #[cfg(all(test, feature = "sequences"))]
    pub(crate) unsafe fn enable_spec_peak(&mut self, device: *const c_void) -> io::Result<()> {
        use crate::spec_matrix::{PEAK_ENTRY, PEAK_SOURCE};
        let mut error = [0; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                PEAK_SOURCE.as_ptr(),
                PEAK_SOURCE.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return Err(setup_error("Peak library", &error));
        }
        let state = OwnedMetal(unsafe {
            lwie_metal_pipeline(
                device,
                library.0,
                PEAK_ENTRY.as_ptr(),
                PEAK_ENTRY.len(),
                128,
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if state.0.is_null() {
            return Err(setup_error(PEAK_ENTRY, &error));
        }
        self.spec_peak = Some(state);
        Ok(())
    }

    /// The same shapes with the positions in the form `hold`.
    ///
    /// # Safety
    /// As `enable_spec_matrix`. No command that uses the kernels before may be live.
    #[cfg(all(test, feature = "sequences"))]
    pub(crate) unsafe fn replace_spec_matrix(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
        hold: crate::spec_matrix::Hold,
    ) -> io::Result<()> {
        self.spec_matrix = None;
        unsafe {
            self.compile_spec_matrix(device, queue, &crate::spec_matrix::library_with(Some(hold)))
        }
    }

    #[cfg(feature = "sequences")]
    unsafe fn compile_spec_matrix(
        &mut self,
        device: *const c_void,
        queue: *const c_void,
        source: &str,
    ) -> io::Result<()> {
        let mut error = [0; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return Err(setup_error("Matrix products library", &error));
        }
        let mut pipeline = |name: &str, threads| {
            error.fill(0);
            let state = OwnedMetal(unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    threads,
                    error.as_mut_ptr(),
                    error.len(),
                )
            });
            if state.0.is_null() {
                Err(setup_error(name, &error))
            } else {
                Ok(state)
            }
        };
        use crate::spec_matrix::{
            PROBE_ENTRY, PROBE_STORED_ENTRY, PROBE_STORED_THREADS, ROUND_HALF_ENTRY,
        };
        let probes = [
            (pipeline(PROBE_ENTRY, 32)?, 32),
            (
                pipeline(PROBE_STORED_ENTRY, PROBE_STORED_THREADS)?,
                PROBE_STORED_THREADS,
            ),
        ];
        if probes.iter().any(
            |(probe, threads)| unsafe { lwie_metal_probe_lanes(queue, probe.0, *threads) } != 1,
        ) {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "The matrix units place their operands in another way",
            ));
        }
        let mut states = std::array::from_fn(|_| std::array::from_fn(|_| OwnedMetal(ptr::null())));
        for (states, kernels) in states.iter_mut().zip(
            crate::spec_matrix::TABLES
                .into_iter()
                .chain(&crate::spec_matrix::STORED),
        ) {
            for (state, (name, shape)) in states.iter_mut().zip(kernels) {
                *state = pipeline(name, shape.threads())?;
            }
        }
        self.spec_matrix = Some((states, pipeline(ROUND_HALF_ENTRY, 128)?));
        Ok(())
    }

    /// Compile only at a caller's explicit pre-request setup. A failure is
    /// cached without changing any required or previously loaded pipelines.
    /// The caller passes the live device for these pipelines.
    #[cfg(all(feature = "sequences", feature = "mtp"))]
    pub(crate) unsafe fn prepare_mtp_vocab(
        &mut self,
        device: *const c_void,
    ) -> Option<&std::rc::Rc<()>> {
        unsafe { self.prepare_mtp_vocab_source(device, include_str!("mtp_prepared_vocab.metal")) }
    }

    #[cfg(all(feature = "sequences", feature = "mtp"))]
    unsafe fn prepare_mtp_vocab_source(
        &mut self,
        device: *const c_void,
        source: &str,
    ) -> Option<&std::rc::Rc<()>> {
        if self.mtp_vocab.is_none() {
            self.mtp_vocab = Some(
                if let Some([pair, solo]) = unsafe { Self::compile_mtp_vocab(device, source) } {
                    self.states[pipeline_index(Kernel::MtpHighPair)] = pair;
                    self.states[pipeline_index(Kernel::MtpHighSolo)] = solo;
                    Ok(std::rc::Rc::new(()))
                } else {
                    Err(())
                },
            );
        }
        self.mtp_vocab_identity()
    }

    #[cfg(all(feature = "sequences", feature = "mtp"))]
    unsafe fn compile_mtp_vocab(device: *const c_void, source: &str) -> Option<[OwnedMetal; 2]> {
        let mut error = [0; 1024];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return None;
        }
        let mut pipeline = |kernel| {
            let name = entry(kernel);
            error.fill(0);
            let state = OwnedMetal(unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    256,
                    error.as_mut_ptr(),
                    error.len(),
                )
            });
            (!state.0.is_null()).then_some(state)
        };
        Some([
            pipeline(Kernel::MtpHighPair)?,
            pipeline(Kernel::MtpHighSolo)?,
        ])
    }

    #[cfg(all(feature = "sequences", feature = "mtp"))]
    pub(crate) fn mtp_vocab_identity(&self) -> Option<&std::rc::Rc<()>> {
        self.mtp_vocab.as_ref()?.as_ref().ok()
    }

    fn get(&self, kernel: Kernel) -> *const c_void {
        #[cfg(all(feature = "sequences", feature = "sampling"))]
        if matches!(
            kernel,
            Kernel::PairSampleHigh
                | Kernel::PairSampleSeeds
                | Kernel::PairSampleCutoff
                | Kernel::PairSampleExact
        ) {
            let i = crate::native_model::paired_sampling::ENTRIES
                .iter()
                .position(|row| row.0 == kernel)
                .unwrap();
            return self
                .paired_sampling
                .as_ref()
                .map_or(ptr::null(), |states| states[i].0);
        }
        #[cfg(feature = "prefill-fp16")]
        if kernel == Kernel::PrefillAttentionBlockHalfRegisters {
            return self.registers.as_ref().map_or(ptr::null(), |p| p.0);
        }
        #[cfg(feature = "attention-matrix")]
        if let Some(i) = matrix_index(kernel) {
            return self.matrix[i].0;
        }
        #[cfg(feature = "sequences")]
        if let Kernel::SpecMatrix(layout, width) = kernel {
            return self
                .spec_matrix
                .as_ref()
                .zip(crate::spec_matrix::table(width))
                .map_or(ptr::null(), |((p, _), wide)| p[wide][layout.index()].0);
        }
        #[cfg(feature = "sequences")]
        if let Kernel::SpecStored(layout, width) = kernel {
            return self
                .spec_matrix
                .as_ref()
                .zip(crate::spec_matrix::table(width))
                .map_or(ptr::null(), |((p, _), wide)| {
                    p[crate::spec_matrix::TABLES.len() + wide][layout.index()].0
                });
        }
        #[cfg(feature = "sequences")]
        if kernel == Kernel::SpecRoundHalf {
            return self
                .spec_matrix
                .as_ref()
                .map_or(ptr::null(), |(_, round)| round.0);
        }
        #[cfg(all(test, feature = "sequences"))]
        if kernel == Kernel::SpecPeak {
            return self.spec_peak.as_ref().map_or(ptr::null(), |p| p.0);
        }
        #[cfg(feature = "prefill-fp16")]
        if kernel == Kernel::PrefillHalfDeltaFour {
            return self
                .half
                .as_ref()
                .and_then(|half| half.delta_four.as_ref())
                .map_or(ptr::null(), |p| p.0);
        }
        #[cfg(feature = "prefill-fp16")]
        if kernel == Kernel::PrefillHalfFfnRms {
            return self
                .half
                .as_ref()
                .and_then(|half| half.ffn_rms.as_ref())
                .map_or(ptr::null(), |p| p.0);
        }
        #[cfg(feature = "prefill-fp16")]
        if let Some(i) = HALF_ENTRIES.iter().position(|&(k, _)| k == kernel) {
            return self.half.as_ref().map_or(ptr::null(), |p| p.states[i].0);
        }
        self.states[pipeline_index(kernel)].0
    }
}

pub(crate) fn setup_error(stage: &str, buffer: &[u8]) -> io::Error {
    let end = buffer
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(buffer.len());
    let message = String::from_utf8_lossy(&buffer[..end]);
    io::Error::other(format!("{stage}: {message}"))
}

pub(crate) struct MetalEncoder<'a> {
    encoder: *const c_void,
    pipelines: &'a Pipelines,
    buffers: &'a [*const c_void],
    #[cfg(feature = "prefill-blocked")]
    places: Option<&'a crate::prompt_space::Places>,
}

impl<'a> MetalEncoder<'a> {
    /// # Safety
    /// The caller must exclusively own an active compute encoder and keep all
    /// typed Metal objects alive until encoding ends. The command buffer must
    /// retain referenced resources through completion, or the caller must.
    /// Only dispatch validated schedules: each range must cover the shader's
    /// access, have suitable alignment and obey the shader's aliasing rules.
    pub(crate) unsafe fn new(
        encoder: *const c_void,
        pipelines: &'a Pipelines,
        buffers: &'a [*const c_void],
    ) -> io::Result<Self> {
        if encoder.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Missing Metal encoder",
            ));
        }
        Ok(Self {
            encoder,
            pipelines,
            buffers,
            #[cfg(feature = "prefill-blocked")]
            places: None,
        })
    }

    /// Find the pieces of a prompt's work space in `places`.
    #[cfg(feature = "prefill-blocked")]
    pub(crate) fn with_places(self, places: Option<&'a crate::prompt_space::Places>) -> Self {
        Self { places, ..self }
    }

    /// The buffer and offset of `slice`.
    fn bind(&self, slice: Slice) -> io::Result<Binding> {
        #[cfg(feature = "prefill-blocked")]
        let slice = self.places.map_or(slice, |places| places.resolve(slice));
        match self.buffers.get(slice.buffer) {
            Some(&buffer) if !buffer.is_null() => Ok(Binding {
                buffer,
                offset: slice.byte_offset,
            }),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid Metal binding",
            )),
        }
    }
}

impl Encoder for MetalEncoder<'_> {
    fn dispatch(
        &mut self,
        kernel: Kernel,
        threadgroups: u32,
        threads_per_group: u32,
        buffers: &[Slice],
        inline: Option<(usize, &[u8])>,
    ) -> io::Result<()> {
        // The paired split attention reader binds two K/V sets.
        // Keep the bindings on the stack for every dispatch.
        const MAX_BINDINGS: usize = 6 + cfg!(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        )) as usize;
        let mut bindings = [Binding {
            buffer: ptr::null(),
            offset: 0,
        }; MAX_BINDINGS];
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "Invalid Metal binding");
        if buffers.len() > bindings.len() {
            return Err(invalid());
        }
        for (binding, slice) in bindings.iter_mut().zip(buffers) {
            *binding = self.bind(*slice)?;
        }
        #[cfg(feature = "prefill-blocked")]
        if matches!(kernel, Kernel::PrefillEmbed | Kernel::PrefillEmbedNorm) {
            let Some((index, data)) = inline else {
                return Err(invalid());
            };
            let rows = data.len() / 4;
            let (slots, groups, threads) = if kernel == Kernel::PrefillEmbed {
                (2, 32, 128)
            } else {
                (4, 1, 256)
            };
            if index != slots
                || buffers.len() != slots
                || rows == 0
                || rows > metal::EMBED_ROWS
                || data.len() != rows * 4
                || threadgroups != groups * rows as u32
                || threads_per_group != threads
            {
                return Err(invalid());
            }
        }
        #[cfg(feature = "prefill-fp16")]
        if matches!(
            kernel,
            Kernel::PrefillDictionaryInputs | Kernel::PrefillDictionaryScatter
        ) {
            use crate::{
                prefill::{DICTIONARY_MAX_POSITIONS, HALF_FULL_WIDTH},
                qwen35::{RECURRENT_QKV, WIDTH},
            };
            let Some((index, data)) = inline else {
                return Err(invalid());
            };
            let (slots, valid_size, groups) = if kernel == Kernel::PrefillDictionaryInputs {
                let rows = data.len() / 2;
                (
                    2,
                    data.len() % 128 == 0 && (64..=DICTIONARY_MAX_POSITIONS).contains(&rows),
                    rows as u32 * WIDTH as u32 / 512,
                )
            } else {
                (
                    4,
                    data.len() == HALF_FULL_WIDTH * 2,
                    HALF_FULL_WIDTH as u32 * (WIDTH + RECURRENT_QKV) as u32 / 512,
                )
            };
            if index != slots
                || buffers.len() != slots
                || !valid_size
                || threadgroups != groups
                || threads_per_group != 128
            {
                return Err(invalid());
            }
        }
        let (bytes, length) = match inline {
            #[cfg(feature = "prefill-fp16")]
            Some((_, data))
                if matches!(
                    kernel,
                    Kernel::PrefillDictionaryInputs | Kernel::PrefillDictionaryScatter
                ) =>
            {
                (data.as_ptr(), data.len())
            }
            #[cfg(feature = "prefill-blocked")]
            Some((_, data))
                if matches!(kernel, Kernel::PrefillEmbed | Kernel::PrefillEmbedNorm) =>
            {
                (data.as_ptr(), data.len())
            }
            None => (ptr::null(), 0),
            Some((index, data))
                if index == buffers.len() && matches!(data.len(), 4 | 8 | 16 | 20) =>
            {
                (data.as_ptr(), data.len())
            }
            Some(_) => return Err(invalid()),
        };

        // Metal synchronously copies the inline bytes; both stack arrays stay
        // live for the call. Object and range validity is the caller's invariant.
        let status = unsafe {
            lwie_metal_dispatch(
                self.encoder,
                self.pipelines.get(kernel),
                threadgroups,
                threads_per_group,
                bindings.as_ptr(),
                buffers.len(),
                bytes,
                length,
            )
        };
        match status {
            0 => Ok(()),
            1 => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid Metal pipeline geometry",
            )),
            2 => Err(invalid()),
            _ => Err(io::Error::other("Unexpected Metal bridge status")),
        }
    }

    fn buffer_barrier(&mut self) -> io::Result<()> {
        // Encodes a GPU-side dependency without committing or waiting.
        unsafe { lwie_metal_buffer_barrier(self.encoder) };
        Ok(())
    }
}

#[cfg(feature = "prefill-fp16")]
impl MetalEncoder<'_> {
    pub(crate) fn dispatch_device_query_attention(
        &mut self,
        groups: u32,
        inputs: [Slice; 4],
        packed: Slice,
        params: &[u8; 8],
    ) -> io::Result<()> {
        let [producer, reader] = self
            .pipelines
            .device_q
            .as_ref()
            .and_then(|p| p.as_ref().ok())
            .ok_or_else(|| io::Error::other("Missing device-query pipelines"))?;
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid Metal device-query binding",
            )
        };
        let mut bindings = [Binding {
            buffer: ptr::null(),
            offset: 0,
        }; 5];
        for (binding, slice) in bindings.iter_mut().zip(inputs.into_iter().chain([packed])) {
            *binding = self.bind(slice)?;
        }
        let pack = [bindings[0], bindings[4]];
        let encoder = self.encoder;
        let [producer, reader] = [producer.0, reader.0];
        let dispatch = |pipeline: *const c_void, operands: &[Binding]| {
            let status = unsafe {
                lwie_metal_dispatch(
                    encoder,
                    pipeline,
                    groups,
                    128,
                    operands.as_ptr(),
                    operands.len(),
                    params.as_ptr(),
                    params.len(),
                )
            };
            match status {
                0 => Ok(()),
                1 => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid Metal pipeline geometry",
                )),
                2 => Err(invalid()),
                _ => Err(io::Error::other("Unexpected Metal bridge status")),
            }
        };
        dispatch(producer, &pack)?;
        self.buffer_barrier()?;
        dispatch(reader, &bindings)
    }
}

#[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
impl MetalEncoder<'_> {
    pub(crate) fn prepare_recurrent_inputs(
        &mut self,
        slices: [Slice; 7],
        ring_start: u32,
    ) -> io::Result<()> {
        let pipeline = self
            .pipelines
            .recurrent_inputs
            .as_ref()
            .ok_or_else(|| io::Error::other("Missing recurrent input pipeline"))?;
        let mut params = [0; 8];
        params[..4].copy_from_slice(&1e-6f32.to_le_bytes());
        params[4..].copy_from_slice(&ring_start.to_le_bytes());
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid Metal recurrent binding",
            )
        };
        let mut bindings = [Binding {
            buffer: ptr::null(),
            offset: 0,
        }; 7];
        for (binding, slice) in bindings.iter_mut().zip(slices) {
            *binding = self.bind(slice)?;
        }
        let status = unsafe {
            lwie_metal_dispatch(
                self.encoder,
                pipeline.0,
                512,
                128,
                bindings.as_ptr(),
                bindings.len(),
                params.as_ptr(),
                params.len(),
            )
        };
        match status {
            0 => self.buffer_barrier(),
            1 => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid recurrent pipeline geometry",
            )),
            2 => Err(invalid()),
            _ => Err(io::Error::other("Unexpected Metal recurrent bridge status")),
        }
    }
}

/// Experiment support for the multi-position microbenchmark: compile extra
/// entry points into a separate library and dispatch them directly.
#[cfg(all(test, feature = "speculative"))]
pub(crate) mod raw {
    use super::*;

    /// # Safety
    /// The caller passes a live MTLDevice.
    pub(crate) unsafe fn library(
        device: *const c_void,
        source: &str,
        names: &[(String, u32)],
    ) -> io::Result<(OwnedMetal, Vec<Option<OwnedMetal>>)> {
        let mut error = [0_u8; 4096];
        let library = OwnedMetal(unsafe {
            lwie_metal_library(
                device,
                source.as_ptr(),
                source.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        if library.0.is_null() {
            return Err(setup_error("Metal library", &error));
        }
        let mut pipelines = Vec::new();
        for (name, threads) in names {
            let handle = unsafe {
                lwie_metal_pipeline(
                    device,
                    library.0,
                    name.as_ptr(),
                    name.len(),
                    *threads,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            // A launch wider than the compiled kernel allows is skipped, not fatal.
            if handle.is_null() {
                println!("{}", setup_error(name, &error));
            }
            pipelines.push((!handle.is_null()).then_some(OwnedMetal(handle)));
        }
        Ok((library, pipelines))
    }

    impl MetalEncoder<'_> {
        pub(crate) fn dispatch_raw(
            &mut self,
            pipeline: &OwnedMetal,
            groups: u32,
            threads: u32,
            buffers: &[Slice],
            inline: &[u8],
        ) -> io::Result<()> {
            let mut bindings = [Binding {
                buffer: ptr::null(),
                offset: 0,
            }; 6];
            for (binding, slice) in bindings.iter_mut().zip(buffers) {
                *binding = Binding {
                    buffer: self.buffers[slice.buffer],
                    offset: slice.byte_offset,
                };
            }
            let status = unsafe {
                lwie_metal_dispatch(
                    self.encoder,
                    pipeline.0,
                    groups,
                    threads,
                    bindings.as_ptr(),
                    buffers.len(),
                    if inline.is_empty() {
                        ptr::null()
                    } else {
                        inline.as_ptr()
                    },
                    inline.len(),
                )
            };
            if status == 0 {
                Ok(())
            } else {
                Err(io::Error::other(format!("raw dispatch status {status}")))
            }
        }
    }
}

#[cfg(test)]
mod pipeline_table {
    use super::*;

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    #[test]
    #[ignore = "requires the local Metal compiler"]
    fn optional_recurrent_inputs_require_a_valid_entry() {
        extern "C" {
            fn lwie_metal_device() -> *const c_void;
        }
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        assert!(!device.0.is_null());
        let source = include_str!("prefill_recurrent_inputs_owned.metal");
        let absent = source.replace(
            "kernel void lwie_prefill_recurrent_inputs_owned(",
            "kernel void test_missing_recurrent_entry(",
        );
        unsafe {
            assert!(Pipelines::compile_recurrent_inputs(device.0, "#error unavailable").is_none());
            assert!(Pipelines::compile_recurrent_inputs(device.0, &absent).is_none());
            assert!(Pipelines::compile_recurrent_inputs(device.0, source).is_some());
        }
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    #[ignore = "requires an M5 Pro and exclusive GPU access"]
    fn up_layout_mismatch_selects_scalar_pipeline() {
        extern "C" {
            fn lwie_metal_device() -> *const c_void;
            fn lwie_metal_queue(device: *const c_void) -> *const c_void;
        }
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        let queue = OwnedMetal(unsafe { lwie_metal_queue(device.0) });
        assert!(!device.0.is_null() && !queue.0.is_null());
        let ordinary = unsafe { Pipelines::compile_half(device.0, queue.0, None, false) }.unwrap();
        let mismatched = unsafe { Pipelines::compile_half(device.0, queue.0, None, true) }.unwrap();
        let unavailable =
            unsafe { Pipelines::compile_half(device.0, ptr::null(), None, false) }.unwrap();
        println!(
            "UP_LAYOUT cooperative={} forced_mismatch_cooperative={} unavailable_cooperative={}",
            ordinary.cooperative_up, mismatched.cooperative_up, unavailable.cooperative_up
        );
        assert!(
            !mismatched.cooperative_up,
            "forced layout mismatch must select the scalar up pipeline"
        );
        assert!(
            !unavailable.cooperative_up,
            "failed layout probe must select the scalar up pipeline"
        );
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    #[ignore = "requires an M5 Pro and exclusive GPU access"]
    fn unavailable_four_row_pipeline_keeps_the_existing_half_library() {
        extern "C" {
            fn lwie_metal_device() -> *const c_void;
            fn lwie_metal_queue(device: *const c_void) -> *const c_void;
        }
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        let queue = OwnedMetal(unsafe { lwie_metal_queue(device.0) });
        assert!(!device.0.is_null() && !queue.0.is_null());
        for extra in [
            "// The optional entry is absent.",
            "#error Forced optional source failure",
        ] {
            let half =
                unsafe { Pipelines::compile_half(device.0, queue.0, Some(extra), false) }.unwrap();
            assert!(half.delta_four.is_none());
            assert!(half.states.iter().all(|pipeline| !pipeline.0.is_null()));
        }
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    #[ignore = "requires an M5 Pro and exclusive GPU access"]
    fn missing_required_expanded_half_pipeline_retries_base_library() {
        extern "C" {
            fn lwie_metal_device() -> *const c_void;
            fn lwie_metal_queue(device: *const c_void) -> *const c_void;
        }
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        let queue = OwnedMetal(unsafe { lwie_metal_queue(device.0) });
        assert!(!device.0.is_null() && !queue.0.is_null());
        let ordinary = format!("#define LWIE_PREFILL_ATTENTION_BLOCK_ROWS {}\n#define LWIE_PREFILL_ATTENTION_BLOCK_KEYS {}\n{}\n{}",
            metal::PREFILL_ATTENTION_BLOCK_ROWS, metal::PREFILL_ATTENTION_BLOCK_KEYS,
            include_str!("prefill_half.metal"), include_str!("prefill_attention_block.metal"));
        let expanded = format!(
            "#define lwie_prefill_half_delta_two lwie_test_hidden_delta_two\n{ordinary}\n{}",
            include_str!("prefill_half_delta_four.metal")
        );
        // Force a real pipeline lookup failure after a successful library build.
        let mut error = [0u8; 1024];
        let lib = OwnedMetal(unsafe {
            lwie_metal_library(
                device.0,
                expanded.as_ptr(),
                expanded.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        });
        assert!(!lib.0.is_null(), "fixture must compile");
        let probe = |name: &str| {
            let mut error = [0u8; 1024];
            OwnedMetal(unsafe {
                lwie_metal_pipeline(
                    device.0,
                    lib.0,
                    name.as_ptr(),
                    name.len(),
                    128,
                    error.as_mut_ptr(),
                    error.len(),
                )
            })
        };
        assert!(
            !probe("lwie_test_hidden_delta_two").0.is_null(),
            "the fixture only renames R2"
        );
        assert!(
            !probe("lwie_prefill_half_delta_four").0.is_null(),
            "fixture has a valid optional R4"
        );
        assert!(
            probe("lwie_prefill_half_delta_two").0.is_null(),
            "required original R2 name must be missing"
        );
        let start = std::time::Instant::now();
        let recovered = unsafe {
            Pipelines::compile_half_sources(device.0, queue.0, &ordinary, Some(&expanded))
        }
        .expect("a failed required expanded pipeline must fall back to the original half library");
        println!(
            "P29_HALF_RECOVERY elapsed_ns={}",
            start.elapsed().as_nanos()
        );
        assert!(recovered.delta_four.is_none());
        assert!(recovered
            .states
            .iter()
            .all(|pipeline| !pipeline.0.is_null()));
    }

    #[cfg(all(feature = "sequences", feature = "mtp"))]
    #[test]
    #[ignore = "compiles the optional MTP library on the exclusive Metal device"]
    fn prepared_mtp_vocab_rejects_a_missing_optional_entry() {
        extern "C" {
            fn lwie_metal_device() -> *const c_void;
        }
        let device = OwnedMetal(unsafe { lwie_metal_device() });
        assert!(!device.0.is_null());
        let mut ordinary = unsafe { Pipelines::compile(device.0) }.unwrap();
        let original = [Kernel::VocabHigh, Kernel::MtpMap].map(|kernel| ordinary.get(kernel));
        assert!(original.iter().all(|handle| !handle.is_null()));
        let broken = include_str!("mtp_prepared_vocab.metal")
            .replace("lwie_mtp_high_solo", "hidden_mtp_solo");
        assert!(unsafe { ordinary.prepare_mtp_vocab_source(device.0, &broken) }.is_none());
        assert!(ordinary.get(Kernel::MtpHighPair).is_null());
        assert!(ordinary.get(Kernel::MtpHighSolo).is_null());
        assert!(
            unsafe { ordinary.prepare_mtp_vocab(device.0) }.is_none(),
            "failure is cached"
        );
        assert_eq!(
            original,
            [Kernel::VocabHigh, Kernel::MtpMap].map(|kernel| ordinary.get(kernel))
        );
    }

    /// Every kernel of this feature combination that the main library serves.
    fn kernels() -> Vec<Kernel> {
        #[allow(unused_mut)] // The default build adds nothing to the base list.
        let mut all = vec![
            Kernel::Q8MatVec,
            Kernel::PrepareHeads,
            Kernel::Attention,
            Kernel::Convolution,
            Kernel::DeltaInputs,
            Kernel::DeltaStep,
            Kernel::DeltaOutput,
            Kernel::ResidualRms,
            Kernel::FfnGateUp,
            Kernel::Embedding,
            Kernel::ArgmaxTiles,
            Kernel::ArgmaxFinal,
        ];
        #[cfg(feature = "batch-verify")]
        all.extend([
            Kernel::Q8Two,
            Kernel::FfnTwo,
            Kernel::BatchStateCopy,
            Kernel::Q8Eight,
            Kernel::FfnEight,
        ]);
        #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
        all.extend([Kernel::Q8Four, Kernel::FfnFour]);
        #[cfg(feature = "prefill-blocked")]
        all.extend([
            Kernel::PrefillPack,
            Kernel::PrefillTile,
            Kernel::PrefillActivate,
            Kernel::PrefillConv,
            Kernel::PrefillDeltaInputs,
            Kernel::PrefillDeltaStep,
            Kernel::PrefillDeltaOutput,
            Kernel::PrefillPrepare,
            Kernel::PrefillKeys,
            Kernel::PrefillAttention,
            Kernel::PrefillAttentionHalf,
            Kernel::PrefillRms,
            Kernel::PrefillTileWide,
            Kernel::PrefillAttentionPair,
            Kernel::PrefillAttentionPairHalf,
            Kernel::PrefillCacheLive,
            Kernel::PrefillEmbed,
            Kernel::PrefillEmbedNorm,
        ]);
        #[cfg(feature = "prefill-hybrid")]
        all.push(Kernel::PrefillTileInterleaved);
        #[cfg(feature = "vocab-prune")]
        all.extend([
            Kernel::VocabNorm,
            Kernel::VocabHigh,
            Kernel::VocabSeedTile,
            Kernel::VocabSeedAll,
            Kernel::VocabExactSeed,
            Kernel::VocabExactKept,
        ]);
        #[cfg(feature = "ffn-down-tile")]
        all.push(Kernel::FfnDownTile);
        #[cfg(feature = "kv-shared")]
        all.push(Kernel::AttentionShared);
        #[cfg(feature = "recurrent-gates-fused")]
        all.push(Kernel::RecurrentGatePair);
        #[cfg(feature = "kv-fp16")]
        all.extend([
            Kernel::PackKvF16,
            Kernel::AttentionF16,
            Kernel::AttentionSharedF16,
        ]);
        #[cfg(feature = "attention-chunked")]
        all.extend([
            Kernel::AttentionChunks,
            Kernel::AttentionChunksF16,
            Kernel::AttentionMerge,
            Kernel::AttentionChunksSplit,
            Kernel::AttentionChunksSplitF16,
            Kernel::AttentionMergeSplit,
        ]);
        #[cfg(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        ))]
        all.extend([
            Kernel::AttentionChunksSplitF16Pair,
            Kernel::AttentionMergeSplitPair,
        ]);
        #[cfg(feature = "speculative")]
        all.extend([
            Kernel::SpecCopy,
            Kernel::SpecRankPair,
            Kernel::FirstProjectionLoad,
            Kernel::FirstProjectionStore,
            Kernel::PairHigh,
            Kernel::PairSeed,
            Kernel::PairExact,
        ]);
        #[cfg(feature = "sequences")]
        all.extend([
            Kernel::SpecConvVerify,
            Kernel::SpecRingCommit,
            Kernel::SpecDeltaVerify,
            Kernel::SpecDeltaCommit,
            Kernel::FourHigh,
            Kernel::VerdictSeed,
            Kernel::FourExact,
            Kernel::EightHigh,
            Kernel::EightExact,
        ]);
        #[cfg(feature = "speculative")]
        for layout in crate::metal::SpecLayout::ALL {
            for width in crate::metal::SpecWidth::ALL {
                all.push(Kernel::Spec(layout, width));
            }
        }
        #[cfg(feature = "mtp")]
        all.extend([
            Kernel::MtpEmbed,
            Kernel::MtpEmbedHeld,
            Kernel::MtpCopy,
            Kernel::MtpPrefillInput,
            Kernel::MtpMap,
        ]);
        #[cfg(feature = "sampling")]
        all.extend([
            Kernel::TopRank,
            Kernel::TopExactSeed,
            Kernel::TopCutoff,
            Kernel::TopExactKept,
            Kernel::TopCompact,
        ]);
        all
    }

    #[test]
    fn every_kernel_resolves_to_the_pipeline_of_its_own_entry_point() {
        for kernel in kernels() {
            let index = pipeline_index(kernel);
            assert!(
                index < PIPELINE_SPECS.len(),
                "{kernel:?} resolves past the table"
            );
            assert_eq!(PIPELINE_SPECS[index].0, entry(kernel), "{kernel:?}");
        }
    }

    #[cfg(feature = "attention-matrix")]
    #[test]
    fn matrix_kernels_resolve_to_their_own_library_entries() {
        let kernels = [
            Kernel::AttentionMatrix8,
            Kernel::AttentionMatrix16,
            Kernel::AttentionMatrix32,
            Kernel::AttentionMatrixMerge,
        ];
        let source = include_str!("attention_matrix.metal");
        for (i, kernel) in kernels.into_iter().enumerate() {
            assert_eq!(matrix_index(kernel), Some(i));
            assert_eq!(entry(kernel), MATRIX_ENTRIES[i]);
        }
        for rows in [8, 16, 32] {
            assert!(
                source.contains(&format!("LWIE_ATTENTION_MATRIX({rows})")),
                "{rows}"
            );
        }
        assert!(source.contains("kernel void lwie_attention_matrix_merge("));
        assert_eq!(matrix_index(Kernel::AttentionMerge), None);
    }

    #[test]
    fn no_two_kernels_share_a_pipeline() {
        let mut reached = vec![0; PIPELINE_SPECS.len()];
        for kernel in kernels() {
            reached[pipeline_index(kernel)] += 1;
        }
        for (index, count) in reached.into_iter().enumerate() {
            assert!(
                count <= 1,
                "{} is reached {count} times",
                PIPELINE_SPECS[index].0
            );
        }
    }
}
