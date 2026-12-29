//! The pipelines of the main Metal library: one row for each, in the order of its source.

use crate::metal::{self, Kernel};
#[cfg(feature = "speculative")]
use crate::metal::{SpecLayout, SpecWidth};

/// `Kernel::NAME` for a row without a pattern of its own.
macro_rules! served {
    ($name:ident) => { Kernel::$name };
    ($name:ident $pattern:pat) => { $pattern };
}

/// Writes the table, the numbers and the lookup from the same rows. A row reads
///
/// `NAME [PATTERN] if "FEATURE" => (entry point, source, threads of a group)`
///
/// It serves `Kernel::NAME`, or the kernels of PATTERN. With `if`, the kernel exists in builds
/// with FEATURE only, and in others the row holds its place. Rows with the source of an
/// earlier one leave theirs empty. The names after the `;` have a place at the end of the
/// states, and a library of their own fills it. A kernel without a row does not compile.
macro_rules! pipelines {
    (
        $($(#[$cfg:meta])* $name:ident $([$pattern:pat])? $(if $feature:literal)? => ($entry:expr, $source:expr, $threads:expr),)*
        ; $($(#[$late_cfg:meta])* $late:ident,)*
        ; $($(#[$other_cfg:meta])* $other:pat => $reason:literal,)*
    ) => {
        #[allow(dead_code)] // A row can hold its place for no kernel.
        enum Slot { $($(#[$cfg])* $name,)* $($(#[$late_cfg])* $late,)* Count }

        /// Entry point, source and threads of a group.
        pub(crate) const PIPELINE_SPECS: &[(&str, &str, u32)] = &[$($(#[$cfg])* ($entry, $source, $threads),)*];

        pub(crate) const PIPELINE_SLOTS: usize = Slot::Count as usize;

        /// The place of a kernel in `PIPELINE_SPECS`, or after it.
        pub(crate) fn pipeline_index(kernel: Kernel) -> usize {
            match kernel {
                $($(#[$cfg])* $(#[cfg(feature = $feature)])? served!($name $($pattern)?) => Slot::$name as usize,)*
                $($(#[$late_cfg])* Kernel::$late => Slot::$late as usize,)*
                $($(#[$other_cfg])* $other => unreachable!($reason),)*
            }
        }
    };
}

pipelines! {
    Q8MatVec => (metal::Q8_MATVEC_ENTRY, metal::Q8_MATVEC_SOURCE, 128),
    PrepareHeads => (metal::ATTENTION_INPUTS_ENTRY, metal::ATTENTION_INPUTS_SOURCE, 32),
    Attention => (metal::ATTENTION_STEP_ENTRY, metal::ATTENTION_STEP_SOURCE, 128),
    Convolution => (metal::CONV_STEP_ENTRY, metal::CONV_STEP_SOURCE, 128),
    DeltaInputs => (metal::DELTA_INPUTS_ENTRY, metal::DELTA_INPUTS_SOURCE, 32),
    DeltaStep => (metal::DELTA_STEP_ENTRY, metal::DELTA_STEP_SOURCE, 128),
    DeltaOutput => (metal::DELTA_OUTPUT_ENTRY, metal::DELTA_OUTPUT_SOURCE, 32),
    ResidualRms => (metal::RESIDUAL_RMS_ENTRY, metal::RESIDUAL_RMS_SOURCE, crate::residual_rms::THREADS),
    FfnGateUp => (metal::FFN_GATE_UP_ENTRY, metal::FFN_GATE_UP_SOURCE, 128),
    Embedding => (metal::EMBEDDING_ENTRY, metal::EMBEDDING_SOURCE, 128),
    ArgmaxTiles => (metal::ARGMAX_TILES_ENTRY, metal::ARGMAX_SOURCE, 128),
    ArgmaxFinal => (metal::ARGMAX_FINAL_ENTRY, "", 128), // Both entries share the same source.
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    Q8Two if "batch-verify" => ("lwie_q8_two", metal::Q8_BATCH_SOURCE, 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    Q8Four => ("lwie_q8_four", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    FfnTwo if "batch-verify" => ("lwie_ffn_two", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    FfnFour => ("lwie_ffn_four", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    BatchStateCopy if "batch-verify" => ("lwie_batch_state_copy", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    Q8Eight if "batch-verify" => ("lwie_q8_eight", "", 128),
    #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
    FfnEight if "batch-verify" => ("lwie_ffn_eight", "", 128),
    #[cfg(feature = "vocab-prune")]
    VocabNorm => ("lwie_vocab_norm", include_str!("vocab_prune.metal"), 128),
    #[cfg(feature = "vocab-prune")]
    VocabHigh => ("lwie_vocab_high", "", 128),
    #[cfg(feature = "vocab-prune")]
    VocabSeedTile => ("lwie_vocab_seed_tile", "", 128),
    #[cfg(feature = "vocab-prune")]
    VocabSeedAll => ("lwie_vocab_seed_all", "", 128),
    #[cfg(feature = "vocab-prune")]
    VocabExactSeed => ("lwie_vocab_exact_seed", "", 128),
    #[cfg(feature = "vocab-prune")]
    VocabExactKept => ("lwie_vocab_exact_kept", "", 128),
    #[cfg(feature = "ffn-down-tile")]
    FfnDownTile => ("lwie_ffn_down_tile", include_str!("ffn_down_tile.metal"), 128),
    #[cfg(feature = "kv-shared")]
    AttentionShared => ("lwie_attention_shared", include_str!("attention_shared.metal"), 128),
    #[cfg(feature = "recurrent-gates-fused")]
    RecurrentGatePair => ("lwie_recurrent_gate_pair", include_str!("recurrent_gate_pair.metal"), 128),
    #[cfg(feature = "kv-fp16")]
    PackKvF16 => ("lwie_pack_kv_f16", include_str!("attention_fp16.metal"), 128),
    #[cfg(feature = "kv-fp16")]
    AttentionF16 => ("lwie_attention_step_f16", "", 128),
    #[cfg(feature = "kv-fp16")]
    AttentionSharedF16 => ("lwie_attention_shared_f16", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillPack => ("lwie_prefill_pack", include_str!("prefill.metal"), 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillTile => ("lwie_prefill_tile_packed", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillActivate => ("lwie_prefill_activate", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillConv => ("lwie_prefill_conv", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillDeltaInputs => ("lwie_prefill_delta_inputs", "", 32),
    #[cfg(feature = "prefill-blocked")]
    PrefillDeltaStep => ("lwie_prefill_delta_step", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillDeltaOutput => ("lwie_prefill_delta_output", "", 32),
    #[cfg(feature = "prefill-blocked")]
    PrefillPrepare => ("lwie_prefill_attention_inputs", "", 32),
    #[cfg(feature = "prefill-blocked")]
    PrefillKeys => ("lwie_prefill_keys", "", 32),
    #[cfg(feature = "prefill-blocked")]
    PrefillAttention => ("lwie_prefill_attention", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillAttentionHalf => ("lwie_prefill_attention_half", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillRms => ("lwie_prefill_rms", "", 256),
    #[cfg(feature = "prefill-blocked")]
    PrefillTileWide => ("lwie_prefill_tile_wide", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillAttentionPair => ("lwie_prefill_attention_pair", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillAttentionPairHalf => ("lwie_prefill_attention_pair_half", "", 128),
    #[cfg(feature = "prefill-hybrid")]
    PrefillTileInterleaved => ("lwie_prefill_tile_interleaved", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillCacheLive => ("lwie_prefill_cache_live", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillEmbed => ("lwie_prefill_embed", "", 128),
    #[cfg(feature = "prefill-blocked")]
    PrefillEmbedNorm => ("lwie_prefill_embed_norm", "", 256),
    // The chunked attention readers.
    #[cfg(feature = "attention-chunked")]
    AttentionChunks => ("lwie_attention_chunks", include_str!("attention_chunked.metal"), 128),
    #[cfg(feature = "attention-chunked")]
    AttentionChunksF16 => ("lwie_attention_chunks_f16", "", 128),
    #[cfg(feature = "attention-chunked")]
    AttentionMerge => ("lwie_attention_merge", "", 64),
    #[cfg(feature = "attention-chunked")]
    AttentionChunksSplit => ("lwie_attention_chunks_split", "", 128),
    #[cfg(feature = "attention-chunked")]
    AttentionChunksSplitF16 => ("lwie_attention_chunks_split_f16", "", 128),
    #[cfg(feature = "attention-chunked")]
    AttentionMergeSplit => ("lwie_attention_merge_split", "", 64),
    #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksSplitF16Pair => ("lwie_attention_chunks_split_f16_pair", "", 128),
    #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionMergeSplitPair => ("lwie_attention_merge_split_pair", "", 64),
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksRows2 [Kernel::AttentionChunksRows(0)] => ("lwie_attention_chunks_rows_2", include_str!("attention_rows.metal"), 128),
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksRows4 [Kernel::AttentionChunksRows(1)] => ("lwie_attention_chunks_rows_4", "", 128),
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksRows5 [Kernel::AttentionChunksRows(2)] => ("lwie_attention_chunks_rows_5", "", 128),
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksRows6 [Kernel::AttentionChunksRows(3)] => ("lwie_attention_chunks_rows_6", "", 128),
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    AttentionChunksRows8 [Kernel::AttentionChunksRows(4)] => ("lwie_attention_chunks_rows_8", "", 128),
    // Exact multi-position projections, layout-major, then width. Pipelines::compile appends their template instantiations to the source.
    #[cfg(feature = "speculative")]
    SpecRowBlocksTwo [Kernel::Spec(SpecLayout::RowBlocks, SpecWidth::Two)] => ("lwie_spec_rows_2", metal::SPEC_SOURCE, crate::spec_q8::SHAPES[0][0].threads()),
    #[cfg(feature = "speculative")]
    SpecRowBlocksFour [Kernel::Spec(SpecLayout::RowBlocks, SpecWidth::Four)] => ("lwie_spec_rows_4", "", crate::spec_q8::SHAPES[0][1].threads()),
    #[cfg(feature = "speculative")]
    SpecRowBlocksFive [Kernel::Spec(SpecLayout::RowBlocks, SpecWidth::Five)] => ("lwie_spec_rows_5", "", crate::spec_q8::SHAPES[0][2].threads()),
    #[cfg(feature = "speculative")]
    SpecRowBlocksSix [Kernel::Spec(SpecLayout::RowBlocks, SpecWidth::Six)] => ("lwie_spec_rows_6", "", crate::spec_q8::SHAPES[0][3].threads()),
    #[cfg(feature = "speculative")]
    SpecRowBlocksEight [Kernel::Spec(SpecLayout::RowBlocks, SpecWidth::Eight)] => ("lwie_spec_rows_8", "", crate::spec_q8::SHAPES[0][4].threads()),
    #[cfg(feature = "speculative")]
    SpecRowBlocksSixteen [Kernel::Spec(SpecLayout::RowBlocks, SpecWidth::Sixteen)] => ("lwie_spec_rows_16", "", crate::spec_q8::SHAPES[0][5].threads()),
    #[cfg(feature = "speculative")]
    SpecGateUpTwo [Kernel::Spec(SpecLayout::GateUp, SpecWidth::Two)] => ("lwie_spec_gate_up_2", "", crate::spec_q8::SHAPES[1][0].threads()),
    #[cfg(feature = "speculative")]
    SpecGateUpFour [Kernel::Spec(SpecLayout::GateUp, SpecWidth::Four)] => ("lwie_spec_gate_up_4", "", crate::spec_q8::SHAPES[1][1].threads()),
    #[cfg(feature = "speculative")]
    SpecGateUpFive [Kernel::Spec(SpecLayout::GateUp, SpecWidth::Five)] => ("lwie_spec_gate_up_5", "", crate::spec_q8::SHAPES[1][2].threads()),
    #[cfg(feature = "speculative")]
    SpecGateUpSix [Kernel::Spec(SpecLayout::GateUp, SpecWidth::Six)] => ("lwie_spec_gate_up_6", "", crate::spec_q8::SHAPES[1][3].threads()),
    #[cfg(feature = "speculative")]
    SpecGateUpEight [Kernel::Spec(SpecLayout::GateUp, SpecWidth::Eight)] => ("lwie_spec_gate_up_8", "", crate::spec_q8::SHAPES[1][4].threads()),
    #[cfg(feature = "speculative")]
    SpecGateUpSixteen [Kernel::Spec(SpecLayout::GateUp, SpecWidth::Sixteen)] => ("lwie_spec_gate_up_16", "", crate::spec_q8::SHAPES[1][5].threads()),
    #[cfg(feature = "speculative")]
    SpecDownTileTwo [Kernel::Spec(SpecLayout::DownTile, SpecWidth::Two)] => ("lwie_spec_down_2", "", crate::spec_q8::SHAPES[2][0].threads()),
    #[cfg(feature = "speculative")]
    SpecDownTileFour [Kernel::Spec(SpecLayout::DownTile, SpecWidth::Four)] => ("lwie_spec_down_4", "", crate::spec_q8::SHAPES[2][1].threads()),
    #[cfg(feature = "speculative")]
    SpecDownTileFive [Kernel::Spec(SpecLayout::DownTile, SpecWidth::Five)] => ("lwie_spec_down_5", "", crate::spec_q8::SHAPES[2][2].threads()),
    #[cfg(feature = "speculative")]
    SpecDownTileSix [Kernel::Spec(SpecLayout::DownTile, SpecWidth::Six)] => ("lwie_spec_down_6", "", crate::spec_q8::SHAPES[2][3].threads()),
    #[cfg(feature = "speculative")]
    SpecDownTileEight [Kernel::Spec(SpecLayout::DownTile, SpecWidth::Eight)] => ("lwie_spec_down_8", "", crate::spec_q8::SHAPES[2][4].threads()),
    #[cfg(feature = "speculative")]
    SpecDownTileSixteen [Kernel::Spec(SpecLayout::DownTile, SpecWidth::Sixteen)] => ("lwie_spec_down_16", "", crate::spec_q8::SHAPES[2][5].threads()),
    #[cfg(feature = "speculative")]
    SpecVocabTwo [Kernel::Spec(SpecLayout::Vocab, SpecWidth::Two)] => ("lwie_spec_vocab_2", "", crate::spec_q8::SHAPES[3][0].threads()),
    #[cfg(feature = "speculative")]
    SpecVocabFour [Kernel::Spec(SpecLayout::Vocab, SpecWidth::Four)] => ("lwie_spec_vocab_4", "", crate::spec_q8::SHAPES[3][1].threads()),
    #[cfg(feature = "speculative")]
    SpecVocabFive [Kernel::Spec(SpecLayout::Vocab, SpecWidth::Five)] => ("lwie_spec_vocab_5", "", crate::spec_q8::SHAPES[3][2].threads()),
    #[cfg(feature = "speculative")]
    SpecVocabSix [Kernel::Spec(SpecLayout::Vocab, SpecWidth::Six)] => ("lwie_spec_vocab_6", "", crate::spec_q8::SHAPES[3][3].threads()),
    #[cfg(feature = "speculative")]
    SpecVocabEight [Kernel::Spec(SpecLayout::Vocab, SpecWidth::Eight)] => ("lwie_spec_vocab_8", "", crate::spec_q8::SHAPES[3][4].threads()),
    #[cfg(feature = "speculative")]
    SpecVocabSixteen [Kernel::Spec(SpecLayout::Vocab, SpecWidth::Sixteen)] => ("lwie_spec_vocab_16", "", crate::spec_q8::SHAPES[3][5].threads()),
    #[cfg(feature = "speculative")]
    SpecCopy => ("lwie_spec_copy", "", 256),
    #[cfg(feature = "speculative")]
    FirstProjectionLoad => ("lwie_first_load", include_str!("first_projection.metal"), 128),
    #[cfg(feature = "speculative")]
    FirstProjectionStore => ("lwie_first_store", "", 128),
    #[cfg(feature = "speculative")]
    SpecRankPair => ("lwie_spec_rank_pair", "", 32),
    #[cfg(feature = "speculative")]
    PairHigh => ("lwie_pair_high", include_str!("vocab_pair.metal"), metal::PAIR_HIGH_THREADS),
    #[cfg(feature = "speculative")]
    PairSeed => ("lwie_pair_seed", "", 64),
    #[cfg(feature = "speculative")]
    PairExact => ("lwie_pair_exact", "", 128),
    #[cfg(feature = "sequences")]
    SpecConvVerify => ("lwie_spec_conv_verify", "", 128),
    #[cfg(feature = "sequences")]
    SpecRingCommit => ("lwie_spec_ring_commit", "", 128),
    #[cfg(feature = "sequences")]
    SpecDeltaVerify => ("lwie_spec_delta_verify", "", 128),
    #[cfg(feature = "sequences")]
    SpecDeltaCommit => ("lwie_spec_delta_commit", "", 128),
    #[cfg(feature = "sequences")]
    FourHigh => ("lwie_four_high", "", 128),
    #[cfg(feature = "sequences")]
    VerdictSeed => ("lwie_verdict_seed", "", 32),
    #[cfg(feature = "sequences")]
    FourExact => ("lwie_four_exact", "", 128),
    #[cfg(feature = "sequences")]
    EightHigh => ("lwie_eight_high", "", 128),
    #[cfg(feature = "sequences")]
    EightExact => ("lwie_eight_exact", "", 128),
    // The MTP head: an embedding whose token ID is on the GPU, a row copy.
    #[cfg(feature = "mtp")]
    MtpEmbed => ("lwie_mtp_embed", include_str!("mtp.metal"), 128),
    #[cfg(feature = "mtp")]
    MtpCopy => ("lwie_mtp_copy", "", 128),
    #[cfg(feature = "mtp")]
    MtpPrefillInput => ("lwie_mtp_prefill_input", "", 256),
    #[cfg(feature = "mtp")]
    MtpMap => ("lwie_mtp_map", "", 32),
    #[cfg(feature = "mtp")]
    MtpEmbedHeld => ("lwie_mtp_embed_held", "", 128),
    // The sampler's exact top candidates; the source follows vocab_prune.metal.
    #[cfg(feature = "sampling")]
    TopRank => ("lwie_top_rank", include_str!("select_top.metal"), 1024),
    #[cfg(feature = "sampling")]
    TopExactSeed => ("lwie_top_exact_seed", "", 128),
    #[cfg(feature = "sampling")]
    TopCutoff => ("lwie_top_cutoff", "", 128),
    #[cfg(feature = "sampling")]
    TopExactKept => ("lwie_top_exact_kept", "", 128),
    #[cfg(feature = "sampling")]
    TopCompact => ("lwie_top_compact", "", 256),
    ;
    #[cfg(all(feature = "sequences", feature = "mtp"))]
    MtpHighPair,
    #[cfg(all(feature = "sequences", feature = "mtp"))]
    MtpHighSolo,
    ;
    #[cfg(feature = "prefill-fp16")]
    Kernel::PrefillHalfWeight | Kernel::PrefillHalfProjection | Kernel::PrefillHalfInput | Kernel::PrefillHalfUp
        | Kernel::PrefillHalfTile64 | Kernel::PrefillHalfTile128x32 | Kernel::PrefillHalfDeltaTwo | Kernel::PrefillHalfDeltaFour
        | Kernel::PrefillHalfFfnRms | Kernel::PrefillDictionaryInputs | Kernel::PrefillDictionaryScatter
        | Kernel::PrefillAttentionBlock | Kernel::PrefillAttentionBlockHalf
        | Kernel::PrefillAttentionBlockHalfHeadMajor | Kernel::PrefillAttentionBlockHalfRegisters =>
        "FP16 prefill uses a separate Metal library",
    #[cfg(feature = "attention-matrix")]
    Kernel::AttentionMatrix8 | Kernel::AttentionMatrix16 | Kernel::AttentionMatrix32 | Kernel::AttentionMatrixMerge =>
        "The matrix attention reader uses a separate Metal library",
    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    Kernel::AttentionChunksRows(5..) => "The joint reader has five widths",
    #[cfg(feature = "speculative")]
    Kernel::Spec(_, SpecWidth::ThirtyTwo) => "Only the matrix units take 32 positions",
    #[cfg(feature = "sequences")]
    Kernel::SpecMatrix(..) | Kernel::SpecStored(..) | Kernel::SpecRoundHalf => "The matrix products live in their own library",
    #[cfg(all(test, feature = "sequences"))]
    Kernel::SpecPeak => "A check compiles it",
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    Kernel::PairSampleHigh | Kernel::PairSampleSeeds | Kernel::PairSampleCutoff | Kernel::PairSampleExact =>
        "Paired sampling uses a separate library",
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Written from the table and the lookup that this file replaced, and not from the rows
    /// above. Columns: features of the row, kernel, feature of the kernel, entry point,
    /// threads, and whether the row brings its source.
    const GOLDEN: &str = include_str!("../tests/fixtures/pipelines.txt");

    fn on(features: &str) -> bool {
        let one = |name| match name {
            "-" => true,
            "attention-chunked" => cfg!(feature = "attention-chunked"),
            "batch-verify" => cfg!(feature = "batch-verify"),
            "ffn-down-tile" => cfg!(feature = "ffn-down-tile"),
            "kv-fp16" => cfg!(feature = "kv-fp16"),
            "kv-shared" => cfg!(feature = "kv-shared"),
            "mtp" => cfg!(feature = "mtp"),
            "prefill-blocked" => cfg!(feature = "prefill-blocked"),
            "prefill-hybrid" => cfg!(feature = "prefill-hybrid"),
            "recurrent-gates-fused" => cfg!(feature = "recurrent-gates-fused"),
            "sampling" => cfg!(feature = "sampling"),
            "sequences" => cfg!(feature = "sequences"),
            "speculative" => cfg!(feature = "speculative"),
            "vocab-prune" => cfg!(feature = "vocab-prune"),
            _ => panic!("{name}"),
        };
        if features.contains('|') { features.split('|').any(one) } else { features.split('&').all(one) }
    }

    fn kernels() -> Vec<Kernel> {
        #[allow(unused_mut)] // The default build adds nothing to the base list.
        let mut all = vec![
            Kernel::Q8MatVec, Kernel::PrepareHeads, Kernel::Attention, Kernel::Convolution,
            Kernel::DeltaInputs, Kernel::DeltaStep, Kernel::DeltaOutput, Kernel::ResidualRms,
            Kernel::FfnGateUp, Kernel::Embedding, Kernel::ArgmaxTiles, Kernel::ArgmaxFinal,
        ];
        #[cfg(feature = "batch-verify")]
        all.extend([Kernel::Q8Two, Kernel::FfnTwo, Kernel::BatchStateCopy, Kernel::Q8Eight, Kernel::FfnEight]);
        #[cfg(any(feature = "batch-verify", feature = "prefill-blocked"))]
        all.extend([Kernel::Q8Four, Kernel::FfnFour]);
        #[cfg(feature = "prefill-blocked")]
        all.extend([
            Kernel::PrefillPack, Kernel::PrefillTile, Kernel::PrefillActivate, Kernel::PrefillConv,
            Kernel::PrefillDeltaInputs, Kernel::PrefillDeltaStep, Kernel::PrefillDeltaOutput,
            Kernel::PrefillPrepare, Kernel::PrefillKeys, Kernel::PrefillAttention,
            Kernel::PrefillAttentionHalf, Kernel::PrefillRms, Kernel::PrefillTileWide,
            Kernel::PrefillAttentionPair, Kernel::PrefillAttentionPairHalf, Kernel::PrefillCacheLive,
            Kernel::PrefillEmbed, Kernel::PrefillEmbedNorm,
        ]);
        #[cfg(feature = "prefill-hybrid")]
        all.push(Kernel::PrefillTileInterleaved);
        #[cfg(feature = "vocab-prune")]
        all.extend([
            Kernel::VocabNorm, Kernel::VocabHigh, Kernel::VocabSeedTile, Kernel::VocabSeedAll,
            Kernel::VocabExactSeed, Kernel::VocabExactKept,
        ]);
        #[cfg(feature = "ffn-down-tile")]
        all.push(Kernel::FfnDownTile);
        #[cfg(feature = "kv-shared")]
        all.push(Kernel::AttentionShared);
        #[cfg(feature = "recurrent-gates-fused")]
        all.push(Kernel::RecurrentGatePair);
        #[cfg(feature = "kv-fp16")]
        all.extend([Kernel::PackKvF16, Kernel::AttentionF16, Kernel::AttentionSharedF16]);
        #[cfg(feature = "attention-chunked")]
        all.extend([Kernel::AttentionChunks, Kernel::AttentionChunksF16, Kernel::AttentionMerge,
            Kernel::AttentionChunksSplit, Kernel::AttentionChunksSplitF16, Kernel::AttentionMergeSplit]);
        #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
        all.extend([Kernel::AttentionChunksSplitF16Pair, Kernel::AttentionMergeSplitPair]);
        #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
        all.extend((0..metal::ATTENTION_ROW_WIDTHS.len() as u8).map(Kernel::AttentionChunksRows));
        #[cfg(feature = "speculative")]
        all.extend([Kernel::SpecCopy, Kernel::SpecRankPair, Kernel::FirstProjectionLoad, Kernel::FirstProjectionStore,
            Kernel::PairHigh, Kernel::PairSeed, Kernel::PairExact]);
        #[cfg(feature = "sequences")]
        all.extend([Kernel::SpecConvVerify, Kernel::SpecRingCommit, Kernel::SpecDeltaVerify, Kernel::SpecDeltaCommit,
            Kernel::FourHigh, Kernel::VerdictSeed, Kernel::FourExact, Kernel::EightHigh, Kernel::EightExact]);
        #[cfg(feature = "speculative")]
        for layout in crate::metal::SpecLayout::ALL {
            for width in crate::metal::SpecWidth::ALL {
                all.push(Kernel::Spec(layout, width));
            }
        }
        #[cfg(feature = "mtp")]
        all.extend([Kernel::MtpEmbed, Kernel::MtpEmbedHeld, Kernel::MtpCopy, Kernel::MtpPrefillInput, Kernel::MtpMap]);
        #[cfg(feature = "sampling")]
        all.extend([Kernel::TopRank, Kernel::TopExactSeed, Kernel::TopCutoff, Kernel::TopExactKept, Kernel::TopCompact]);
        all
    }

    /// `scripts/check` runs this in several feature sets on Linux.
    #[test]
    fn the_catalogue_is_the_golden_one() {
        let rows: Vec<Vec<&str>> = GOLDEN.lines().filter(|line| !line.starts_with('#'))
            .map(|line| line.split(' ').collect()).filter(|row: &Vec<_>| on(row[0])).collect();
        assert_eq!(PIPELINE_SPECS.len(), rows.len());
        let mut served = std::collections::HashMap::new();
        for (index, row) in rows.iter().enumerate() {
            let (entry, source, threads) = PIPELINE_SPECS[index];
            assert_eq!((entry, threads.to_string().as_str()), (row[3], row[4]), "row {index}");
            assert_eq!(!source.is_empty(), row[5] == "source", "{entry}");
            if on(row[2]) { served.insert(row[1].to_owned(), index); }
        }
        let kernels = kernels();
        assert_eq!(served.len(), kernels.len(), "the golden list and `kernels` name other kernels");
        for kernel in kernels {
            let name = format!("{kernel:?}").replace(' ', "");
            assert_eq!(served.get(&name), Some(&pipeline_index(kernel)), "{name}");
        }
        #[cfg(all(feature = "sequences", feature = "mtp"))]
        assert_eq!([Kernel::MtpHighPair, Kernel::MtpHighSolo].map(pipeline_index), [rows.len(), rows.len() + 1]);
        let late = 2 * usize::from(cfg!(all(feature = "sequences", feature = "mtp")));
        assert_eq!(PIPELINE_SLOTS, rows.len() + late);
    }
}
