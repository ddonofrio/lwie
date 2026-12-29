//! Hybrid FP32 prefill projections. The GPU and CPU write separate complete
//! output rows, aligned to the tile size, and both must finish before the next
//! encoder can consume the result. Steady-state generation never enters here.
#[cfg(feature = "prefill-fp16")]
use super::prefill_shared::{Op, Target};
use super::*;
use crate::metal::{Encoder, Kernel};
#[cfg(feature = "prefill-fp16")]
use crate::prefill::{SharedLayout, Turn, RANK_PACK_BYTES, WEIGHT_PART_BYTES};

pub(super) const WORKSPACE_WORDS: usize = 4096 * 12288 * WIDE_CPU_PERCENT as usize / 100;
const MIN_PROMPT: usize = 257;
/// FP16 operands win from the first prompt longer than the exact passes. Below
/// `MIN_PROMPT` they changed generated tokens, so only embeddings, which have
/// a tolerance, use them there.
const HALF_MIN_PROMPT: usize = 33;

/// Shortest prompt of the hybrid route. `half_vector` is a prompt with FP16
/// operands whose result is its hidden state.
pub(super) fn min_prompt(half_vector: bool) -> usize {
    // A measurement can move the threshold.
    #[cfg(test)]
    if let Ok(n) = std::env::var("LWIE_TEST_HYBRID_MIN_PROMPT") {
        return n.parse().unwrap();
    }
    if half_vector {
        HALF_MIN_PROMPT
    } else {
        MIN_PROMPT
    }
}
const CPU_PERCENT: u32 = 20;
const WIDE_CPU_PERCENT: u32 = 28;
const WIDE_MIN_POSITIONS: u32 = 960;
const MIN_POSITIONS: u32 = 256;

extern "C" {
    fn lwie_hybrid_commit(command: *const c_void);
    fn lwie_hybrid_wait(command: *const c_void) -> i32;
    fn lwie_hybrid_product(
        weights: *const u8,
        input: *const f32,
        output: *mut f32,
        dense: *mut f32,
        m: u32,
        k: u32,
        n: u32,
        xstride: u32,
        ystride: u32,
        start: u32,
        layout: u32,
        partitions: u32,
    );
}

extern "C" {
    fn lwie_metal_gpu_interval(command: *const c_void, start: *mut f64, end: *mut f64);
    fn lwie_metal_host_seconds() -> f64;
}

/// Host seconds on the clock Metal stamps command buffers with.
pub(super) fn host_seconds() -> f64 {
    unsafe { lwie_metal_host_seconds() }
}

/// `coarse` records timing without adding stage boundaries. `stages` also
/// commits the current command buffer at block or work-category boundaries.
/// Both modes leave the optional prepared recurrent-input route off, so the
/// resulting dispatch graph can differ from an otherwise identical unprofiled
/// request. Hybrid CPU/GPU projections keep their own submission boundaries.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ProfileMode {
    Coarse,
    Stages,
}

pub(super) fn profile_mode() -> Option<ProfileMode> {
    match std::env::var("LWIE_PREFILL_PROFILE").as_deref() {
        Ok("coarse") => Some(ProfileMode::Coarse),
        Ok("stages") => Some(ProfileMode::Stages),
        _ => None,
    }
}

/// A kind of work. Projections and their FP16 operand staging carry the
/// matrix shape (rows, columns), which names the projection family.
/// What `LWIE_STEP_PROFILE` asks for single-position steps: `coarse`,
/// `stages`, or `alternate` (coarse and stages by turns, so that the same
/// run gives both the unsplit step time and its split).
pub(super) fn step_profile_mode() -> Option<ProfileMode> {
    static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    match std::env::var("LWIE_STEP_PROFILE").as_deref() {
        Ok("coarse") => Some(ProfileMode::Coarse),
        Ok("stages") => Some(ProfileMode::Stages),
        Ok("alternate") => Some(
            if STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 2 == 0 {
                ProfileMode::Coarse
            } else {
                ProfileMode::Stages
            },
        ),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Stage {
    #[cfg(feature = "prefill-fp16")]
    UpActivate(u32, u32),
    #[cfg(feature = "prefill-fp16")]
    DictionaryInputs,
    #[cfg(feature = "prefill-fp16")]
    DictionaryScatter,
    StageWeights(u32, u32),
    StageInputs(u32, u32),
    Multiply(u32, u32),
    Attention,
    Convolution,
    DeltaInputs,
    DeltaStep,
    DeltaOutput,
    Norm,
    Activate,
    AttentionPrepare,
    KvPack,
    Embed,
    Vocab,
    Other,
}

impl std::fmt::Display for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StageWeights(m, k) => write!(f, "stage_weights_{m}x{k}"),
            Self::StageInputs(m, k) => write!(f, "stage_inputs_{m}x{k}"),
            Self::Multiply(m, k) => write!(f, "multiply_{m}x{k}"),
            #[cfg(feature = "prefill-fp16")]
            Self::UpActivate(m, k) => write!(f, "up_activate_{m}x{k}"),
            #[cfg(feature = "prefill-fp16")]
            Self::DictionaryInputs => f.write_str("dictionary_inputs"),
            #[cfg(feature = "prefill-fp16")]
            Self::DictionaryScatter => f.write_str("dictionary_scatter"),
            other => write!(f, "{}", format!("{other:?}").to_lowercase()),
        }
    }
}

/// The shape a projection dispatch's inline words give: rows, then 32-wide blocks.
fn shape(inline: Option<(usize, &[u8])>) -> (u32, u32) {
    inline
        .filter(|(_, p)| p.len() >= 8)
        .map_or((0, 0), |(_, p)| (word(p, 0), word(p, 1) * 32))
}

fn stage(kernel: Kernel, inline: Option<(usize, &[u8])>) -> Stage {
    #[cfg(feature = "vocab-prune")]
    if matches!(
        kernel,
        Kernel::VocabNorm
            | Kernel::VocabHigh
            | Kernel::VocabSeedTile
            | Kernel::VocabSeedAll
            | Kernel::VocabExactSeed
            | Kernel::VocabExactKept
    ) {
        return Stage::Vocab;
    }
    #[cfg(feature = "ffn-down-tile")]
    if kernel == Kernel::FfnDownTile {
        return Stage::Multiply(4096, 12288);
    }
    #[cfg(feature = "recurrent-gates-fused")]
    if kernel == Kernel::RecurrentGatePair {
        return Stage::Multiply(64, 4096);
    }
    #[cfg(feature = "kv-shared")]
    if kernel == Kernel::AttentionShared {
        return Stage::Attention;
    }
    #[cfg(feature = "kv-fp16")]
    if matches!(kernel, Kernel::AttentionF16 | Kernel::AttentionSharedF16) {
        return Stage::Attention;
    }
    #[cfg(feature = "kv-fp16")]
    if kernel == Kernel::PackKvF16 {
        return Stage::KvPack;
    }
    #[cfg(feature = "attention-chunked")]
    if matches!(
        kernel,
        Kernel::AttentionChunks
            | Kernel::AttentionChunksF16
            | Kernel::AttentionMerge
            | Kernel::AttentionChunksSplit
            | Kernel::AttentionChunksSplitF16
            | Kernel::AttentionMergeSplit
    ) {
        return Stage::Attention;
    }
    #[cfg(feature = "prefill-fp16")]
    if matches!(
        kernel,
        Kernel::PrefillHalfDeltaTwo | Kernel::PrefillHalfDeltaFour
    ) {
        return Stage::DeltaStep;
    }
    #[cfg(feature = "prefill-fp16")]
    if kernel == Kernel::PrefillDictionaryInputs {
        return Stage::DictionaryInputs;
    }
    #[cfg(feature = "prefill-fp16")]
    if kernel == Kernel::PrefillDictionaryScatter {
        return Stage::DictionaryScatter;
    }
    #[cfg(feature = "prefill-fp16")]
    if kernel == Kernel::PrefillHalfUp {
        let (m, k) = shape(inline);
        return Stage::UpActivate(m, k);
    }
    #[cfg(feature = "speculative")]
    if matches!(kernel, Kernel::Spec(..)) {
        let (m, k) = shape(inline);
        return Stage::Multiply(m, k);
    }
    match kernel {
        Kernel::ArgmaxTiles | Kernel::ArgmaxFinal => Stage::Vocab,
        Kernel::PrefillPack => {
            let (m, k) = shape(inline);
            Stage::StageWeights(m, k)
        }
        Kernel::Q8MatVec
        | Kernel::PrefillTile
        | Kernel::PrefillTileWide
        | Kernel::PrefillTileInterleaved
        | Kernel::Q8Four => {
            let (m, k) = shape(inline);
            Stage::Multiply(m, k)
        }
        Kernel::FfnGateUp | Kernel::FfnFour => Stage::Multiply(24576, 4096),
        Kernel::Attention
        | Kernel::PrefillAttention
        | Kernel::PrefillAttentionHalf
        | Kernel::PrefillAttentionPair
        | Kernel::PrefillAttentionPairHalf => Stage::Attention,
        Kernel::Convolution | Kernel::PrefillConv => Stage::Convolution,
        Kernel::DeltaInputs | Kernel::PrefillDeltaInputs => Stage::DeltaInputs,
        Kernel::DeltaStep | Kernel::PrefillDeltaStep => Stage::DeltaStep,
        Kernel::DeltaOutput | Kernel::PrefillDeltaOutput => Stage::DeltaOutput,
        Kernel::ResidualRms | Kernel::PrefillRms => Stage::Norm,
        #[cfg(feature = "prefill-fp16")]
        Kernel::PrefillHalfFfnRms => Stage::Norm,
        Kernel::PrefillActivate => Stage::Activate,
        Kernel::PrepareHeads | Kernel::PrefillPrepare | Kernel::PrefillKeys => {
            Stage::AttentionPrepare
        }
        Kernel::PrefillCacheLive => Stage::KvPack,
        Kernel::Embedding | Kernel::PrefillEmbed | Kernel::PrefillEmbedNorm => Stage::Embed,
        _ => Stage::Other,
    }
}

struct Profile {
    mode: ProfileMode,
    /// Index and live positions of the current block; width 0 for
    /// single-position steps.
    block: (u32, u32),
    /// Block and stage of the work in the current command buffer.
    label: ((u32, u32), Stage),
    used: bool,
    started: f64,
    committed: Vec<(((u32, u32), Stage), Pending, f64)>,
}

#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, PartialEq, Eq)]
struct HalfInput {
    source: Slice,
    positions: u32,
    columns: u32,
    stride: u32,
}

#[cfg(feature = "prefill-fp16")]
pub(super) struct DictionaryRows {
    by_id: std::collections::HashMap<u32, u16>,
    first: Vec<[u8; 2]>,
    inverse: Vec<[u8; 2]>,
}

#[cfg(feature = "prefill-fp16")]
impl DictionaryRows {
    pub(super) fn new() -> Self {
        use crate::prefill::{DICTIONARY_MAX_POSITIONS, HALF_FULL_WIDTH};
        Self {
            by_id: std::collections::HashMap::with_capacity(DICTIONARY_MAX_POSITIONS),
            first: Vec::with_capacity(DICTIONARY_MAX_POSITIONS),
            inverse: Vec::with_capacity(HALF_FULL_WIDTH),
        }
    }

    fn prepare(&mut self, tokens: &[u32; crate::prefill::HALF_FULL_WIDTH]) -> bool {
        use crate::prefill::DICTIONARY_MAX_POSITIONS;
        self.by_id.clear();
        self.first.clear();
        self.inverse.clear();
        for (row, &id) in tokens.iter().enumerate() {
            let code = if let Some(&code) = self.by_id.get(&id) {
                code
            } else {
                if self.first.len() == DICTIONARY_MAX_POSITIONS {
                    return false;
                }
                let code = self.first.len() as u16;
                self.by_id.insert(id, code);
                self.first.push((row as u16).to_le_bytes());
                code
            };
            self.inverse.push(code.to_le_bytes());
        }
        // Every padding row reads the valid row at input position zero.
        self.first
            .resize(self.first.len().div_ceil(64) * 64, [0; 2]);
        true
    }
}

/// One tensor that the FP16 route expands.
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct StagedWeights {
    pub(super) source: Slice,
    pub(super) layout: u32,
    pub(super) m: u32,
    pub(super) k: u32,
}

/// Some rows of an expanded tensor and where they start in its place.
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Part {
    first: u32,
    rows: u32,
    at: usize,
}

/// The parts of a tensor of `m` rows and `k` columns: one, or with `cut` as
/// many as its place has pieces. Each has whole tiles of 128 rows.
#[cfg(feature = "prefill-fp16")]
fn weight_parts(cut: bool, m: u32, k: u32) -> impl Iterator<Item = Part> {
    let most = if cut {
        (WEIGHT_PART_BYTES / (k as usize * size_of::<u16>())) as u32 / 128 * 128
    } else {
        m
    };
    (0..m.div_ceil(most)).map(move |i| Part {
        first: i * most,
        rows: most.min(m - i * most),
        at: i as usize * WEIGHT_PART_BYTES,
    })
}

/// The place in the bank for a mixer's tensor of `m` × `k` after `used` bytes,
/// and the bytes used with it, when the bank is in parts.
#[cfg(feature = "prefill-fp16")]
fn cut_place(used: usize, m: u32, k: u32) -> (usize, usize) {
    let parts = weight_parts(true, m, k).count();
    let bytes = if parts == 1 {
        m as usize * k as usize * size_of::<u16>()
    } else {
        parts * WEIGHT_PART_BYTES
    };
    let crosses = used / WEIGHT_PART_BYTES != (used + bytes - 1) / WEIGHT_PART_BYTES;
    let at = if crosses {
        used.next_multiple_of(WEIGHT_PART_BYTES)
    } else {
        used
    };
    (at, at + bytes)
}

/// The place of a tensor in W while blocks share expansions. Tensors that fit
/// leave the prefix free: there a recurrent layer of one block prepares its
/// inputs while the next block still needs the weights. It never does so in
/// the turn of a tensor that does not fit.
#[cfg(feature = "prefill-fp16")]
fn shared_place(w: Slice, m: u32, k: u32) -> Slice {
    let prefix = crate::prefill::FULL_RECURRENT_QKV_BYTES;
    let fits = m as usize * k as usize * size_of::<u16>() <= HALF_WEIGHT_BYTES - prefix;
    Slice {
        byte_offset: w.byte_offset + if fits { prefix } else { 0 },
        ..w
    }
}

/// The blocks per expansion, the memory of the later blocks and their record.
#[cfg(feature = "prefill-fp16")]
struct SharedBlocks {
    layout: SharedLayout,
    workspace: Slice,
    inputs: Slice,
    /// The FP16 tensors of the current layer and the free bytes after them.
    placed: Vec<StagedWeights>,
    bank: usize,
    recorded: Vec<Vec<Op>>,
}

/// Where the pieces of a prompt's work space are, and the room left in the
/// caches of a session that works there.
#[derive(Default)]
pub(super) struct Seats {
    pub places: crate::prompt_space::Places,
    pub ends: Vec<crate::prompt_space::End>,
}

struct HybridEncoder<'a> {
    profile: Option<Profile>,
    queue: &'a OwnedMetal,
    pending: Option<Pending>,
    pipelines: &'a Pipelines,
    handles: &'a [*const c_void],
    places: crate::prompt_space::Places,
    weight: Option<(Slice, u32)>,
    dense: &'a mut [f32],
    interleaved_pack: bool,
    /// Whether the expanded tensors are in parts.
    #[cfg(feature = "prefill-fp16")]
    cut: bool,
    #[cfg(feature = "prefill-fp16")]
    half_slots: Option<(Slice, Slice)>,
    #[cfg(feature = "prefill-fp16")]
    shared: Option<SharedBlocks>,
    /// The dispatches of the current block, which run later.
    #[cfg(feature = "prefill-fp16")]
    record: Option<std::cell::RefCell<Vec<Op>>>,
    #[cfg(feature = "prefill-fp16")]
    full_half_block: bool,
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    recurrent_inputs: bool,
    #[cfg(feature = "prefill-fp16")]
    direct_half_activation: bool,
    #[cfg(feature = "prefill-fp16")]
    register_full_end: usize,
    #[cfg(feature = "prefill-fp16")]
    single_register_end: usize,
    #[cfg(feature = "prefill-fp16")]
    up_gate: Option<Slice>,
    #[cfg(feature = "prefill-fp16")]
    half_activation_source: Option<Slice>,
    #[cfg(feature = "prefill-fp16")]
    staged_half_input: Option<HalfInput>,
    #[cfg(feature = "prefill-fp16")]
    gate_half_norm: bool,
    #[cfg(feature = "prefill-fp16")]
    share_half_input: bool,
    #[cfg(feature = "prefill-fp16")]
    dictionary_rows: Option<&'a mut DictionaryRows>,
    #[cfg(feature = "prefill-fp16")]
    prepared_plain_queries: bool,
    #[cfg(feature = "prefill-fp16")]
    attention: crate::attention_dispatch::PrefillAttention,
}

#[cfg(all(test, feature = "prefill-fp16"))]
thread_local! {
    #[cfg(feature = "sequences")]
    pub(super) static RECURRENT_INPUTS: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((true, 0)) };
    #[cfg(feature = "sequences")]
    static RECURRENT_WEIGHT_FILL: std::cell::Cell<Option<(Slice, Slice, usize, bool)>> =
        const { std::cell::Cell::new(None) };
    #[cfg(feature = "sequences")]
    pub(super) static RECURRENT_WEIGHT_FILLS: std::cell::Cell<[usize; 2]> =
        const { std::cell::Cell::new([0; 2]) };
    /// Bytes of the latest shared workspace, which lives while a prompt runs.
    pub(super) static SHARED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static HEAD_MAJOR_ATTENTION_TEST: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((true, 0)) };
    pub(super) static REGISTER_ATTENTION_TEST: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    pub(super) static DEVICE_Q_TEST: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((true, 0)) };
    pub(super) static DEVICE_Q_TRACE: std::cell::RefCell<Option<Vec<(u32, Slice)>>> =
        const { std::cell::RefCell::new(None) };
    pub(super) static LATE_ATTENTION_TEST_STAGED_BYTES: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(feature = "prefill-fp16")]
const REGISTER_BLOCK_WIDTH: usize = 2048;

#[cfg(feature = "prefill-fp16")]
pub(super) const FIRST_EARLY_REGISTER_BLOCK: usize = 0;

#[cfg(feature = "prefill-fp16")]
const FIRST_REGISTER_BLOCK: usize = 22528;

#[cfg(feature = "prefill-fp16")]
const LAST_REGISTER_BLOCK: usize = 47104;

#[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
pub(super) const DEVICE_QUERY_LAST_END: usize = LAST_REGISTER_BLOCK + REGISTER_BLOCK_WIDTH;

#[cfg(feature = "prefill-fp16")]
fn measured_register_block(first: usize) -> bool {
    (FIRST_REGISTER_BLOCK..=LAST_REGISTER_BLOCK).contains(&first)
        && (first - FIRST_REGISTER_BLOCK) % REGISTER_BLOCK_WIDTH == 0
}

#[cfg(feature = "prefill-fp16")]
fn register_attention(
    block: Kernel,
    first: usize,
    n: usize,
    full_end: usize,
    verified: bool,
) -> Kernel {
    let late =
        block == Kernel::PrefillAttentionBlockHalfHeadMajor && measured_register_block(first);
    let early = block == Kernel::PrefillAttentionBlockHalf
        && n == REGISTER_BLOCK_WIDTH
        && (FIRST_EARLY_REGISTER_BLOCK..FIRST_REGISTER_BLOCK).contains(&first)
        && first % REGISTER_BLOCK_WIDTH == 0
        && first + n <= full_end;
    if verified && (late || early) {
        Kernel::PrefillAttentionBlockHalfRegisters
    } else {
        block
    }
}

#[cfg(feature = "prefill-fp16")]
const LAST_SINGLE_REGISTER_BLOCK: usize = 96_256;

#[cfg(feature = "prefill-fp16")]
fn single_register_end(full_end: usize, capacity: usize, eligible: bool) -> usize {
    if eligible {
        full_end
            .min(capacity)
            .min(LAST_SINGLE_REGISTER_BLOCK + REGISTER_BLOCK_WIDTH)
    } else {
        0
    }
}

#[cfg(feature = "prefill-fp16")]
fn register_attention_for_block(
    block: Kernel,
    first: usize,
    n: usize,
    full_end: usize,
    single_end: usize,
    verified: bool,
    full: bool,
) -> Kernel {
    if verified
        && full
        && block == Kernel::PrefillAttentionBlockHalf
        && n == REGISTER_BLOCK_WIDTH
        && first > LAST_REGISTER_BLOCK
        && first % REGISTER_BLOCK_WIDTH == 0
        && first.checked_add(n).is_some_and(|end| end <= single_end)
    {
        return Kernel::PrefillAttentionBlockHalfRegisters;
    }
    register_attention(block, first, n, full_end, verified)
}

/// The block-product launch that replaces a per-query prefill attention
/// launch of the FP16 prefill, or `None` to keep it. The per-query kernels
/// take one position (four threadgroups) or, paired, two positions (two
/// threadgroups) per K/V head, and the block's first position at buffer 4.
#[cfg(feature = "prefill-fp16")]
fn block_attention(
    choice: crate::attention_dispatch::PrefillAttention,
    kernel: Kernel,
    groups: u32,
    inline: Option<(usize, &[u8])>,
) -> Option<(Kernel, u32, [u8; 8])> {
    let (block, per_position) = match kernel {
        Kernel::PrefillAttention => (Kernel::PrefillAttentionBlock, 4),
        Kernel::PrefillAttentionHalf => (Kernel::PrefillAttentionBlockHalf, 4),
        Kernel::PrefillAttentionPair => (Kernel::PrefillAttentionBlock, 2),
        Kernel::PrefillAttentionPairHalf => (Kernel::PrefillAttentionBlockHalf, 2),
        _ => return None,
    };
    let Some((4, p)) = inline else { return None };
    let (first, n) = (word(p, 0), groups / per_position);
    if n == 0 || !choice.block(first + n) {
        return None;
    }
    // Benchmark coverage was thirteen full 2,048-query blocks whose last
    // positions had 24,576 through 49,152 keys.
    let head_major =
        block == Kernel::PrefillAttentionBlockHalf && n == 2048 && (22528..=47104).contains(&first);
    #[cfg(test)]
    let head_major = head_major && HEAD_MAJOR_ATTENTION_TEST.get().0;
    let block = if head_major {
        Kernel::PrefillAttentionBlockHalfHeadMajor
    } else {
        block
    };
    let mut params = [0u8; 8];
    params[..4].copy_from_slice(&first.to_le_bytes());
    params[4..].copy_from_slice(&n.to_le_bytes());
    Some((
        block,
        4 * n.div_ceil(crate::metal::PREFILL_ATTENTION_BLOCK_ROWS),
        params,
    ))
}

#[cfg(feature = "prefill-fp16")]
fn device_query_block(
    choice: crate::attention_dispatch::PrefillAttention,
    first: u32,
    full_end: usize,
    verified: bool,
) -> Option<(u32, [u8; 8])> {
    if !verified || first == 0 {
        return None;
    }
    let (block, groups, params) = block_attention(
        choice,
        Kernel::PrefillAttentionPairHalf,
        2 * REGISTER_BLOCK_WIDTH as u32,
        Some((4, &first.to_le_bytes())),
    )?;
    let selected = register_attention(
        block,
        first as usize,
        REGISTER_BLOCK_WIDTH,
        full_end,
        verified,
    );
    (selected == Kernel::PrefillAttentionBlockHalfRegisters).then_some((groups, params))
}

fn percent(m: u32, k: u32, n: u32) -> u32 {
    if n < MIN_POSITIONS {
        return 0;
    }
    let is_ffn = matches!((m, k), (12288, 4096) | (4096, 12288));
    if n < 384 {
        // At this width CPU expansion and extra joins amortize only for FFN.
        return if is_ffn { 10 } else { 0 };
    }
    let is_large_projection = k == 4096 && matches!(m, 4096 | 8192);
    if !(is_ffn || is_large_projection) {
        return 0;
    }
    #[cfg(test)]
    if std::env::var_os("LWIE_TEST_SERIAL_HYBRID_BLAS").is_some() {
        return CPU_PERCENT;
    }
    if n >= WIDE_MIN_POSITIONS {
        WIDE_CPU_PERCENT
    } else {
        CPU_PERCENT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(feature = "prefill-fp16")]
    fn every_cpu_projection_is_eligible_for_the_half_path() {
        let shapes = [
            (32, 4096),
            (1024, 4096),
            (4096, 4096),
            (8192, 4096),
            (12288, 4096),
            (4096, 12288),
            (4096, 8192),
        ];
        for (m, k) in shapes {
            for n in (32..=4096).step_by(32) {
                assert!(
                    percent(m, k, n) == 0 || use_fp16(m, k, n),
                    "projection {m} × {k} at {n}"
                );
            }
        }
    }

    /// Rows and columns of each layer's tensors, in the order of its products.
    #[cfg(feature = "prefill-fp16")]
    fn layers() -> [Vec<(u32, u32)>; 3] {
        use crate::qwen35::{FFN, KV_WIDTH, RECURRENT_QKV, RECURRENT_RANK, WIDTH};
        let [width, ffn, kv, qkv, rank] =
            [WIDTH, FFN, KV_WIDTH, RECURRENT_QKV, RECURRENT_RANK].map(|n| n as u32);
        let feed_forward = [(ffn, width), (ffn, width), (width, ffn)];
        let recurrent = [
            (qkv, width),
            (width, width),
            (rank, width),
            (rank, width),
            (width, width),
        ];
        let attention = [(2 * width, width), (kv, width), (kv, width), (width, width)];
        // The prediction head's own turn, when a prompt feeds it.
        let head = [(width, 2 * width), (kv, width), (kv, width)];
        [
            [&recurrent[..], &feed_forward].concat(),
            [&attention[..], &feed_forward].concat(),
            head.to_vec(),
        ]
    }

    /// A CPU product or a full bank would fail a prompt with shared blocks.
    #[test]
    #[cfg(feature = "prefill-fp16")]
    fn no_projection_of_a_layer_leaves_the_shared_fp16_route() {
        for layer in layers() {
            for n in (32..=2048).step_by(32) {
                let staged = layer
                    .iter()
                    .filter(|&&(m, k)| use_fp16(m, k, n))
                    .collect::<Vec<_>>();
                assert!(
                    layer
                        .iter()
                        .all(|&(m, k)| use_fp16(m, k, n) || percent(m, k, n) == 0),
                    "{n}"
                );
                let bytes = |&&(m, k): &&(u32, u32)| m as usize * k as usize * 2;
                // W takes the first feed-forward tensor of a layer.
                let in_w = staged
                    .iter()
                    .map(bytes)
                    .find(|&b| b == HALF_WEIGHT_BYTES)
                    .unwrap_or(0);
                assert!(
                    staged.iter().map(bytes).sum::<usize>() - in_w
                        <= crate::prefill::LAYER_BANK_BYTES
                );
                // The mixer's tensors part at the middle of their share.
                let mixer = staged
                    .iter()
                    .map(bytes)
                    .filter(|&b| b != HALF_WEIGHT_BYTES)
                    .scan(0, |end, b| {
                        *end += b;
                        Some(*end)
                    })
                    .collect::<Vec<_>>();
                let half = crate::prefill::LAYER_BANK_BYTES / 2 - HALF_WEIGHT_BYTES;
                assert!(
                    mixer.iter().all(|&end| end <= 2 * half)
                        && (mixer.contains(&half) || mixer.last() < Some(&half))
                );
            }
        }
    }

    /// The same layers with every tensor in parts.
    #[test]
    #[cfg(feature = "prefill-fp16")]
    fn parts_cover_each_tensor_and_no_tensor_crosses_a_piece() {
        let staged = |layer: Vec<(u32, u32)>| {
            layer
                .into_iter()
                .filter(|&(m, k)| use_fp16(m, k, 32))
                .collect::<Vec<_>>()
        };
        for (m, k) in layers().into_iter().flat_map(staged) {
            let parts = weight_parts(true, m, k).collect::<Vec<_>>();
            assert_eq!(parts.iter().map(|p| p.rows).sum::<u32>(), m);
            assert!(parts
                .windows(2)
                .all(|p| p[0].first + p[0].rows == p[1].first
                    && p[0].at + WEIGHT_PART_BYTES == p[1].at));
            assert!(parts.iter().all(
                |p| p.rows % 128 == 0 && p.rows as usize * k as usize * 2 <= WEIGHT_PART_BYTES
            ));
            assert_eq!(
                weight_parts(false, m, k).collect::<Vec<_>>(),
                [Part {
                    first: 0,
                    rows: m,
                    at: 0
                }]
            );
        }
        let whole = |&(m, k): &(u32, u32)| m as usize * k as usize * 2 == HALF_WEIGHT_BYTES;
        for layer in layers().map(staged) {
            // The bank holds two feed-forward tensors before the mixer's.
            assert!(layer
                .iter()
                .filter(|t| whole(t))
                .all(|&(m, k)| weight_parts(true, m, k).count() == 3));
            let mixer = layer.iter().filter(|t| !whole(t));
            let mut used = 0;
            for &(m, k) in mixer {
                let (at, next) = cut_place(used, m, k);
                assert!(at >= used);
                for part in weight_parts(true, m, k) {
                    let bytes = part.rows as usize * k as usize * 2;
                    assert_eq!(
                        (at + part.at) / WEIGHT_PART_BYTES,
                        (at + part.at + bytes - 1) / WEIGHT_PART_BYTES
                    );
                    assert!(at + part.at + bytes <= next);
                }
                used = next;
            }
            assert!(used <= 4 * WEIGHT_PART_BYTES);
        }
    }

    #[test]
    fn cpu_split_amortizes_weight_expansion_and_preserves_workspace_limit() {
        for (m, k) in [(12288, 4096), (4096, 12288), (8192, 4096), (4096, 4096)] {
            let ffn = m == 12288 || k == 12288;
            assert_eq!(percent(m, k, 224), 0);
            assert_eq!(percent(m, k, 256), if ffn { 10 } else { 0 });
            assert_eq!(percent(m, k, 352), if ffn { 10 } else { 0 });
            assert_eq!(percent(m, k, 384), 20);
            assert_eq!(percent(m, k, 928), 20);
            assert_eq!(percent(m, k, 960), 28);
            assert_eq!(percent(m, k, 1024), 28);
            for n in [256, 384, 512, 960, 1024] {
                for tile in [32, 64] {
                    let rows = m * percent(m, k, n) / 100 / tile * tile;
                    assert!(rows as usize * k as usize <= WORKSPACE_WORDS);
                }
            }
        }
        assert_eq!(percent(1024, 4096, 512), 0);
    }
}

fn word(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap())
}

impl HybridEncoder<'_> {
    #[cfg(not(feature = "prefill-fp16"))]
    fn encoder(&self) -> io::Result<MetalEncoder<'_>> {
        self.live()
    }

    #[cfg(feature = "prefill-fp16")]
    fn encoder(&self) -> io::Result<Target<'_>> {
        match self.record.as_ref() {
            Some(record) => Ok(Target::Record(record.borrow_mut())),
            None => self.live().map(Target::Live),
        }
    }

    fn live(&self) -> io::Result<MetalEncoder<'_>> {
        let pending = self
            .pending
            .as_ref()
            .ok_or_else(|| io::Error::other("Missing hybrid encoder"))?;
        Ok(
            unsafe { MetalEncoder::new(pending.encoder.0, self.pipelines, self.handles) }?
                .with_places(Some(&self.places)),
        )
    }

    fn range(&self, s: Slice, bytes: usize) -> io::Result<*mut u8> {
        let s = self.places.resolve(s);
        let handle = self
            .handles
            .get(s.buffer)
            .filter(|h| !h.is_null())
            .ok_or_else(|| io::Error::other("Missing hybrid buffer"))?;
        let ptr = unsafe { lwie_metal_buffer_range(*handle, s.byte_offset, bytes) };
        if ptr.is_null() {
            Err(io::Error::other("Invalid hybrid buffer range"))
        } else {
            Ok(ptr)
        }
    }

    fn project(
        &mut self,
        kernel: Kernel,
        threads: u32,
        b: &[Slice],
        p: (usize, &[u8]),
    ) -> io::Result<()> {
        #[cfg(feature = "prefill-fp16")]
        if self.record.is_some() {
            return Err(io::Error::other(
                "Prompt blocks with CPU products cannot share weights",
            ));
        }
        let [m, k, xs, ys, n] = [
            word(p.1, 0),
            word(p.1, 1) * 32,
            word(p.1, 2),
            word(p.1, 3),
            word(p.1, 4) * 32,
        ];
        let tile_rows = if kernel == Kernel::PrefillTileWide {
            64
        } else {
            32
        };
        let share = percent(m, k, n);
        let partitions = if share == WIDE_CPU_PERCENT { 8 } else { 1 };
        let cpu_rows = m * share / 100 / tile_rows * tile_rows;
        let gpu_rows = m - cpu_rows;
        let kernel = if self.interleaved_pack {
            Kernel::PrefillTileInterleaved
        } else {
            kernel
        };
        if cpu_rows as usize * k as usize > self.dense.len() {
            return Err(io::Error::other("Hybrid FP32 scratch too small"));
        }
        let (source, layout) = self
            .weight
            .take()
            .ok_or_else(|| io::Error::other("Missing hybrid weight layout"))?;
        let w = self.range(source, (m * k / 32 * 34) as usize)?;
        let x = self.range(b[1], ((n - 1) * xs + k) as usize * 4)?;
        let y = self.range(b[2], ((n - 1) * ys + m) as usize * 4)?;

        // This wait makes the current input and packed weight prefix ready.
        self.pending
            .take()
            .ok_or_else(|| io::Error::other("Missing hybrid command"))?
            .finish()?;
        let mut gpu = Pending::begin(self.queue)?;
        unsafe { MetalEncoder::new(gpu.encoder.0, self.pipelines, self.handles)? }
            .with_places(Some(&self.places))
            .dispatch(kernel, gpu_rows / tile_rows * (n / 32), threads, b, Some(p))?;
        gpu.end();
        // Both readers see complete input/weights. The output segments do not
        // overlap even within a cache line. Join before any further dispatch.
        unsafe {
            lwie_hybrid_commit(gpu.buffer.0);
            lwie_hybrid_product(
                w,
                x.cast(),
                y.cast(),
                self.dense.as_mut_ptr(),
                m,
                k,
                n,
                xs,
                ys,
                gpu_rows,
                layout,
                partitions,
            );
            if lwie_hybrid_wait(gpu.buffer.0) != 0 {
                return Err(io::Error::other("Hybrid Metal projection did not complete"));
            }
        }
        self.pending = Some(Pending::begin(self.queue)?);
        Ok(())
    }
}

#[cfg(feature = "prefill-fp16")]
fn use_fp16(m: u32, k: u32, n: u32) -> bool {
    m % 64 == 0 && k % 64 == 0 && n >= 32 && n % 32 == 0 && m * k <= 4096 * 12288
}

impl HybridEncoder<'_> {
    /// Follow the block and the stage; in `stages` mode, commit the current
    /// command buffer without waiting when either changes.
    fn observe(
        &mut self,
        kernel: Kernel,
        groups: u32,
        inline: Option<(usize, &[u8])>,
    ) -> io::Result<()> {
        self.observe_as(kernel, groups, inline, None)
    }

    fn observe_as(
        &mut self,
        kernel: Kernel,
        _groups: u32,
        inline: Option<(usize, &[u8])>,
        forced: Option<Stage>,
    ) -> io::Result<()> {
        let Some(profile) = self.profile.as_mut() else {
            return Ok(());
        };
        #[cfg(feature = "prefill-fp16")]
        if let Some(record) = self.record.as_ref() {
            record.borrow_mut().push(Op::Mark(
                profile.block,
                forced.unwrap_or_else(|| stage(kernel, inline)),
            ));
            return Ok(());
        }
        if kernel == Kernel::ResidualRms && profile.block.1 != 0 {
            profile.block = (profile.block.0 + 1, 0);
        }
        let next = (
            profile.block,
            forced.unwrap_or_else(|| stage(kernel, inline)),
        );
        self.enter(next)
    }

    /// Start work under the label `next`.
    fn enter(&mut self, next: ((u32, u32), Stage)) -> io::Result<()> {
        let Some(profile) = self.profile.as_mut() else {
            return Ok(());
        };
        let split = profile.mode == ProfileMode::Stages && profile.used && next != profile.label;
        let label = profile.label;
        profile.label = next;
        profile.used = true;
        if split {
            let mut done = self
                .pending
                .take()
                .ok_or_else(|| io::Error::other("Missing hybrid command"))?;
            done.end();
            unsafe { lwie_hybrid_commit(done.buffer.0) };
            self.profile
                .as_mut()
                .unwrap()
                .committed
                .push((label, done, host_seconds()));
            self.pending = Some(Pending::begin(self.queue)?);
        }
        Ok(())
    }

    /// Commit the last command buffer, wait for it and print where the time
    /// went: one `prefill_stage` line per block and stage, then the totals.
    fn finish_profiled(&mut self, mut profile: Profile) -> io::Result<()> {
        let mut last = self
            .pending
            .take()
            .ok_or_else(|| io::Error::other("Missing hybrid command"))?;
        last.end();
        unsafe { lwie_hybrid_commit(last.buffer.0) };
        let committed = host_seconds();
        profile.committed.push((profile.label, last, committed));
        let failed = unsafe { lwie_hybrid_wait(profile.committed.last().unwrap().1.buffer.0) };
        let done = host_seconds();
        if failed != 0 {
            return Err(io::Error::other("Metal command did not complete"));
        }
        let mut stages: Vec<(((u32, u32), Stage), f64, usize)> = Vec::new();
        let (mut busy, mut first_start, mut last_end) = (0.0, f64::INFINITY, 0.0_f64);
        for (label, pending, _) in &profile.committed {
            if unsafe { lwie_hybrid_wait(pending.buffer.0) } != 0 {
                return Err(io::Error::other("Metal command did not complete"));
            }
            let (mut start, mut end) = (0.0, 0.0);
            unsafe { lwie_metal_gpu_interval(pending.buffer.0, &mut start, &mut end) };
            if end <= start {
                continue;
            }
            busy += end - start;
            first_start = first_start.min(start);
            last_end = last_end.max(end);
            match stages.iter_mut().find(|s| s.0 == *label) {
                Some(s) => {
                    s.1 += end - start;
                    s.2 += 1;
                }
                None => stages.push((*label, end - start, 1)),
            }
        }
        let first_commit = profile.committed[0].2;
        let ms = |s: f64| s * 1e3;
        if profile.mode == ProfileMode::Stages {
            for (((index, width), stage), seconds, count) in &stages {
                eprintln!("prefill_stage block={index} width={width} stage={stage} gpu_ms={:.3} buffers={count}",
                    ms(*seconds));
            }
        }
        eprintln!("prefill_profile buffers={} encode_ms={:.3} start_delay_ms={:.3} gpu_busy_ms={:.3} gpu_span_ms={:.3} \
            gaps_ms={:.3} return_ms={:.3} wall_ms={:.3}",
            profile.committed.len(), ms(first_commit - profile.started), ms(first_start - first_commit), ms(busy),
            ms(last_end - first_start), ms(last_end - first_start - busy), ms(done - last_end), ms(done - profile.started));
        Ok(())
    }
}

#[cfg(feature = "prefill-fp16")]
const DIRECT_HALF_POSITIONS: u32 = 2048;

#[cfg(all(test, feature = "prefill-fp16"))]
thread_local! {
    pub(super) static ATTENTION_STAGING: std::cell::Cell<(bool, usize)> = const { std::cell::Cell::new((true, 0)) };
    pub(super) static FFN_INPUT_STAGING: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((true, 0)) };
    pub(super) static FFN_HALF_RMS: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((true, 0)) };
    pub(super) static FIRST_RECURRENT_DICTIONARY: std::cell::Cell<(bool, usize)> =
        const { std::cell::Cell::new((true, 0)) };
    pub(super) static DELTA_ROUTES: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    /// A buffer of a test for `prefill::KEPT_ROWS`.
    #[cfg(feature = "mtp")]
    pub(super) static KEPT_ROWS_BUFFER: std::cell::Cell<Option<*const c_void>> = const { std::cell::Cell::new(None) };
    pub(super) static UP_EPILOGUES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static FUSED_ACTIVATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "prefill-fp16")]
impl HybridEncoder<'_> {
    /// Whether a block of `n` positions keeps FP16 results between products:
    /// one of 2,048, or a full block of a later stretch.
    fn is_direct(&self, n: u32) -> bool {
        n == DIRECT_HALF_POSITIONS || (self.cut && self.full_half_block)
    }

    fn expand_weights(&mut self, tensor: StagedWeights, w: Slice) -> io::Result<()> {
        let StagedWeights {
            source,
            layout,
            m,
            k,
        } = tensor;
        if let Some(record) = self.record.as_ref() {
            record.borrow_mut().push(Op::Weights(tensor, w));
            return Ok(());
        }
        self.observe_as(
            Kernel::PrefillHalfWeight,
            0,
            None,
            Some(Stage::StageWeights(m, k)),
        )?;
        for part in weight_parts(self.cut, m, k) {
            let params = [m, k / 32, layout, part.first].map(u32::to_le_bytes);
            let to = Slice {
                byte_offset: w.byte_offset + part.at,
                ..w
            };
            self.encoder()?.dispatch(
                Kernel::PrefillHalfWeight,
                part.rows * k / 512,
                128,
                &[source, to],
                Some((2, params.as_flattened())),
            )?;
        }
        Ok(())
    }

    /// Where the expanded `tensor` goes. When blocks take turns by layer, the
    /// first feed-forward tensor uses W. The two others open the bank and the
    /// mixer's follow each other after them (`Plan::shared_pieces`).
    fn weights_place(&mut self, w: Slice, tensor: StagedWeights) -> io::Result<Slice> {
        let StagedWeights { m, k, .. } = tensor;
        if self.record.is_none() {
            return Ok(w);
        }
        let Some(shared) = self.shared.as_mut() else {
            return Ok(w);
        };
        if shared.layout.turn == Turn::Tensor {
            return Ok(shared_place(w, m, k));
        }
        let bytes = m as usize * k as usize * size_of::<u16>();
        let at = if bytes == HALF_WEIGHT_BYTES {
            let before = shared
                .placed
                .iter()
                .filter(|t| (t.m, t.k) == (m, k) || (t.m, t.k) == (k, m))
                .count();
            shared.placed.push(tensor);
            if before == 0 {
                return Ok(w);
            }
            (before - 1)
                * if self.cut {
                    3 * WEIGHT_PART_BYTES
                } else {
                    HALF_WEIGHT_BYTES
                }
        } else if self.cut {
            let (at, used) = cut_place(shared.bank, m, k);
            shared.bank = used;
            if 6 * WEIGHT_PART_BYTES + used > shared.layout.bank {
                return Err(io::Error::other(
                    "A layer exceeds the bank of shared weights",
                ));
            }
            6 * WEIGHT_PART_BYTES + at
        } else {
            let at = 2 * HALF_WEIGHT_BYTES + shared.bank;
            shared.bank += bytes;
            at
        };
        if at + bytes > shared.layout.bank {
            return Err(io::Error::other(
                "A layer exceeds the bank of shared weights",
            ));
        }
        Ok(Slice {
            byte_offset: shared.workspace.byte_offset + at,
            ..shared.workspace
        })
    }

    fn encode_first_recurrent_dictionary(
        &mut self,
        [w, x]: [Slice; 2],
        weights: [Slice; 2],
        norm: Slice,
        dense: [Slice; 2],
        temporary: [Slice; 2],
        dictionary: &DictionaryRows,
    ) -> io::Result<()> {
        use crate::qwen35::{RECURRENT_QKV, WIDTH};
        let k = WIDTH as u32;
        let n = dictionary.first.len() as u32;
        let args = |words: [u32; 5]| words.map(u32::to_le_bytes);
        for (i, m) in [RECURRENT_QKV as u32, k].into_iter().enumerate() {
            let geometry = args([m, k / 32, k, m, n / 32]);
            let tensor = StagedWeights {
                source: weights[i],
                layout: 0,
                m,
                k,
            };
            let w = self.weights_place(w, tensor)?;
            self.expand_weights(tensor, w)?;
            #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
            if m == RECURRENT_QKV as u32 {
                RECURRENT_WEIGHT_FILL.set(Some((
                    weights[i],
                    w,
                    m as usize * k as usize * size_of::<u16>(),
                    true,
                )));
            }
            if i == 0 {
                self.observe(Kernel::PrefillDictionaryInputs, 0, None)?;
                self.encoder()?.dispatch(
                    Kernel::PrefillDictionaryInputs,
                    n * k / 512,
                    128,
                    &[norm, x],
                    Some((2, dictionary.first.as_flattened())),
                )?;
            }
            self.encoder()?.buffer_barrier()?;
            self.observe_as(
                Kernel::PrefillHalfTile64,
                0,
                None,
                Some(Stage::Multiply(m, k)),
            )?;
            self.encoder()?.dispatch(
                Kernel::PrefillHalfTile64,
                m / 64 * (n / 64),
                64,
                &[w, x, temporary[i]],
                Some((3, geometry.as_flattened())),
            )?;
            self.encoder()?.buffer_barrier()?;
        }
        self.observe(Kernel::PrefillDictionaryScatter, 0, None)?;
        let positions = dictionary.inverse.len() as u32;
        self.encoder()?.dispatch(
            Kernel::PrefillDictionaryScatter,
            positions * (RECURRENT_QKV + WIDTH) as u32 / 512,
            128,
            &[temporary[0], temporary[1], dense[0], dense[1]],
            Some((4, dictionary.inverse.as_flattened())),
        )?;
        self.encoder()?.buffer_barrier()
    }
}

impl Encoder for HybridEncoder<'_> {
    #[cfg(feature = "prefill-fp16")]
    fn project_first_recurrent(
        &mut self,
        weights: [Slice; 2],
        norm: Slice,
        dense: [Slice; 2],
        temporary: [Slice; 2],
        tokens: &[u32],
    ) -> io::Result<bool> {
        let Some((w, x)) = self.half_slots else {
            return Ok(false);
        };
        let Ok(tokens) = tokens.try_into() else {
            return Ok(false);
        };
        #[cfg(test)]
        if !FIRST_RECURRENT_DICTIONARY.get().0 {
            return Ok(false);
        }

        let Some(dictionary) = self.dictionary_rows.take() else {
            return Ok(false);
        };
        let result = if dictionary.prepare(tokens) {
            self.staged_half_input = None;
            self.share_half_input = false;
            self.encode_first_recurrent_dictionary(
                [w, x],
                weights,
                norm,
                dense,
                temporary,
                dictionary,
            )
            .map(|()| true)
        } else {
            Ok(false)
        };
        self.dictionary_rows = Some(dictionary);
        #[cfg(test)]
        if matches!(&result, Ok(true)) {
            let (enabled, count) = FIRST_RECURRENT_DICTIONARY.get();
            FIRST_RECURRENT_DICTIONARY.set((enabled, count + 1));
        }
        result
    }

    #[cfg(feature = "prefill-fp16")]
    fn fuse_prefill_up(&mut self, gate: Slice, positions: usize) -> bool {
        if self.half_slots.is_none()
            || !self.direct_half_activation
            || !self.is_direct(positions as u32)
        {
            return false;
        }
        self.up_gate = Some(gate);
        true
    }

    fn begin_prefill_block(&mut self, positions: u32, _full: bool) {
        #[cfg(feature = "prefill-fp16")]
        {
            self.full_half_block =
                _full && (self.cut || positions == crate::prefill::HALF_FULL_WIDTH as u32);
        }
        if let Some(profile) = self.profile.as_mut() {
            profile.block = (profile.block.0 + 1, positions);
        }
    }

    #[cfg(feature = "prefill-fp16")]
    fn stage_ffn_half_norm(
        &mut self,
        n: u32,
        [hidden, residual, rms, source]: [Slice; 4],
    ) -> io::Result<bool> {
        let Some((_, x)) = self.half_slots else {
            return Ok(false);
        };
        if !self.full_half_block
            || !self.direct_half_activation
            || !self.is_direct(n)
            || !self.pipelines.supports_half_ffn_rms()
        {
            return Ok(false);
        }
        #[cfg(test)]
        if !FFN_HALF_RMS.get().0 {
            return Ok(false);
        }
        if self.gate_half_norm || self.up_gate.is_some() || self.half_activation_source.is_some() {
            return Err(io::Error::other("Incomplete FP16 feed-forward projection"));
        }

        // Full-block gate consumes X immediately. The logical norm is dead
        // after the mixer and the next norm is written by the down stage.
        const WIDTH: u32 = crate::qwen35::WIDTH as u32;
        let epsilon = 1e-6f32.to_le_bytes();
        let inline = Some((4, epsilon.as_slice()));
        self.observe(Kernel::PrefillHalfFfnRms, n, inline)?;
        self.encoder()?.dispatch(
            Kernel::PrefillHalfFfnRms,
            n,
            crate::residual_rms::THREADS,
            &[hidden, residual, rms, x],
            inline,
        )?;
        self.encoder()?.buffer_barrier()?;
        self.staged_half_input = Some(HalfInput {
            source,
            positions: n,
            columns: WIDTH,
            stride: WIDTH,
        });
        self.share_half_input = false;
        self.gate_half_norm = true;
        #[cfg(test)]
        FFN_HALF_RMS.set((true, FFN_HALF_RMS.get().1 + 1));
        Ok(true)
    }

    #[cfg(feature = "prefill-fp16")]
    fn share_prefill_input(&mut self) {
        #[cfg(test)]
        if !ATTENTION_STAGING.get().0 {
            return;
        }
        self.share_half_input = self.half_slots.is_some();
    }

    fn dispatch(
        &mut self,
        kernel: Kernel,
        groups: u32,
        threads: u32,
        bindings: &[Slice],
        inline: Option<(usize, &[u8])>,
    ) -> io::Result<()> {
        self.observe(kernel, groups, inline)?;
        #[cfg(feature = "prefill-fp16")]
        if !matches!(
            kernel,
            Kernel::PrefillPack | Kernel::PrefillTile | Kernel::PrefillTileWide
        ) {
            self.staged_half_input = None;
            self.share_half_input = false;
        }
        #[cfg(feature = "prefill-fp16")]
        if (self.half_activation_source.is_some() || self.up_gate.is_some() || self.gate_half_norm)
            && !matches!(
                kernel,
                Kernel::PrefillPack | Kernel::PrefillTile | Kernel::PrefillTileWide
            )
        {
            return Err(io::Error::other("Incomplete FP16 feed-forward projection"));
        }
        if kernel == Kernel::PrefillPack {
            #[cfg(feature = "prefill-fp16")]
            if let Some((_, p)) = inline.filter(|_| self.cut) {
                let [m, k, n] = [word(p, 0), word(p, 1) * 32, word(p, 2)];
                if !use_fp16(m, k, n) && (m * k) as usize / 32 * 34 > RANK_PACK_BYTES {
                    return Err(io::Error::other(
                        "A tensor exceeds the room for packed weights",
                    ));
                }
            }
            if let Some((_, params)) = inline {
                self.weight = Some((bindings[0], word(params, 4)));
                let [m, k, n, tile_rows] = [
                    word(params, 0),
                    word(params, 1) * 32,
                    word(params, 2),
                    word(params, 3),
                ];
                #[cfg(feature = "prefill-fp16")]
                if self.half_slots.is_some() && use_fp16(m, k, n) {
                    return Ok(());
                }
                self.interleaved_pack = tile_rows == 64 && n >= 384 && percent(m, k, n) != 0;
                #[cfg(test)]
                if std::env::var_os("LWIE_TEST_ROW_MAJOR_PACK").is_some() {
                    self.interleaved_pack = false;
                }
                if self.interleaved_pack {
                    let mut p: [u8; 20] = params.try_into().unwrap();
                    // The CPU retains the original weight layout. Only
                    // the GPU scratch uses the interleaved destination.
                    p[16] |= 4;
                    return self.encoder()?.dispatch(
                        kernel,
                        groups,
                        threads,
                        bindings,
                        Some((2, &p)),
                    );
                }
            }
        }
        #[cfg(feature = "prefill-fp16")]
        if self.half_slots.is_some() {
            if let Some((block, groups, params)) =
                block_attention(self.attention, kernel, groups, inline)
            {
                let (first, n) = (word(&params, 0) as usize, word(&params, 1) as usize);
                let narrow = self.cut
                    && self.full_half_block
                    && block == Kernel::PrefillAttentionBlockHalf
                    && first + n <= self.single_register_end
                    && self.pipelines.supports_prefill_registers();
                let block = if narrow {
                    Kernel::PrefillAttentionBlockHalfRegisters
                } else {
                    block
                };
                let block = register_attention_for_block(
                    block,
                    word(&params, 0) as usize,
                    word(&params, 1) as usize,
                    self.register_full_end,
                    self.single_register_end,
                    self.pipelines.supports_prefill_registers(),
                    self.full_half_block,
                );
                self.encoder()?
                    .dispatch(block, groups, threads, bindings, Some((4, &params)))?;
                #[cfg(test)]
                if block == Kernel::PrefillAttentionBlockHalfRegisters {
                    REGISTER_ATTENTION_TEST.with(|value| value.set(value.get() + 1));
                }
                #[cfg(test)]
                if block == Kernel::PrefillAttentionBlockHalfHeadMajor {
                    HEAD_MAJOR_ATTENTION_TEST.with(|value| {
                        let (enabled, count) = value.get();
                        value.set((enabled, count + 1));
                    });
                }
                return Ok(());
            }
        }
        #[cfg(feature = "prefill-fp16")]
        if self.half_slots.is_some()
            && kernel == Kernel::PrefillDeltaStep
            && groups == 1024
            && threads == 128
        {
            if let Some((4, p)) = inline {
                let width = word(p, 0);
                if width >= 256 {
                    #[cfg(test)]
                    let enabled = std::env::var_os("LWIE_TEST_SINGLE_DELTA_ROW").is_none();
                    #[cfg(not(test))]
                    let enabled = true;
                    if enabled {
                        if self.full_half_block
                            && self.is_direct(width)
                            && self.pipelines.supports_half_delta_four()
                        {
                            #[cfg(test)]
                            DELTA_ROUTES.set((DELTA_ROUTES.get().0, DELTA_ROUTES.get().1 + 1));
                            return self.encoder()?.dispatch(
                                Kernel::PrefillHalfDeltaFour,
                                groups / 4,
                                threads,
                                bindings,
                                inline,
                            );
                        }
                        #[cfg(test)]
                        DELTA_ROUTES.set((DELTA_ROUTES.get().0 + 1, DELTA_ROUTES.get().1));
                        return self.encoder()?.dispatch(
                            Kernel::PrefillHalfDeltaTwo,
                            groups / 2,
                            threads,
                            bindings,
                            inline,
                        );
                    }
                }
            }
        }
        if matches!(kernel, Kernel::PrefillTile | Kernel::PrefillTileWide) {
            if let Some(p) = inline {
                let [m, k, n] = [word(p.1, 0), word(p.1, 1) * 32, word(p.1, 4) * 32];
                #[cfg(feature = "prefill-fp16")]
                let share_half_input = std::mem::take(&mut self.share_half_input);
                #[cfg(feature = "prefill-fp16")]
                let staged_half_input = self.staged_half_input.take();
                #[cfg(feature = "prefill-fp16")]
                let gate_half_norm = std::mem::take(&mut self.gate_half_norm);
                #[cfg(feature = "prefill-fp16")]
                if gate_half_norm {
                    let gate = HalfInput {
                        source: bindings[1],
                        positions: n,
                        columns: k,
                        stride: word(p.1, 2),
                    };
                    if staged_half_input != Some(gate)
                        || m != crate::qwen35::FFN as u32
                        || self.half_slots.is_none()
                        || self.up_gate.is_some()
                        || self.half_activation_source.is_some()
                    {
                        return Err(io::Error::other(
                            "Missing gate consumer for the staged half norm",
                        ));
                    }
                }
                #[cfg(feature = "prefill-fp16")]
                let direct_half_input = if let Some(source) = self.half_activation_source.take() {
                    if source != bindings[1]
                        || k != crate::qwen35::FFN as u32
                        || m != crate::qwen35::WIDTH as u32
                        || !self.is_direct(n)
                        || word(p.1, 2) != k
                    {
                        return Err(io::Error::other(
                            "Invalid down projection for direct half activation",
                        ));
                    }
                    true
                } else {
                    false
                };
                #[cfg(feature = "prefill-fp16")]
                if let Some((w, x)) = self.half_slots.filter(|_| use_fp16(m, k, n)) {
                    let (source, layout) = self
                        .weight
                        .take()
                        .ok_or_else(|| io::Error::other("Missing FP16 prefill weights"))?;
                    let param = |v: [u32; 4]| v.map(u32::to_le_bytes).concat();
                    let xs = word(p.1, 2);
                    let tensor = StagedWeights {
                        source,
                        layout,
                        m,
                        k,
                    };
                    let w = self.weights_place(w, tensor)?;
                    self.expand_weights(tensor, w)?;
                    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
                    if m == crate::qwen35::RECURRENT_QKV as u32 {
                        RECURRENT_WEIGHT_FILL.set(Some((
                            source,
                            w,
                            m as usize * k as usize * size_of::<u16>(),
                            false,
                        )));
                    }
                    if !direct_half_input {
                        let input = HalfInput {
                            source: bindings[1],
                            positions: n,
                            columns: k,
                            stride: xs,
                        };
                        // Fused up follows its gate with the same norm. Its
                        // new weights write W, so the adjacent X is still live.
                        let share_ffn_input = self.full_half_block && self.up_gate.is_some();
                        #[cfg(test)]
                        let share_ffn_input = share_ffn_input && FFN_INPUT_STAGING.get().0;
                        let reuse = (share_half_input || share_ffn_input || gate_half_norm)
                            && staged_half_input == Some(input);
                        #[cfg(test)]
                        if reuse && share_half_input {
                            let (enabled, count) = ATTENTION_STAGING.get();
                            ATTENTION_STAGING.set((enabled, count + 1));
                        }
                        #[cfg(test)]
                        if reuse && share_ffn_input {
                            let (enabled, count) = FFN_INPUT_STAGING.get();
                            FFN_INPUT_STAGING.set((enabled, count + 1));
                        }
                        if !reuse {
                            self.observe_as(
                                Kernel::PrefillHalfInput,
                                0,
                                None,
                                Some(Stage::StageInputs(m, k)),
                            )?;
                            self.encoder()?.dispatch(
                                Kernel::PrefillHalfInput,
                                n * k / 512,
                                128,
                                &[bindings[1], x],
                                Some((2, &param([k, xs, 0, 0]))),
                            )?;
                        }
                        // Group outputs are disjoint from the normalized
                        // source. Other compute invalidates this staging.
                        if self.is_direct(n) && k == crate::qwen35::WIDTH as u32 {
                            self.staged_half_input = Some(input);
                        }
                    }
                    self.encoder()?.buffer_barrier()?;
                    let mut args = [0u8; 20];
                    args.copy_from_slice(p.1);
                    args[8..12].copy_from_slice(&k.to_le_bytes());
                    if let Some(gate) = self.up_gate.take() {
                        if direct_half_input
                            || !self.is_direct(n)
                            || m != crate::qwen35::FFN as u32
                            || k != crate::qwen35::WIDTH as u32
                            || word(p.1, 3) != m
                            || gate == bindings[2]
                        {
                            return Err(io::Error::other("Invalid fused up projection"));
                        }
                        self.observe(Kernel::PrefillHalfUp, 0, Some((4, &args)))?;
                        for part in weight_parts(self.cut, m, k) {
                            args[..4].copy_from_slice(&part.rows.to_le_bytes());
                            let [w, gate, y] = [
                                (w, part.at),
                                (gate, part.first as usize * size_of::<f32>()),
                                (bindings[2], part.first as usize * size_of::<u16>()),
                            ]
                            .map(|(slice, bytes)| Slice {
                                byte_offset: slice.byte_offset + bytes,
                                ..slice
                            });
                            self.encoder()?.dispatch(
                                Kernel::PrefillHalfUp,
                                part.rows / 64 * (n / 64),
                                64,
                                &[w, x, gate, y],
                                Some((4, &args)),
                            )?;
                        }
                        self.half_activation_source = Some(bindings[2]);
                        #[cfg(test)]
                        {
                            FUSED_ACTIVATIONS.set(FUSED_ACTIVATIONS.get() + 1);
                            UP_EPILOGUES.set(UP_EPILOGUES.get() + 1);
                        }
                        return Ok(());
                    }
                    // The preceding up tile wrote the half input to its own
                    // output plane. The usual x plane was live throughout it.
                    let x = if direct_half_input { bindings[1] } else { x };
                    let (tile, rows, positions, workers) = if n % 64 == 0 {
                        (Kernel::PrefillHalfTile64, 64, 64, 64)
                    } else if m % 128 == 0 {
                        (Kernel::PrefillHalfTile128x32, 128, 32, 128)
                    } else {
                        (Kernel::PrefillHalfProjection, 64, 32, 128)
                    };
                    self.observe_as(tile, 0, None, Some(Stage::Multiply(m, k)))?;
                    for part in weight_parts(self.cut, m, k) {
                        args[..4].copy_from_slice(&part.rows.to_le_bytes());
                        let w = Slice {
                            byte_offset: w.byte_offset + part.at,
                            ..w
                        };
                        let y = Slice {
                            byte_offset: bindings[2].byte_offset
                                + part.first as usize * size_of::<f32>(),
                            ..bindings[2]
                        };
                        self.encoder()?.dispatch(
                            tile,
                            part.rows / rows * (n / positions),
                            workers,
                            &[w, x, y],
                            Some((3, &args)),
                        )?;
                    }
                    return Ok(());
                }
                if percent(m, k, n) != 0 {
                    return self.project(kernel, threads, bindings, p);
                }
            }
        }
        self.encoder()?
            .dispatch(kernel, groups, threads, bindings, inline)
    }

    fn buffer_barrier(&mut self) -> io::Result<()> {
        self.encoder()?.buffer_barrier()
    }
}

#[cfg(feature = "prefill-fp16")]
const HALF_WEIGHT_BYTES: usize = 4096 * 12288 * 2;

/// W and X.
#[cfg(feature = "prefill-fp16")]
pub(super) fn half_staging_sizes(width: usize) -> [usize; 2] {
    [HALF_WEIGHT_BYTES, width.max(1024) * 12288 * 2]
}

/// The pieces of W and X: one each, or a W in parts and the X of the width.
#[cfg(feature = "prefill-fp16")]
pub(crate) fn staging_pieces(plan: Option<&crate::prefill::Plan>) -> [Vec<usize>; 2] {
    let width = plan.map_or(1024, |plan| plan.widest());
    if plan.is_some_and(|plan| plan.cuts_weights()) {
        return [vec![WEIGHT_PART_BYTES; 3], vec![width * 12288 * 2]];
    }
    half_staging_sizes(width).map(|size| vec![size])
}

impl crate::prefill::PrefillEncoder for HybridEncoder<'_> {
    #[cfg(feature = "prefill-fp16")]
    fn shared_blocks(&self) -> Option<(SharedLayout, Slice)> {
        self.shared.as_ref().map(|s| (s.layout, s.workspace))
    }

    #[cfg(feature = "prefill-fp16")]
    fn record_block(&mut self, inputs: Option<Slice>) -> io::Result<()> {
        let shared = self
            .shared
            .as_mut()
            .ok_or_else(|| io::Error::other("No workspace for shared weights"))?;
        (shared.bank, shared.placed) = (0, Vec::new());
        if let Some(block) = self.record.replace(Default::default()) {
            shared.recorded.push(block.into_inner());
        }
        if let Some((_, x)) = self.half_slots.as_mut() {
            *x = inputs.unwrap_or(shared.inputs);
        }
        self.staged_half_input = None;
        self.share_half_input = false;
        Ok(())
    }

    #[cfg(feature = "prefill-fp16")]
    fn has_full_kernels(&self) -> bool {
        self.cut
    }

    #[cfg(feature = "prefill-fp16")]
    fn begin_layer(&mut self) {
        if let (Some(record), Some(shared)) = (self.record.as_ref(), self.shared.as_mut()) {
            record.borrow_mut().push(Op::Layer);
            (shared.bank, shared.placed) = (0, Vec::new());
        }
    }

    #[cfg(feature = "prefill-fp16")]
    fn run_recorded(&mut self) -> io::Result<()> {
        let shared = self
            .shared
            .as_mut()
            .ok_or_else(|| io::Error::other("No workspace for shared weights"))?;
        let mut blocks = std::mem::take(&mut shared.recorded);
        let (inputs, turn) = (shared.inputs, shared.layout.turn);
        blocks.extend(self.record.take().map(|block| block.into_inner()));
        if let Some((_, x)) = self.half_slots.as_mut() {
            *x = inputs;
        }
        self.staged_half_input = None;
        self.share_half_input = false;
        for op in super::prefill_shared::interleave(blocks, turn) {
            match op {
                Op::Mark(block, stage) => self.enter((block, stage))?,
                Op::Weights(tensor, place) => self.expand_weights(tensor, place)?,
                Op::Dispatch {
                    kernel,
                    groups,
                    threads,
                    bindings,
                    inline,
                } => self.live()?.dispatch(
                    kernel,
                    groups,
                    threads,
                    &bindings,
                    inline.as_ref().map(|(index, bytes)| (*index, &bytes[..])),
                )?,
                Op::DeviceQueries {
                    groups,
                    inputs,
                    packed,
                    params,
                } => self
                    .live()?
                    .dispatch_device_query_attention(groups, inputs, packed, &params)?,
                #[cfg(feature = "sequences")]
                Op::RecurrentInputs(bindings, ring_start) => self
                    .live()?
                    .prepare_recurrent_inputs(bindings, ring_start)?,
                Op::Layer => {}
                Op::Barrier => self.live()?.buffer_barrier()?,
            }
        }
        Ok(())
    }

    fn use_half_ffn(&self, positions: u32) -> bool {
        #[cfg(feature = "prefill-fp16")]
        {
            let m = crate::qwen35::FFN as u32;
            let k = crate::qwen35::WIDTH as u32;
            self.half_slots.is_some() && use_fp16(m, k, positions) && use_fp16(k, m, positions)
        }
        #[cfg(not(feature = "prefill-fp16"))]
        {
            let _ = positions;
            false
        }
    }

    #[cfg(feature = "prefill-fp16")]
    fn attend_with_device_queries(
        &mut self,
        first: u32,
        inputs: [Slice; 4],
        packed: Slice,
    ) -> io::Result<bool> {
        if !self.prepared_plain_queries || self.half_slots.is_none() || !self.full_half_block {
            return Ok(false);
        }
        #[cfg(test)]
        if !DEVICE_Q_TEST.get().0 {
            return Ok(false);
        }

        let verified = self.pipelines.supports_prefill_registers()
            && self.pipelines.supports_prefill_device_q();
        let Some((groups, params)) =
            device_query_block(self.attention, first, self.register_full_end, verified)
        else {
            return Ok(false);
        };
        if self.gate_half_norm || self.up_gate.is_some() || self.half_activation_source.is_some() {
            return Err(io::Error::other("Incomplete FP16 feed-forward projection"));
        }
        self.staged_half_input = None;
        self.share_half_input = false;
        self.observe(Kernel::PrefillAttentionPairHalf, groups, None)?;
        self.encoder()?
            .dispatch_device_query_attention(groups, inputs, packed, &params)?;
        #[cfg(test)]
        {
            DEVICE_Q_TEST.set((true, DEVICE_Q_TEST.get().1 + 1));
            DEVICE_Q_TRACE.with_borrow_mut(|trace| {
                if let Some(trace) = trace {
                    trace.push((first, packed));
                }
            });
        }
        Ok(true)
    }

    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
    fn reset_recurrent_weight_witness(&mut self) {
        RECURRENT_WEIGHT_FILL.set(None);
    }

    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
    fn check_recurrent_weight_witness(&self, weight: Slice, destination: Slice) {
        let (source, written, bytes, dictionary) = RECURRENT_WEIGHT_FILL
            .take()
            .expect("this recurrent layer did not fill W before owner preparation");
        let layered = self.record.is_some()
            && self
                .shared
                .as_ref()
                .is_some_and(|s| s.layout.turn == Turn::Layer);
        let destination = if layered { written } else { destination };
        assert_eq!(
            (source, written, bytes),
            (
                weight,
                destination,
                crate::prefill::FULL_RECURRENT_QKV_BYTES
            )
        );
        let mut counts = RECURRENT_WEIGHT_FILLS.get();
        counts[usize::from(dictionary)] += 1;
        RECURRENT_WEIGHT_FILLS.set(counts);
    }

    #[cfg(all(
        test,
        feature = "prefill-fp16",
        feature = "sequences",
        feature = "sampling",
        feature = "mtp",
        feature = "kv-fp16"
    ))]
    fn capture_owner_and_queries(
        &mut self,
        start: usize,
        layer: usize,
        planes: [Slice; 3],
    ) -> io::Result<()> {
        if let Some(record) = super::prefill_recurrent_inputs_check::coexist_record(start, layer)? {
            super::prefill_recurrent_inputs_check::coexist_copy(
                &mut self.live()?,
                self.handles,
                record,
                planes,
            )?;
        }
        Ok(())
    }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    fn recurrent_inputs_destination(
        &self,
        layout: impl FnOnce() -> Option<Slice>,
    ) -> Option<Slice> {
        if !self.recurrent_inputs || !self.full_half_block {
            return None;
        }
        #[cfg(test)]
        if !RECURRENT_INPUTS.get().0 {
            return None;
        }
        let raw = layout()?;
        let (weights, inputs) = self.half_slots?;
        let owner = self.handles.get(weights.buffer)?;
        let blocked = self.handles.get(raw.buffer)?;
        let input_owner = self.handles.get(inputs.buffer)?;
        if weights.byte_offset != 0 || owner == blocked || owner == input_owner {
            return None;
        }
        // QKV's FP16 expansion fills this prefix of W in both the dense and
        // dictionary paths. QKV, Z and rank have finished their reads. Its
        // consumer uses this temporary before the next O weight expansion.
        self.range(weights, crate::prefill::FULL_RECURRENT_QKV_BYTES)
            .ok()?;
        // A bank holds the tensors of the layer until its last block has run.
        // The space after them is free.
        if let Some(shared) = self
            .shared
            .as_ref()
            .filter(|s| self.record.is_some() && s.layout.turn == Turn::Layer)
        {
            let layout = shared.layout;
            return (layout.blocks - layout.bank >= crate::prefill::FULL_RECURRENT_QKV_BYTES)
                .then_some(Slice {
                    byte_offset: shared.workspace.byte_offset + layout.bank,
                    ..shared.workspace
                });
        }
        Some(weights)
    }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    fn prepare_recurrent_inputs(
        &mut self,
        bindings: [Slice; 7],
        ring_start: u32,
    ) -> io::Result<()> {
        if self.up_gate.is_some() || self.half_activation_source.is_some() || self.gate_half_norm {
            return Err(io::Error::other("Incomplete FP16 feed-forward projection"));
        }
        self.encoder()?
            .prepare_recurrent_inputs(bindings, ring_start)?;
        // The intermediate rank projections have finished using staged X.
        self.staged_half_input = None;
        self.share_half_input = false;
        #[cfg(test)]
        RECURRENT_INPUTS.set((true, RECURRENT_INPUTS.get().1 + 1));
        Ok(())
    }
}

/// Whether the session alone allows the single-prompt register reader.
#[cfg(feature = "prefill-fp16")]
pub(super) fn plain_single(model: &NativeModel) -> bool {
    let plain = profile_mode().is_none() && model.bindings.workspace.sequences() == 1;
    #[cfg(feature = "sampling")]
    let plain = plain && model.sampling().is_none();
    plain
}

pub(super) fn execute(
    model: &mut NativeModel,
    tokens: &[u32],
    end: usize,
    dense: &mut [f32],
    head: Option<&FedHead>,
    _plain_prefill: bool,
    skip: usize,
    select: bool,
    seats: Seats,
) -> io::Result<()> {
    #[cfg_attr(not(feature = "prefill-fp16"), allow(unused_mut, unused_variables))]
    let Seats {
        mut places,
        mut ends,
    } = seats;
    // The prompt's first position. A resumed prompt keeps the schedule of
    // the whole prompt, so every choice below is made from here.
    let origin = end - tokens.len();
    let mode = profile_mode();
    let started = host_seconds();
    #[cfg(feature = "prefill-fp16")]
    let mut extras = Vec::new();
    // The table: the trunk's buffers, the fed head's, then the FP16 staging.
    let base = model.handles.len();
    #[cfg_attr(not(feature = "prefill-fp16"), allow(unused_mut))]
    let mut handles = fed_handles(&model.handles, head);
    #[cfg(feature = "prefill-fp16")]
    let mut half_slots = None;
    #[cfg(feature = "prefill-fp16")]
    let mut shared = None;
    #[cfg(feature = "prefill-fp16")]
    if model.half_prefill {
        let rec = unsafe { lwie_metal_working_set(model.device.0) };
        #[cfg(feature = "sequences")]
        let staged = model
            .prepared_pair
            .as_ref()
            .and_then(|pair| pair.staging.as_ref())
            .filter(|_| head.is_none())
            .map(|ready| (&ready.handles[..], ready.bytes));
        #[cfg(not(feature = "sequences"))]
        let staged: Option<(&[*const std::ffi::c_void], usize)> = None;
        let sizes = staging_pieces(model.blocked_prefill.as_ref().map(|p| &p.plan));
        let sizes = sizes.each_ref().map(|pieces| &pieces[..]);
        let staging_bytes = staged.map_or(sizes.concat().iter().sum(), |(_, bytes)| bytes);
        let bytes = model.resident_bytes
            + model
                .blocked_prefill
                .as_ref()
                .map_or(0, |p| p.working_set_bytes as u64)
            + (staging_bytes + dense.len() * 4) as u64;
        if rec != 0 && bytes > rec {
            return Err(io::Error::other(
                "FP16 staging exceeds the Metal working set",
            ));
        }
        let base = handles.len();
        if let Some((prepared_handles, _)) = staged {
            handles = std::borrow::Cow::Borrowed(prepared_handles);
        } else {
            for pieces in sizes {
                let slot = handles.len();
                let spilled = if ends.is_empty() {
                    pieces.iter().sum()
                } else {
                    places.seat(
                        &mut ends,
                        Slice {
                            buffer: slot,
                            byte_offset: 0,
                        },
                        pieces,
                        slot,
                    )
                };
                let mut handle = std::ptr::null();
                if spilled > 0 {
                    extras.push(object(
                        unsafe { lwie_metal_shared_buffer(model.device.0, spilled) },
                        "Cannot allocate FP16 staging buffer",
                    )?);
                    handle = extras[extras.len() - 1].0;
                }
                handles.to_mut().push(handle);
            }
        }
        half_slots = Some((
            Slice {
                buffer: base,
                byte_offset: 0,
            },
            Slice {
                buffer: base + 1,
                byte_offset: 0,
            },
        ));
        let tight = model.is_tight();
        let count = match (
            model.blocked_prefill.as_ref().and_then(|p| p.plan.stretch),
            model.shared_blocks,
        ) {
            (Some(stretch), _) => stretch.count,
            (None, 0) => crate::prefill::auto_shared_blocks(tokens.len(), tight),
            (None, count) => count,
        };
        if count > 1 {
            let layout = model.blocked_prefill.as_ref().and_then(|p| {
                p.plan
                    .shared_layout(skip, tokens.len(), count, staged.is_some())
            });
            // What the caches' ends don't hold.
            let mut size = layout.map_or(0, |layout| layout.bytes);
            let mut seated = places.clone();
            if let Some(layout) = layout.filter(|_| !ends.is_empty()) {
                let pieces = model
                    .blocked_prefill
                    .as_ref()
                    .map_or(Vec::new(), |p| p.plan.shared_pieces(tokens.len(), &layout));
                size = seated.seat(
                    &mut ends,
                    Slice {
                        buffer: handles.len(),
                        byte_offset: 0,
                    },
                    &pieces,
                    handles.len(),
                );
            }
            let limit = unsafe { lwie_metal_max_buffer(model.device.0) };
            // Without room, every block expands its own weights. The device's
            // count includes a prediction head and the copies of this prompt.
            let allocated = model.metal_allocated_bytes().max(bytes);
            if let Some(layout) =
                layout.filter(|_| size <= limit && (rec == 0 || allocated + size as u64 <= rec))
            {
                let buffer = if size == 0 {
                    Ok(None)
                } else {
                    object(
                        unsafe { lwie_metal_shared_buffer(model.device.0, size) },
                        "Cannot allocate the workspace of shared prompt blocks",
                    )
                    .map(Some)
                };
                if let Ok(buffer) = buffer {
                    let workspace = Slice {
                        buffer: handles.len(),
                        byte_offset: 0,
                    };
                    handles
                        .to_mut()
                        .push(buffer.as_ref().map_or(std::ptr::null(), |b| b.0));
                    extras.extend(buffer);
                    places = seated;
                    #[cfg(test)]
                    SHARED_BYTES.set(size);
                    let inputs = Slice {
                        buffer: base + 1,
                        byte_offset: 0,
                    };
                    shared = Some(SharedBlocks {
                        layout,
                        workspace,
                        inputs,
                        placed: Vec::new(),
                        bank: 0,
                        recorded: Vec::new(),
                    });
                }
            }
        }
    }
    #[cfg(all(test, feature = "prefill-fp16"))]
    LATE_ATTENTION_TEST_STAGED_BYTES.with(|sample| {
        if sample.get().is_some() {
            sample.set(Some(model.metal_allocated_bytes()));
        }
    });
    if mode.is_some() {
        eprintln!(
            "prefill_host staging_alloc_ms={:.3}",
            (host_seconds() - started) * 1e3
        );
    }
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    let prepared_plain_queries = head.is_none()
        && model
            .prepared_pair
            .as_ref()
            .is_some_and(|pair| pair.staging.is_some());
    #[cfg(all(feature = "prefill-fp16", feature = "sequences", feature = "sampling"))]
    let prepared_plain_queries = prepared_plain_queries && model.sampling().is_none();
    #[cfg(all(feature = "prefill-fp16", not(feature = "sequences")))]
    let prepared_plain_queries = false;
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    let recurrent_inputs = _plain_prefill
        && head.is_none()
        && mode.is_none()
        && model
            .prepared_pair
            .as_ref()
            .is_some_and(|pair| pair.staging.is_some())
        && model.pipelines.supports_recurrent_inputs()
        && model.pipelines.supports_half_delta_four()
        && model.prefill_attention != crate::attention_dispatch::PrefillAttention::Query;
    #[cfg(all(feature = "prefill-fp16", feature = "sequences", feature = "sampling"))]
    let recurrent_inputs = recurrent_inputs && model.sampling().is_none();
    #[cfg(all(
        test,
        feature = "prefill-fp16",
        feature = "sequences",
        feature = "sampling",
        feature = "mtp",
        feature = "kv-fp16"
    ))]
    if let Some(extra) = super::prefill_recurrent_inputs_check::coexist_handle(handles.len())? {
        handles.to_mut().push(extra);
    }
    #[cfg(all(test, feature = "prefill-fp16", feature = "mtp"))]
    if let Some(rows) = KEPT_ROWS_BUFFER.get() {
        crate::prefill::KEPT_ROWS.set(Some(Slice {
            buffer: handles.len(),
            byte_offset: 0,
        }));
        handles.to_mut().push(rows);
    }
    #[cfg_attr(
        not(all(feature = "prefill-fp16", feature = "speculative")),
        allow(unused_mut)
    )]
    let mut replay = crate::prefill::Replay {
        skip,
        copies: Vec::new(),
    };
    // The buffers of the prefix copies close the table.
    #[cfg(all(feature = "prefill-fp16", feature = "speculative"))]
    for (position, handle) in model.prefix.taking() {
        replay.copies.push((
            position,
            Slice {
                buffer: handles.len(),
                byte_offset: 0,
            },
        ));
        handles.to_mut().push(handle);
    }
    #[cfg(feature = "prefill-fp16")]
    let register_full_end = model
        .blocked_prefill
        .as_ref()
        .filter(|p| p.plan.has_wide_hybrid(REGISTER_BLOCK_WIDTH))
        .map_or(0, |_| {
            // Hybrid prefill reserves one ID. A 2,048-row tail of a
            // wider plan must keep the original early block reader.
            origin + tokens.len().saturating_sub(1) / REGISTER_BLOCK_WIDTH * REGISTER_BLOCK_WIDTH
        });
    #[cfg(feature = "prefill-fp16")]
    let single_register = _plain_prefill && head.is_none() && origin == 0 && plain_single(model);
    #[cfg(feature = "prefill-fp16")]
    let single_register_end = match model
        .blocked_prefill
        .as_ref()
        .and_then(|p| p.plan.stretch)
        .filter(|s| s.cut)
    {
        Some(stretch) => {
            if single_register {
                origin + stretch.end
            } else {
                0
            }
        }
        None => single_register_end(register_full_end, model.capacity(), single_register),
    };
    let mut encoder = HybridEncoder {
        profile: mode.map(|mode| Profile {
            mode,
            block: (0, 0),
            label: ((0, 0), Stage::Other),
            used: false,
            started: host_seconds(),
            committed: Vec::new(),
        }),
        queue: &model.queue,
        pending: Some(Pending::begin(&model.queue)?),
        pipelines: &model.pipelines,
        handles: &handles,
        places,
        weight: None,
        dense,
        #[cfg(feature = "prefill-fp16")]
        half_slots,
        #[cfg(feature = "prefill-fp16")]
        shared,
        #[cfg(feature = "prefill-fp16")]
        record: None,
        #[cfg(feature = "prefill-fp16")]
        direct_half_activation: head.is_none()
            && (!cfg!(test) || std::env::var_os("LWIE_TEST_UNFUSED_HALF_ACTIVATE").is_none()),
        #[cfg(feature = "prefill-fp16")]
        full_half_block: false,
        #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
        recurrent_inputs,
        #[cfg(feature = "prefill-fp16")]
        register_full_end,
        #[cfg(feature = "prefill-fp16")]
        single_register_end,
        #[cfg(feature = "prefill-fp16")]
        up_gate: None,
        #[cfg(feature = "prefill-fp16")]
        half_activation_source: None,
        #[cfg(feature = "prefill-fp16")]
        staged_half_input: None,
        #[cfg(feature = "prefill-fp16")]
        gate_half_norm: false,
        #[cfg(feature = "prefill-fp16")]
        share_half_input: false,
        #[cfg(feature = "prefill-fp16")]
        dictionary_rows: model.dictionary_rows.as_mut(),
        #[cfg(feature = "prefill-fp16")]
        prepared_plain_queries,
        #[cfg(feature = "prefill-fp16")]
        attention: model.prefill_attention,
        interleaved_pack: false,
        #[cfg(feature = "prefill-fp16")]
        cut: model
            .blocked_prefill
            .as_ref()
            .is_some_and(|p| p.plan.cuts_weights()),
    };
    let plan = &model
        .blocked_prefill
        .as_ref()
        .ok_or_else(|| io::Error::other("No blocked prefill plan"))?
        .plan;
    #[cfg(feature = "prefill-fp16")]
    let whole = plan
        .stretch
        .is_none_or(|stretch| stretch.end == tokens.len());
    #[cfg(not(feature = "prefill-fp16"))]
    let whole = true;
    let feed = block_feed(head, base);
    let consumed = plan.encode_hybrid(
        &mut encoder,
        &model.bindings,
        origin,
        tokens,
        feed.as_ref(),
        &replay,
    )?;
    if consumed >= tokens.len() {
        return Err(io::Error::other("Empty hybrid prompt"));
    }
    for (offset, &id) in tokens[consumed..].iter().enumerate().filter(|_| whole) {
        let position = origin + consumed + offset;
        feed_before(&mut encoder, &model.bindings, head, base, position, id)?;
        if select && position + 1 == end {
            model
                .dispatch
                .encode_greedy(&mut encoder, &model.bindings, position, id)?;
        } else {
            model
                .dispatch
                .encode_token(&mut encoder, &model.bindings, position, id)?;
        }
        feed_after(&mut encoder, &model.bindings, head, base)?;
    }
    if let Some(profile) = encoder.profile.take() {
        return encoder.finish_profiled(profile);
    }
    encoder
        .pending
        .take()
        .ok_or_else(|| io::Error::other("Missing hybrid command"))?
        .finish()
}

/// One plain greedy step at `position`, profiled as `execute` profiles a
/// prompt (`LWIE_PREFILL_PROFILE`); the arithmetic is the plain step's.
pub(super) fn profile_step(
    model: &NativeModel,
    position: usize,
    token: u32,
    mode: ProfileMode,
) -> io::Result<()> {
    let mut dense = [0f32; 0];
    let mut encoder = HybridEncoder {
        profile: Some(Profile {
            mode,
            block: (0, 0),
            label: ((0, 0), Stage::Other),
            used: false,
            started: host_seconds(),
            committed: Vec::new(),
        }),
        queue: &model.queue,
        pending: Some(Pending::begin(&model.queue)?),
        pipelines: &model.pipelines,
        handles: &model.handles,
        places: Default::default(),
        weight: None,
        dense: &mut dense,
        #[cfg(feature = "prefill-fp16")]
        half_slots: None,
        #[cfg(feature = "prefill-fp16")]
        shared: None,
        #[cfg(feature = "prefill-fp16")]
        record: None,
        #[cfg(feature = "prefill-fp16")]
        direct_half_activation: false,
        #[cfg(feature = "prefill-fp16")]
        full_half_block: false,
        #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
        recurrent_inputs: false,
        #[cfg(feature = "prefill-fp16")]
        register_full_end: 0,
        #[cfg(feature = "prefill-fp16")]
        single_register_end: 0,
        #[cfg(feature = "prefill-fp16")]
        up_gate: None,
        #[cfg(feature = "prefill-fp16")]
        half_activation_source: None,
        #[cfg(feature = "prefill-fp16")]
        staged_half_input: None,
        #[cfg(feature = "prefill-fp16")]
        gate_half_norm: false,
        #[cfg(feature = "prefill-fp16")]
        share_half_input: false,
        #[cfg(feature = "prefill-fp16")]
        dictionary_rows: None,
        #[cfg(feature = "prefill-fp16")]
        prepared_plain_queries: false,
        #[cfg(feature = "prefill-fp16")]
        attention: model.prefill_attention,
        interleaved_pack: false,
        #[cfg(feature = "prefill-fp16")]
        cut: false,
    };
    model
        .dispatch
        .encode_greedy(&mut encoder, &model.bindings, position, token)?;
    let profile = encoder.profile.take().unwrap();
    encoder.finish_profiled(profile)
}

#[cfg(all(test, feature = "prefill-fp16"))]
mod block_attention_tests {
    use super::*;
    use crate::attention_dispatch::PrefillAttention;

    #[test]
    fn dictionary_layout_keeps_first_occurrences_and_bounds() {
        use crate::prefill::HALF_FULL_WIDTH;
        let mut map = DictionaryRows::new();
        let caps = (
            map.by_id.capacity(),
            map.first.capacity(),
            map.inverse.capacity(),
        );
        for unique in [1, 64, 65, 895, 896, 897, HALF_FULL_WIDTH, 65] {
            let ids = std::array::from_fn(|i| (100 + i % unique) as u32);
            assert_eq!(map.prepare(&ids), unique <= 896);
            if unique <= 896 {
                assert_eq!(map.first.len(), unique.div_ceil(64) * 64);
                for (i, &source) in map.first[..unique].iter().enumerate() {
                    assert_eq!(u16::from_le_bytes(source) as usize, i);
                }
                assert!(map.first[unique..].iter().all(|&row| row == [0; 2]));
                for (i, &code) in map.inverse.iter().enumerate() {
                    let source = map.first[u16::from_le_bytes(code) as usize];
                    assert_eq!(ids[u16::from_le_bytes(source) as usize], ids[i]);
                }
            }
            assert_eq!(
                (
                    map.by_id.capacity(),
                    map.first.capacity(),
                    map.inverse.capacity()
                ),
                caps
            );
        }
    }

    #[test]
    fn prefill_dictionary_profile_names_inputs_and_scatter() {
        assert_eq!(
            stage(Kernel::PrefillDictionaryInputs, None).to_string(),
            "dictionary_inputs"
        );
        assert_eq!(
            stage(Kernel::PrefillDictionaryScatter, None).to_string(),
            "dictionary_scatter"
        );
    }

    #[test]
    fn fused_up_has_its_own_profile_stage() {
        let mut words = [0; 20];
        words[..4].copy_from_slice(&12_288_u32.to_le_bytes());
        words[4..8].copy_from_slice(&128_u32.to_le_bytes());
        let mark = stage(Kernel::PrefillHalfUp, Some((4, &words)));
        assert_eq!(mark, Stage::UpActivate(12_288, 4_096));
        assert_eq!(mark.to_string(), "up_activate_12288x4096");
    }

    fn first(position: u32) -> [u8; 4] {
        position.to_le_bytes()
    }

    #[test]
    fn every_per_query_launch_becomes_one_block_launch_of_the_same_cache_precision() {
        let p = first(3000);
        for (kernel, groups, block) in [
            (
                Kernel::PrefillAttention,
                4 * 17,
                Kernel::PrefillAttentionBlock,
            ),
            (
                Kernel::PrefillAttentionHalf,
                4 * 17,
                Kernel::PrefillAttentionBlockHalf,
            ),
            (
                Kernel::PrefillAttentionPair,
                2 * 512,
                Kernel::PrefillAttentionBlock,
            ),
            (
                Kernel::PrefillAttentionPairHalf,
                2 * 1024,
                Kernel::PrefillAttentionBlockHalf,
            ),
        ] {
            let n = groups
                / if matches!(
                    kernel,
                    Kernel::PrefillAttention | Kernel::PrefillAttentionHalf
                ) {
                    4
                } else {
                    2
                };
            let (got, launch, params) =
                block_attention(PrefillAttention::Block, kernel, groups, Some((4, &p))).unwrap();
            assert_eq!(got, block);
            assert_eq!(
                launch,
                4 * n.div_ceil(crate::metal::PREFILL_ATTENTION_BLOCK_ROWS)
            );
            assert_eq!(params[..4], p);
            assert_eq!(u32::from_le_bytes(params[4..].try_into().unwrap()), n);
        }
    }

    #[test]
    fn late_full_fp16_attention_uses_only_the_measured_head_major_route() {
        let route = |position: u32, n: u32, kernel: Kernel, groups_per_position: u32| {
            let at = first(position);
            block_attention(
                PrefillAttention::Block,
                kernel,
                n * groups_per_position,
                Some((4, &at)),
            )
            .unwrap()
        };
        for position in (22528..=47104).step_by(2048) {
            for (kernel, groups) in [
                (Kernel::PrefillAttentionHalf, 4),
                (Kernel::PrefillAttentionPairHalf, 2),
            ] {
                let (block, launch, params) = route(position, 2048, kernel, groups);
                assert_eq!(
                    crate::native_encoder::entry(block),
                    "lwie_prefill_attention_block_half_head_major",
                    "unexpected full-block route at {position}"
                );
                assert_eq!(
                    launch,
                    4 * 2048 / crate::metal::PREFILL_ATTENTION_BLOCK_ROWS
                );
                assert_eq!(params[..4], position.to_le_bytes());
                assert_eq!(params[4..], 2048_u32.to_le_bytes());
            }
        }
        for (start, width) in [(22527, 2048), (47105, 2048), (22528, 2047), (22528, 2049)] {
            assert_eq!(
                route(start, width, Kernel::PrefillAttentionHalf, 4).0,
                Kernel::PrefillAttentionBlockHalf
            );
        }
        assert_eq!(
            route(22528, 2048, Kernel::PrefillAttention, 4).0,
            Kernel::PrefillAttentionBlock
        );
        let at = first(22528);
        assert!(block_attention(
            PrefillAttention::Query,
            Kernel::PrefillAttentionHalf,
            4 * 2048,
            Some((4, &at))
        )
        .is_none());
    }

    #[test]
    fn single_long_fp16_prefill_reuses_verified_register_reader_only_for_full_blocks() {
        use crate::attention_dispatch::PrefillAttention::{Block, Query};
        let width = REGISTER_BLOCK_WIDTH;
        let ordinary = Kernel::PrefillAttentionBlockHalf;
        let registers = Kernel::PrefillAttentionBlockHalfRegisters;
        let end = single_register_end(100_000, 102_400, true);
        assert_eq!(end, 98_304);
        for start in (49_152..98_304).step_by(width) {
            let at = (start as u32).to_le_bytes();
            let (block, groups, params) = block_attention(
                Block,
                Kernel::PrefillAttentionPairHalf,
                2 * width as u32,
                Some((4, &at)),
            )
            .unwrap();
            assert_eq!(block, ordinary);
            assert_eq!(groups, 1024);
            assert_eq!(word(&params, 0), start as u32);
            assert_eq!(word(&params, 1), width as u32);
            assert_eq!(
                register_attention_for_block(block, start, width, end, end, true, true),
                registers
            );
            assert_eq!(
                register_attention_for_block(block, start, width, end, end, false, true),
                ordinary
            );
            assert_eq!(
                register_attention_for_block(block, start, width, end, end, true, false),
                ordinary
            );
            assert_eq!(
                register_attention_for_block(block, start, width, end, 0, true, true),
                ordinary
            );
            assert_eq!(
                register_attention_for_block(
                    block,
                    start,
                    width,
                    end,
                    start + width - 1,
                    true,
                    true
                ),
                ordinary
            );
            assert!(block_attention(
                Query,
                Kernel::PrefillAttentionPairHalf,
                2 * width as u32,
                Some((4, &at))
            )
            .is_none());
            assert!(device_query_block(Block, start as u32, end, true).is_none());
        }
        for start in [49_151, 49_153, 96_257, 98_304, usize::MAX] {
            assert_eq!(
                register_attention_for_block(ordinary, start, width, usize::MAX, end, true, true),
                ordinary
            );
        }
        for actual_width in [31, 32, 1_664, 2_047, 2_049, 4_096, usize::MAX] {
            assert_eq!(
                register_attention_for_block(ordinary, 49_152, actual_width, end, end, true, true),
                ordinary
            );
        }
        assert_eq!(
            register_attention_for_block(
                Kernel::PrefillAttentionBlock,
                49_152,
                width,
                end,
                end,
                true,
                true
            ),
            Kernel::PrefillAttentionBlock
        );
        assert_eq!(
            register_attention_for_block(ordinary, 0, width, end, end, true, true),
            registers
        );
        let head_major = Kernel::PrefillAttentionBlockHalfHeadMajor;
        assert_eq!(
            register_attention_for_block(head_major, 47_104, width, end, 0, true, true),
            registers
        );
        assert_eq!(
            register_attention_for_block(head_major, 47_104, width, end, end, false, true),
            head_major
        );
        assert_eq!(single_register_end(98_304, 98_303, true), 98_303);
        assert_eq!(single_register_end(100_000, 102_400, false), 0);
        let limited = single_register_end(98_304, 51_199, true);
        assert_eq!(
            register_attention_for_block(ordinary, 49_152, width, end, limited, true, true),
            ordinary
        );
        let exact = single_register_end(98_304, 51_200, true);
        assert_eq!(
            register_attention_for_block(ordinary, 49_152, width, end, exact, true, true),
            registers
        );
    }

    #[test]
    fn register_attention_requires_a_verified_layout_and_a_measured_full_block() {
        let head_major = Kernel::PrefillAttentionBlockHalfHeadMajor;
        let registers = Kernel::PrefillAttentionBlockHalfRegisters;
        let width = REGISTER_BLOCK_WIDTH;
        for start in (FIRST_REGISTER_BLOCK..=LAST_REGISTER_BLOCK).step_by(width) {
            assert_eq!(
                register_attention(head_major, start, width, 0, true),
                registers
            );
            assert_eq!(
                register_attention(head_major, start, width, 0, false),
                head_major
            );
            for ordinary in [
                Kernel::PrefillAttentionBlockHalf,
                Kernel::PrefillAttentionBlock,
            ] {
                assert_eq!(
                    register_attention(ordinary, start, width, 0, true),
                    ordinary
                );
            }
        }
        for start in [
            FIRST_REGISTER_BLOCK - 1,
            FIRST_REGISTER_BLOCK + 1,
            LAST_REGISTER_BLOCK + 1,
        ] {
            assert_eq!(
                register_attention(head_major, start, width, 0, true),
                head_major
            );
        }
    }

    #[test]
    fn device_query_attention_requires_the_qualified_window_and_verified_register_reader() {
        use crate::attention_dispatch::PrefillAttention::{Block, Query};
        for first in (2048..=47104).step_by(2048) {
            let (groups, params) = device_query_block(Block, first, 49152, true).unwrap();
            assert_eq!(groups, 1024);
            assert_eq!(word(&params, 0), first);
            assert_eq!(word(&params, 1), 2048);
            assert!(device_query_block(Block, first, 49152, false).is_none());
            assert!(device_query_block(Query, first, 49152, true).is_none());
        }
        for first in [0, 2047, 2049, 22527, 22529, 47105, 49152] {
            assert!(
                device_query_block(Block, first, 52000, true).is_none(),
                "{first}"
            );
        }
        assert!(device_query_block(Block, 2048, 4095, true).is_none());
    }

    #[test]
    fn early_register_attention_requires_the_measured_full_fp16_block() {
        let half = Kernel::PrefillAttentionBlockHalf;
        let width = REGISTER_BLOCK_WIDTH;
        let first = FIRST_EARLY_REGISTER_BLOCK;
        for start in (first..FIRST_REGISTER_BLOCK).step_by(width) {
            let end = start + width;
            assert_eq!(
                register_attention(half, start, width, end, true),
                Kernel::PrefillAttentionBlockHalfRegisters
            );
            assert_eq!(register_attention(half, start, width, end, false), half);
            assert_eq!(register_attention(half, start, width, start, true), half);
            assert_eq!(register_attention(half, start, width - 1, end, true), half);
            assert_eq!(
                register_attention(half, start, width + 1, end + 1, true),
                half
            );
            assert_eq!(
                register_attention(half, start + 1, width, end + 1, true),
                half
            );
            assert_eq!(
                register_attention(Kernel::PrefillAttentionBlock, start, width, end, true),
                Kernel::PrefillAttentionBlock
            );
        }
        if let Some(previous) = first.checked_sub(width) {
            assert_eq!(register_attention(half, previous, width, first, true), half);
        }
        let inline = (first as u32).to_le_bytes();
        assert!(block_attention(
            PrefillAttention::Query,
            Kernel::PrefillAttentionHalf,
            4 * width as u32,
            Some((4, &inline))
        )
        .is_none());
    }

    #[test]
    fn the_choice_and_the_threshold_keep_the_per_query_kernels() {
        let p = first(100);
        assert!(block_attention(
            PrefillAttention::Query,
            Kernel::PrefillAttentionHalf,
            64,
            Some((4, &p))
        )
        .is_none());
        let at = |t: u32| PrefillAttention::Auto(std::num::NonZeroU32::new(t).unwrap());
        // 100 cached keys before a block of 16 positions: its last sees 116.
        assert!(
            block_attention(at(116), Kernel::PrefillAttentionHalf, 64, Some((4, &p))).is_some()
        );
        assert!(
            block_attention(at(117), Kernel::PrefillAttentionHalf, 64, Some((4, &p))).is_none()
        );
        assert!(block_attention(
            PrefillAttention::Block,
            Kernel::PrefillTile,
            64,
            Some((4, &p))
        )
        .is_none());
        assert!(block_attention(
            PrefillAttention::Block,
            Kernel::PrefillAttentionHalf,
            64,
            None
        )
        .is_none());
    }
}
