//! Rust-side Metal encoding sequence for one full-attention mixer.
//!
//! The caller owns resource allocation and tracks command-buffer completion.
//! All buffer ranges must be large enough, and the query, mixed and result
//! ranges must not overlap. The embedding/FFN and residual path are separate.

use std::{io, mem::size_of};
use crate::{
    attention_inputs::{KV_FP16_ENABLED, KvSlot, ROTARY_PAIRS},
    metal::{
        project_q8, Q8Dispatch, ATTENTION_CHUNK, ATTENTION_INPUTS_THREADGROUPS,
        ATTENTION_INPUTS_THREADS_PER_GROUP, ATTENTION_RECORD_FLOATS,
    },
    qwen35::{KV_WIDTH, WIDTH},
};

pub use crate::metal::{Encoder, Kernel, Slice};

/// Select the cache reader independently of the maximum context allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvSharing {
    Off,
    Always,
    Auto(std::num::NonZeroU32),
}

impl KvSharing {
    pub const DEFAULT_THRESHOLD: u32 = 2048;

    pub fn auto() -> Self {
        Self::Auto(std::num::NonZeroU32::new(Self::DEFAULT_THRESHOLD).unwrap())
    }

    fn kernel(self, _tokens: u32) -> Kernel {
        #[cfg(feature = "kv-shared")]
        match self {
            Self::Always => return Kernel::AttentionShared,
            Self::Auto(threshold) if _tokens >= threshold.get() => return Kernel::AttentionShared,
            _ => {}
        }
        Kernel::Attention
    }
}

impl Default for KvSharing {
    fn default() -> Self {
        if cfg!(feature = "kv-shared") { Self::auto() } else { Self::Off }
    }
}

impl std::str::FromStr for KvSharing {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        match value {
            "off" => Ok(Self::Off),
            "always" => Ok(Self::Always),
            "auto" => Ok(Self::auto()),
            _ => value.strip_prefix("auto:").and_then(|n| n.parse().ok()).map(Self::Auto)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
                    "LWIE_KV_SHARING must be off, always, auto, or auto:<positive threshold>")),
        }
    }
}

/// Select the decode attention reader. `Chunked` splits the visible context
/// into chunks of `ATTENTION_CHUNK` positions at fixed absolute boundaries,
/// one threadgroup per chunk and K/V head, then merges the chunks in order.
/// `Legacy` runs the single-pass readers chosen by `KvSharing`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionPath {
    Legacy,
    Chunked,
}

impl Default for AttentionPath {
    fn default() -> Self {
        if cfg!(feature = "attention-chunked") { Self::Chunked } else { Self::Legacy }
    }
}

impl std::str::FromStr for AttentionPath {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        match value {
            "chunked" => Ok(Self::Chunked),
            "legacy" => Ok(Self::Legacy),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "LWIE_ATTENTION must be chunked or legacy")),
        }
    }
}

/// Where the matrix reader (`attention-matrix`) takes over from the chunked
/// reader. The choice is made per query row from the positions that row sees.
/// A launch of one row (a plain step) keeps the chunked reader under `Lanes`,
/// which is as fast there and keeps plain generation bit for bit as it was;
/// a lane of two rows or more is where the matrix reader gains.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixReader {
    Off,
    /// Rows of launches of two rows or more that see at least this many positions.
    Lanes(std::num::NonZeroU32),
    /// Rows that see at least this many positions, in launches of any width.
    From(std::num::NonZeroU32),
}

impl MatrixReader {
    /// Measured crossing: from this table length on the matrix reader is
    /// faster than the chunked one for every lane width from 1 to 8.
    pub const DEFAULT_FROM: u32 = 2048;
    /// The same with a prediction head, where plain steps change reader too: the
    /// shortest timed length at which no width of a pass loses (ATTN-04).
    pub const DRAFTED_FROM: u32 = 3000;

    pub fn auto() -> Self {
        Self::Lanes(std::num::NonZeroU32::new(Self::DEFAULT_FROM).unwrap())
    }

    /// The automatic choice of a session with a prediction head. The position alone
    /// decides, so a token has one reader whether a plain step or a pass computes it.
    pub fn drafted() -> Self {
        Self::From(std::num::NonZeroU32::new(Self::DRAFTED_FROM).unwrap())
    }

    /// Rows of a lane at `start..start + rows` that the chunked reader takes;
    /// the rest go to the matrix reader.
    pub fn chunked_rows(self, start: usize, rows: usize) -> usize {
        match self {
            Self::Off => rows,
            Self::Lanes(_) if rows < 2 => rows,
            Self::Lanes(from) | Self::From(from) => (from.get() as usize).saturating_sub(start + 1).min(rows),
        }
    }
}

impl Default for MatrixReader {
    fn default() -> Self {
        if cfg!(feature = "attention-matrix") && KV_FP16_ENABLED { Self::auto() } else { Self::Off }
    }
}

impl std::str::FromStr for MatrixReader {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        match value {
            "off" => Ok(Self::Off),
            "always" => Ok(Self::From(std::num::NonZeroU32::MIN)),
            "auto" => Ok(Self::auto()),
            _ if value.starts_with("lanes:") => value["lanes:".len()..].parse().ok().map(Self::Lanes)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
                    "LWIE_ATTENTION_MATRIX must be off, always, auto, lanes:<positive table length>, or from:<positive table length>")),
            _ => value.strip_prefix("from:").and_then(|n| n.parse().ok()).map(Self::From)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
                    "LWIE_ATTENTION_MATRIX must be off, always, auto, lanes:<positive table length>, or from:<positive table length>")),
        }
    }
}

/// Spans of the matrix reader covering `tokens` visible positions; span s
/// starts at ATTENTION_SPAN * s.
pub const fn attention_spans(tokens: u32) -> u32 {
    tokens.div_ceil(crate::metal::ATTENTION_SPAN)
}

#[cfg(all(test, feature = "attention-matrix"))]
thread_local! {
    /// Gives narrower launches the kernel of this many positions (issue 63).
    pub(crate) static MATRIX_LEAST_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The matrix reader's kernel for a lane of `rows` positions: 4 query rows
/// per position, padded to 8, 16 or 32.
#[cfg(feature = "attention-matrix")]
pub fn matrix_kernel(rows: usize) -> Kernel {
    #[cfg(test)]
    let rows = rows.max(MATRIX_LEAST_ROWS.get());
    match rows {
        0..=2 => Kernel::AttentionMatrix8,
        3..=4 => Kernel::AttentionMatrix16,
        _ => Kernel::AttentionMatrix32,
    }
}

/// Select the FP16 prefill's attention, by the number of keys the block's
/// last position sees. `Query` runs today's kernels, where each query walks
/// its whole prefix; `Block` computes a block of positions as two matrix
/// products per chunk of keys, with FP16 operands and FP32 accumulation.
/// The strict prefill modes always run `Query`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefillAttention {
    Query,
    Block,
    Auto(std::num::NonZeroU32),
}

impl PrefillAttention {
    /// Keys from which `Auto` takes the block products: one launch of each
    /// costs the same at 64 keys, and the per-query kernels win below.
    pub const DEFAULT_THRESHOLD: u32 = 64;

    pub fn auto() -> Self {
        Self::Auto(std::num::NonZeroU32::new(Self::DEFAULT_THRESHOLD).unwrap())
    }

    /// Whether a block whose last position sees `keys` keys runs the block products.
    pub fn block(self, keys: u32) -> bool {
        match self {
            Self::Query => false,
            Self::Block => true,
            Self::Auto(threshold) => keys >= threshold.get(),
        }
    }
}

impl Default for PrefillAttention {
    fn default() -> Self { Self::auto() }
}

impl std::str::FromStr for PrefillAttention {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        match value {
            "query" => Ok(Self::Query),
            "block" => Ok(Self::Block),
            "auto" => Ok(Self::auto()),
            _ => value.strip_prefix("auto:").and_then(|n| n.parse().ok()).map(Self::Auto)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
                    "LWIE_PREFILL_ATTENTION must be query, block, auto, or auto:<positive key count>")),
        }
    }
}

/// Which kernels the chunked reader runs. Both do the same floating-point
/// operations in the same order, so their outputs are bit-identical; the
/// split kernels read each V row once per threadgroup instead of once per
/// SIMD group and merge the chunks with more threads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChunkedReader {
    /// The split kernels, with packed weights where they take less time (`packed`).
    Auto,
    Serial,
    Split,
    /// The split kernels, with one load for the weights of four heads where
    /// the FP16 cache is read, at every length.
    Packed,
}

/// Most chunks the split merge stages in threadgroup memory; longer
/// contexts merge with the serial kernel (`MERGE_MAX_CHUNKS` in the source).
pub const SPLIT_MERGE_MAX_CHUNKS: u32 = 2048;
/// Threadgroups of the split merge per query head (`MERGE_SPLIT`).
#[cfg(feature = "attention-chunked")]
const SPLIT_MERGE_GROUPS: u32 = 4;

/// The attention readers that a session has in use, for the prices of its passes.
/// `AttentionDispatch::readers` is their one source, so that a price cannot
/// belong to a reader that the session does not run (issue 327).
#[cfg(feature = "speculative")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Readers {
    pub(crate) matrix: MatrixReader,
    pub(crate) chunked: ChunkedReader,
}

impl ChunkedReader {
    /// Positions of a launch's first row from which `Auto` packs the weights. From
    /// here on no width loses, and from 50,000 wide passes gain up to 0.08% (ATTN-05).
    pub const PACKED_FROM: u32 = 10_000;

    /// Whether a launch whose first row sees `tokens` positions packs its weights.
    pub const fn packed(self, tokens: u32) -> bool {
        KV_FP16_ENABLED && match self {
            Self::Auto => tokens >= Self::PACKED_FROM,
            Self::Packed => true,
            Self::Serial | Self::Split => false,
        }
    }

    /// Whether a launch whose last row sees `end` positions runs the split
    /// kernel A, and whether it merges with the split kernel B.
    pub const fn split(self, end: u32) -> (bool, bool) {
        let a = !matches!(self, Self::Serial);
        (a, a && attention_chunks(end) <= SPLIT_MERGE_MAX_CHUNKS)
    }
}

/// Chunks covering `tokens` visible positions; chunk c starts at ATTENTION_CHUNK * c.
pub const fn attention_chunks(tokens: u32) -> u32 {
    tokens.div_ceil(ATTENTION_CHUNK)
}

/// The merge dispatch runs only when the context spans more than one chunk;
/// otherwise the chunk kernel writes the gated output itself.
pub const fn attention_merges(tokens: u32) -> bool {
    attention_chunks(tokens) > 1
}

/// Most query rows one launch of the chunked reader takes.
pub const ATTENTION_MAX_ROWS: usize = 8;

/// Bytes of chunk partials for `rows` query rows at this context capacity:
/// per row, 16 query heads per chunk, one record each.
pub fn attention_partials_bytes(capacity: usize, rows: usize) -> Option<usize> {
    capacity.div_ceil(ATTENTION_CHUNK as usize)
        .checked_mul(16 * ATTENTION_RECORD_FLOATS * size_of::<f32>())?
        .checked_mul(rows)
}

/// One sequence's query rows at positions `start..start + rows`, as
/// `AttentionDispatch::encode_chunked_rows` takes them.
#[cfg(feature = "attention-chunked")]
#[derive(Clone, Copy)]
pub(crate) struct LaneRows<'a> {
    pub work: &'a Workspace,
    pub queries: Slice,
    pub outputs: Slice,
    pub start: usize,
    pub rows: usize,
}

/// Rows that one reader takes in one dispatch. The first sees `tokens` positions and the last `end`.
#[cfg(feature = "attention-chunked")]
#[derive(Clone, Copy)]
struct Launch<'a> {
    matrix: bool,
    work: &'a Workspace,
    queries: Slice,
    outputs: Slice,
    tokens: u32,
    end: u32,
    rows: usize,
}

#[cfg(feature = "attention-chunked")]
impl Launch<'_> {
    /// Whether the last row spans more than one partial.
    fn merges(&self) -> bool {
        if self.matrix { attention_spans(self.end) > 1 } else { attention_merges(self.end) }
    }

    fn params(&self) -> [u8; 8] {
        let mut params = [0; 8];
        params[..4].copy_from_slice(&self.tokens.to_le_bytes());
        params[4..].copy_from_slice(&(self.rows as u32).to_le_bytes());
        params
    }
}

impl Slice {
    fn at(self, bytes: usize) -> io::Result<Self> {
        let byte_offset = self.byte_offset.checked_add(bytes).ok_or_else(invalid_range)?;
        Ok(Self { byte_offset, ..self })
    }
}

fn invalid_range() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "Invalid full-attention buffer range or token position")
}

pub struct Weights {
    pub query_gate: Slice,
    pub key: Slice,
    pub value: Slice,
    pub query_norm: Slice,
    pub key_norm: Slice,
    pub output: Slice,
}

pub struct Workspace {
    pub input: Slice,
    pub query_gate: Slice,
    pub key_cache: Slice,
    pub value_cache: Slice,
    /// Position-major array of 32 packed (cos, sin) pairs per token.
    pub rotation_table: Slice,
    pub mixed: Slice,
    pub output: Slice,
    /// Chunk partials of the chunked reader, `attention_partials_bytes(capacity, rows)`
    /// long for the most rows any launch uses.
    #[cfg(feature = "attention-chunked")]
    pub partials: Slice,
}

/// Two one-token lanes can share the split reader's dispatch in this range.
/// Longer contexts retain separate launches and the existing reader routing.
#[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
const SHORT_PAIR_FIRST_TOKEN: usize = 64;
#[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
const SHORT_PAIR_LAST_TOKEN: usize = 384;

#[cfg(all(test, feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
thread_local! {
    pub(crate) static SHORT_PAIR_TEST: std::cell::Cell<(bool, usize)> = const { std::cell::Cell::new((true, 0)) };
}

#[derive(Clone)]
pub struct AttentionDispatch {
    query: Q8Dispatch,
    kv: Q8Dispatch,
    output: Q8Dispatch,
    capacity: usize,
    epsilon_bytes: [u8; 4],
    kv_sharing: KvSharing,
    path: AttentionPath,
    #[cfg_attr(not(feature = "attention-chunked"), allow(dead_code))]
    reader: ChunkedReader,
    matrix: MatrixReader,
}

impl AttentionDispatch {
    pub fn new(capacity: usize, epsilon: f32) -> io::Result<Self> {
        if capacity == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(invalid_range());
        }
        KvSlot::new(capacity - 1, capacity).ok_or_else(invalid_range)?;
        Ok(Self {
            query: Q8Dispatch::new(2 * WIDTH as usize, WIDTH as usize)?,
            kv: Q8Dispatch::new(KV_WIDTH as usize, WIDTH as usize)?,
            output: Q8Dispatch::new(WIDTH as usize, WIDTH as usize)?,
            capacity,
            epsilon_bytes: epsilon.to_le_bytes(),
            kv_sharing: KvSharing::default(),
            path: AttentionPath::default(),
            reader: ChunkedReader::Auto,
            matrix: MatrixReader::default(),
        })
    }

    pub(crate) fn set_chunked_reader(&mut self, reader: ChunkedReader) {
        self.reader = reader;
    }

    pub(crate) fn set_kv_sharing(&mut self, policy: KvSharing) -> io::Result<()> {
        if !cfg!(feature = "kv-shared") && policy != KvSharing::Off {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "Shared attention requires the kv-shared Cargo feature"));
        }
        self.kv_sharing = policy;
        Ok(())
    }

    pub fn set_attention_path(&mut self, path: AttentionPath) -> io::Result<()> {
        if !cfg!(feature = "attention-chunked") && path == AttentionPath::Chunked {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "Chunked attention requires the attention-chunked Cargo feature"));
        }
        self.path = path;
        Ok(())
    }

    /// Whether `rows` rows from `start` in one pass read attention with the
    /// chunked arithmetic, and so do the same positions in plain steps.
    #[cfg(feature = "speculative")]
    pub(crate) fn plain_rows(&self, start: usize, rows: usize) -> bool {
        cfg!(feature = "attention-chunked") && self.path == AttentionPath::Chunked
            && self.matrix.chunked_rows(start, rows) == rows
            && (start..start + rows).all(|at| self.matrix.chunked_rows(at, 1) == 1)
    }

    /// The dispatch with which one pass over `rows` rows from `start` reads
    /// attention as plain steps do, or `None` if there is none. The matrix
    /// reader gives a row the same bits at every width, so the choice of each
    /// row must agree and nothing else.
    #[cfg(all(feature = "speculative", feature = "prefill-fp16"))]
    pub(crate) fn as_plain_steps(&self, start: usize, rows: usize) -> Option<Self> {
        if !cfg!(feature = "attention-chunked") || self.path != AttentionPath::Chunked { return None; }
        let chunked = |row: usize| self.matrix.chunked_rows(start + row, 1) == 1;
        // A pass splits a lane in parts, and each reads its first rows with the chunked reader.
        let agrees = (0..rows).step_by(ATTENTION_MAX_ROWS).all(|part| {
            let width = ATTENTION_MAX_ROWS.min(rows - part);
            let first = self.matrix.chunked_rows(start + part, width);
            (0..width).all(|row| chunked(part + row) == (row < first))
        });
        if agrees { return Some(self.clone()); }
        (0..rows).all(chunked).then(|| Self { matrix: MatrixReader::Off, ..self.clone() })
    }

    #[cfg(feature = "speculative")]
    pub(crate) fn readers(&self) -> Readers { Readers { matrix: self.matrix, chunked: self.reader } }

    #[cfg(feature = "speculative")]
    pub(crate) fn path(&self) -> AttentionPath { self.path }

    /// Choose where the matrix reader replaces the chunked one, for
    /// subsequent launches. Anything but `Off` needs the attention-matrix
    /// feature and the FP16 cache.
    pub fn set_matrix_reader(&mut self, policy: MatrixReader) -> io::Result<()> {
        if policy != MatrixReader::Off && !(cfg!(feature = "attention-matrix") && KV_FP16_ENABLED) {
            return Err(io::Error::new(io::ErrorKind::Unsupported,
                "The matrix attention reader requires the attention-matrix Cargo feature and the FP16 cache"));
        }
        self.matrix = policy;
        Ok(())
    }

    /// Enqueue one token without waits or readback. The input is already
    /// normalized. The caller must enqueue positions in order and reset or
    /// discard the session if submission fails after a partial encode.
    pub fn encode(
        &self, encoder: &mut impl Encoder, weights: &Weights, work: &Workspace, position: usize,
    ) -> io::Result<()> {
        let slot = KvSlot::new(position, self.capacity).ok_or_else(invalid_range)?;
        let key = work.key_cache.at(slot.byte_offset)?;
        let value = work.value_cache.at(slot.byte_offset)?;
        project_q8(encoder, &self.query, weights.query_gate, work.input, work.query_gate)?;
        // Half slots cannot be destinations of the FP32 matvec. Stage
        // K and V in the existing output and mixed ranges before they
        // take their normal roles in the same attention schedule.
        let (key_projection, value_projection) = if KV_FP16_ENABLED {
            (work.output, work.mixed)
        } else {
            (key, value)
        };
        project_q8(encoder, &self.kv, weights.key, work.input, key_projection)?;
        project_q8(encoder, &self.kv, weights.value, work.input, value_projection)?;
        encoder.buffer_barrier()?;
        self.mix_projected(encoder, weights, work, position)?;
        project_q8(encoder, &self.output, weights.output, work.mixed, work.output)?;
        encoder.buffer_barrier()
    }
    /// Q/G, K and V are already projected. Normalize the current Q/K and
    /// read exactly the causal prefix, even if later slots are populated.
    pub(crate) fn mix_projected(
        &self, encoder: &mut impl Encoder, weights: &Weights, work: &Workspace, position: usize,
    ) -> io::Result<()> {
        let slot = KvSlot::new(position, self.capacity).ok_or_else(invalid_range)?;
        let key = work.key_cache.at(slot.byte_offset)?;
        let row_bytes = ROTARY_PAIRS * 2 * size_of::<f32>();
        let rotation = work.rotation_table.at(position.checked_mul(row_bytes).ok_or_else(invalid_range)?)?;
        let prefix = slot.prefix_tokens.to_le_bytes();
        let key_projection = if KV_FP16_ENABLED { work.output } else { key };
        encoder.dispatch(
            Kernel::PrepareHeads, ATTENTION_INPUTS_THREADGROUPS, ATTENTION_INPUTS_THREADS_PER_GROUP,
            &[work.query_gate, key_projection, weights.query_norm, weights.key_norm, rotation],
            Some((5, &self.epsilon_bytes)),
        )?;
        encoder.buffer_barrier()?;
        #[allow(unused_mut)]
        let mut kernel = self.kv_sharing.kernel(slot.prefix_tokens);
        #[cfg(feature = "kv-fp16")]
        if KV_FP16_ENABLED {
            let value = work.value_cache.at(slot.byte_offset)?;
            encoder.dispatch(Kernel::PackKvF16, 2, 128, &[work.output, work.mixed, key, value], None)?;
            encoder.buffer_barrier()?;
            kernel = if kernel == Kernel::Attention { Kernel::AttentionF16 } else { Kernel::AttentionSharedF16 };
        }
        #[cfg(feature = "attention-chunked")]
        if self.path == AttentionPath::Chunked {
            return self.encode_chunked_rows(encoder, work, work.query_gate, work.mixed, position, 1);
        }
        encoder.dispatch(
            kernel, 4, 128, &[work.query_gate, work.key_cache, work.value_cache, work.mixed],
            Some((4, &prefix)),
        )?;
        encoder.buffer_barrier()
    }

    /// Encode one layer's chunked attention for `rows` query rows at the
    /// consecutive positions `start, ..., start + rows - 1`, in one dispatch of
    /// kernel A and, when the last row spans more than one chunk, one of kernel
    /// B. Plain generation calls it with one row.
    ///
    /// The caller provides, before this call and behind a buffer barrier:
    /// - `queries`: `rows` rows of 8,192 FP32 values, row r at byte offset
    ///   r * 32,768. In each row, query head h holds its 256 query values,
    ///   already RMS-normalized and rotated, at h * 512, followed by its 256
    ///   gate values. This is the blocked prefill's `qkv` plane after
    ///   `PrefillPrepare`.
    /// - The K and V of every position `0 ..= start + rows - 1` in
    ///   `work.key_cache` and `work.value_cache` at their causal slots, K
    ///   normalized and rotated, both in the cache precision (FP16 when
    ///   `KV_FP16_ENABLED`, so after `PackKvF16`). The block's own positions
    ///   must be written too, as the blocked prefill does before its attention.
    ///   Slots after `start + rows - 1` are never read.
    /// - `work.partials` at least `attention_partials_bytes(capacity, rows)`
    ///   long; the decode workspace sizes it for `ATTENTION_MAX_ROWS` rows when
    ///   built with `speculative`, otherwise for one.
    ///
    /// It writes `outputs`: `rows` rows of 4,096 FP32 values, row r at byte
    /// offset r * 16,384, head h at h * 256, each the gated attention output of
    /// position start + r over positions 0 ..= start + r. This is the blocked
    /// prefill's `mixed` plane. Each row is bit-identical to a one-row call at
    /// its position over the same cache. A trailing buffer barrier is encoded.
    /// Queries and outputs must not overlap the partials or each other.
    ///
    /// With `attention-matrix`, the rows that `MatrixReader` assigns to the
    /// matrix reader (those that see at least its threshold of positions) are
    /// launched there, the others on the chunked reader, one launch each.
    #[cfg(feature = "attention-chunked")]
    pub fn encode_chunked_rows(
        &self, encoder: &mut impl Encoder, work: &Workspace, queries: Slice, outputs: Slice,
        start: usize, rows: usize,
    ) -> io::Result<()> {
        if rows == 0 || rows > ATTENTION_MAX_ROWS {
            return Err(invalid_range());
        }
        start.checked_add(rows).filter(|&end| end <= self.capacity).ok_or_else(invalid_range)?;
        for launch in self.launches(&LaneRows { work, queries, outputs, start, rows })?.into_iter().flatten() {
            self.encode_reads(encoder, &launch, work.partials)?;
            if launch.merges() {
                encoder.buffer_barrier()?;
                self.encode_merge(encoder, &launch, work.partials)?;
            }
            encoder.buffer_barrier()?;
        }
        Ok(())
    }

    /// `encode_chunked_rows` for the rows of several sequences, any number each.
    /// As many as the partials hold read their caches with no barrier between
    /// them, so that a concurrent encoder runs them together, and then merge.
    #[cfg(all(feature = "attention-chunked", feature = "speculative"))]
    pub(crate) fn encode_lane_rows(&self, encoder: &mut impl Encoder, lanes: &[LaneRows<'_>]) -> io::Result<()> {
        let mut waiting: Vec<Launch<'_>> = Vec::new();
        for lane in lanes {
            for row in (0..lane.rows).step_by(ATTENTION_MAX_ROWS) {
                let part = LaneRows { queries: lane.queries.at(row * 8192 * 4)?, outputs: lane.outputs.at(row * 4096 * 4)?,
                    start: lane.start + row, rows: (lane.rows - row).min(ATTENTION_MAX_ROWS), ..*lane };
                part.start.checked_add(part.rows).filter(|&end| end <= self.capacity).ok_or_else(invalid_range)?;
                for launch in self.launches(&part)?.into_iter().flatten() {
                    if waiting.iter().map(|l| l.rows).sum::<usize>() + launch.rows > crate::decode_workspace::PARTIAL_ROWS {
                        self.encode_together(encoder, &waiting)?;
                        waiting.clear();
                    }
                    waiting.push(launch);
                }
            }
        }
        self.encode_together(encoder, &waiting)
    }

    /// Launches whose rows fit the partials together, each with its own share of them.
    #[cfg(all(feature = "attention-chunked", feature = "speculative"))]
    fn encode_together(&self, encoder: &mut impl Encoder, launches: &[Launch<'_>]) -> io::Result<()> {
        if launches.is_empty() { return Ok(()); }
        let mut shares = Vec::with_capacity(launches.len());
        let mut rows = 0;
        for launch in launches {
            shares.push(launch.work.partials.at(attention_partials_bytes(self.capacity, rows).ok_or_else(invalid_range)?)?);
            rows += launch.rows;
        }
        for (launch, &partials) in launches.iter().zip(&shares) { self.encode_reads(encoder, launch, partials)?; }
        encoder.buffer_barrier()?;
        if launches.iter().any(Launch::merges) {
            for (launch, &partials) in launches.iter().zip(&shares).filter(|(l, _)| l.merges()) {
                self.encode_merge(encoder, launch, partials)?;
            }
            encoder.buffer_barrier()?;
        }
        Ok(())
    }

    /// The launches of a lane's rows: those of the chunked reader, then those of the matrix reader.
    #[cfg(feature = "attention-chunked")]
    fn launches<'a>(&self, lane: &LaneRows<'a>) -> io::Result<[Option<Launch<'a>>; 2]> {
        let chunked = self.matrix.chunked_rows(lane.start, lane.rows);
        let part = |matrix, from: usize, rows| -> io::Result<Option<Launch<'a>>> {
            if rows == 0 { return Ok(None); }
            Ok(Some(Launch { matrix, work: lane.work, queries: lane.queries.at(from * 8192 * 4)?,
                outputs: lane.outputs.at(from * 4096 * 4)?, tokens: u32::try_from(lane.start + from + 1).map_err(|_| invalid_range())?,
                end: u32::try_from(lane.start + from + rows).map_err(|_| invalid_range())?, rows }))
        };
        Ok([part(false, 0, chunked)?, part(true, chunked, lane.rows - chunked)?])
    }

    /// Kernel A of a launch, with the preconditions of `encode_chunked_rows`: every
    /// chunk or span of the last row's table and every K/V head.
    #[cfg(feature = "attention-chunked")]
    fn encode_reads(&self, encoder: &mut impl Encoder, launch: &Launch<'_>, partials: Slice) -> io::Result<()> {
        let Launch { work, queries, outputs, end, rows, .. } = *launch;
        let (kernel, groups) = if launch.matrix {
            #[cfg(feature = "attention-matrix")]
            { (matrix_kernel(rows), attention_spans(end) * 4) }
            #[cfg(not(feature = "attention-matrix"))]
            unreachable!("MatrixReader is Off without attention-matrix")
        } else {
            let kernel = match (self.reader.split(end).0, KV_FP16_ENABLED) {
                (false, false) => Kernel::AttentionChunks,
                (false, true) => Kernel::AttentionChunksF16,
                (true, false) => Kernel::AttentionChunksSplit,
                (true, true) => Kernel::AttentionChunksSplitF16,
            };
            #[cfg(feature = "kv-fp16")]
            let kernel = if self.reader.packed(launch.tokens) { Kernel::AttentionChunksSplitF16Packed } else { kernel };
            (kernel, rows as u32 * attention_chunks(end) * 4)
        };
        encoder.dispatch(kernel, groups, 128, &[queries, work.key_cache, work.value_cache, outputs, partials],
            Some((5, &launch.params())))
    }

    /// Kernel B of a launch that `merges`, behind a barrier after its reads.
    #[cfg(feature = "attention-chunked")]
    fn encode_merge(&self, encoder: &mut impl Encoder, launch: &Launch<'_>, partials: Slice) -> io::Result<()> {
        let rows = launch.rows as u32;
        let (kernel, groups) = if launch.matrix {
            #[cfg(feature = "attention-matrix")]
            { (Kernel::AttentionMatrixMerge, rows * 16) }
            #[cfg(not(feature = "attention-matrix"))]
            unreachable!("MatrixReader is Off without attention-matrix")
        } else if self.reader.split(launch.end).1 {
            (Kernel::AttentionMergeSplit, rows * 16 * SPLIT_MERGE_GROUPS)
        } else {
            (Kernel::AttentionMerge, rows * 16)
        };
        encoder.dispatch(kernel, groups, 64, &[launch.queries, partials, launch.outputs], Some((3, &launch.params())))
    }

    /// Identify the ordinary split-reader shapes whose short paired launch saves time.
    #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
    pub(crate) fn short_pair_lengths(&self, starts: [usize; 2]) -> Option<[u32; 2]> {
        if !KV_FP16_ENABLED || self.path != AttentionPath::Chunked || self.reader == ChunkedReader::Serial {
            return None;
        }
        let positions = SHORT_PAIR_FIRST_TOKEN - 1..SHORT_PAIR_LAST_TOKEN.min(self.capacity);
        if !starts.into_iter().all(|start| positions.contains(&start) && self.matrix.chunked_rows(start, 1) == 1) {
            return None;
        }
        #[cfg(test)]
        if !SHORT_PAIR_TEST.get().0 { return None; }
        Some(starts.map(|start| start as u32 + 1))
    }

    /// Encode two adjacent one-token columns in the existing partial region.
    /// The caller obtained the lengths from short_pair_lengths and owns
    /// adjacent query (8192-float) and result (4096-float) rows.
    #[cfg(all(feature = "sequences", feature = "attention-chunked", feature = "kv-fp16"))]
    pub(crate) fn encode_short_pair(
        encoder: &mut impl Encoder, work: [&Workspace; 2], query: Slice, output: Slice, lengths: [u32; 2],
    ) -> io::Result<()> {
        debug_assert!(crate::decode_workspace::PARTIAL_ROWS >= 2);
        debug_assert_eq!(work[0].partials, work[1].partials);
        let chunks = lengths.map(attention_chunks);
        let mut params = [0; 16];
        for (row, len) in lengths.into_iter().enumerate() {
            params[row * 8..row * 8 + 4].copy_from_slice(&len.to_le_bytes());
            params[row * 8 + 4..row * 8 + 8].copy_from_slice(&1u32.to_le_bytes());
        }
        let partials = work[0].partials;
        encoder.dispatch(
            Kernel::AttentionChunksSplitF16Pair, (chunks[0] + chunks[1]) * 4, 128,
            &[query, work[0].key_cache, work[0].value_cache, work[1].key_cache, work[1].value_cache, output, partials],
            Some((7, &params)),
        )?;
        if chunks.iter().any(|&count| count > 1) {
            encoder.buffer_barrier()?;
            encoder.dispatch(Kernel::AttentionMergeSplitPair, 2 * 16 * SPLIT_MERGE_GROUPS, 64,
                &[query, partials, output], Some((3, &params)))?;
        }
        encoder.buffer_barrier()?;
        #[cfg(test)]
        SHORT_PAIR_TEST.with(|value| {
            let (enabled, count) = value.get();
            value.set((enabled, count + 1));
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse_and_reject_invalid_thresholds() {
        assert_eq!("auto".parse::<KvSharing>().unwrap(), KvSharing::auto());
        assert_eq!("always".parse::<KvSharing>().unwrap(), KvSharing::Always);
        assert_eq!("off".parse::<KvSharing>().unwrap(), KvSharing::Off);
        for bad in ["auto:0", "auto:", "auto:-1", "auto:4294967296", "fast"] {
            assert!(bad.parse::<KvSharing>().is_err(), "{bad}");
        }
    }

    #[test]
    fn the_split_reader_runs_where_chosen_and_merges_only_what_it_can_stage() {
        let c = ATTENTION_CHUNK;
        assert_eq!(ChunkedReader::Serial.split(50_000), (false, false));
        assert_eq!(ChunkedReader::Split.split(1), (true, true));
        assert_eq!(ChunkedReader::Split.split(SPLIT_MERGE_MAX_CHUNKS * c), (true, true));
        // Past what its merge stages, kernel A' still runs; the serial merge reads the same records.
        assert_eq!(ChunkedReader::Split.split(SPLIT_MERGE_MAX_CHUNKS * c + 1), (true, false));
        assert_eq!(ChunkedReader::Auto.split(3_000), (true, true));
    }

    #[cfg(all(feature = "attention-chunked", feature = "kv-fp16"))]
    #[test]
    fn packed_weights_change_only_the_kernel_of_the_reads_and_start_at_their_length() {
        #[derive(Default)]
        struct Log(Vec<(Kernel, u32, Vec<Slice>)>);
        impl Encoder for Log {
            fn dispatch(&mut self, kernel: Kernel, groups: u32, _: u32, bindings: &[Slice], _: Option<(usize, &[u8])>) -> io::Result<()> {
                self.0.push((kernel, groups, bindings.to_vec()));
                Ok(())
            }
            fn buffer_barrier(&mut self) -> io::Result<()> { Ok(()) }
        }
        let at = |buffer| Slice { buffer, byte_offset: 0 };
        let work = Workspace { input: at(0), query_gate: at(1), key_cache: at(2), value_cache: at(3), rotation_table: at(4),
            mixed: at(5), output: at(6), partials: at(7) };
        let mut plan = AttentionDispatch::new(200_008, 1e-6).unwrap();
        plan.set_matrix_reader(MatrixReader::Off).unwrap();
        // One chunk, several, and more than the split merge takes.
        for start in [0, 100_000, 200_000] {
            for rows in [1, 5, 8] {
                let [split, mut packed] = [ChunkedReader::Split, ChunkedReader::Packed].map(|reader| {
                    plan.set_chunked_reader(reader);
                    let mut log = Log::default();
                    plan.encode_chunked_rows(&mut log, &work, at(8), at(9), start, rows).unwrap();
                    log.0
                });
                assert_eq!((split[0].0, packed[0].0), (Kernel::AttentionChunksSplitF16, Kernel::AttentionChunksSplitF16Packed));
                packed[0].0 = Kernel::AttentionChunksSplitF16;
                assert_eq!(packed, split, "{start} {rows}");
            }
        }
        plan.set_chunked_reader(ChunkedReader::Auto);
        // The first row sees one position more than its start.
        for (start, kernel) in [(0, Kernel::AttentionChunksSplitF16), (9_998, Kernel::AttentionChunksSplitF16),
            (9_999, Kernel::AttentionChunksSplitF16Packed), (100_000, Kernel::AttentionChunksSplitF16Packed)] {
            for rows in [1, 8] {
                let mut log = Log::default();
                plan.encode_chunked_rows(&mut log, &work, at(8), at(9), start, rows).unwrap();
                assert_eq!(log.0[0].0, kernel, "{start} {rows}");
            }
        }
    }

    #[test]
    fn chunks_start_at_fixed_positions_and_merge_only_past_one_chunk() {
        let c = ATTENTION_CHUNK;
        for (tokens, chunks) in [(1, 1), (c - 1, 1), (c, 1), (c + 1, 2), (2 * c, 2), (2 * c + 1, 3), (3000, 3000_u32.div_ceil(c))] {
            assert_eq!(attention_chunks(tokens), chunks, "{tokens}");
            assert_eq!(attention_merges(tokens), chunks > 1, "{tokens}");
        }
        assert!(!attention_merges(c) && attention_merges(c + 1));
    }

    #[test]
    fn partials_hold_one_record_per_head_and_chunk_of_the_capacity() {
        let record = ATTENTION_RECORD_FLOATS * 4;
        assert_eq!(ATTENTION_RECORD_FLOATS % 4, 0, "records stay float4-aligned");
        let c = ATTENTION_CHUNK as usize;
        assert_eq!(attention_partials_bytes(1, 1), Some(16 * record));
        assert_eq!(attention_partials_bytes(c, 1), Some(16 * record));
        assert_eq!(attention_partials_bytes(c + 1, 1), Some(32 * record));
        assert_eq!(attention_partials_bytes(3099, 1), Some(3099_usize.div_ceil(c) * 16 * record));
        for rows in [2, 4, ATTENTION_MAX_ROWS] {
            assert_eq!(attention_partials_bytes(3099, rows), Some(rows * 3099_usize.div_ceil(c) * 16 * record));
        }
        assert_eq!(attention_partials_bytes(usize::MAX, 1), None);
        assert_eq!(attention_partials_bytes(1 << 40, usize::MAX), None);
    }

    #[test]
    fn paths_parse_and_default_to_the_built_feature() {
        assert_eq!("chunked".parse::<AttentionPath>().unwrap(), AttentionPath::Chunked);
        assert_eq!("legacy".parse::<AttentionPath>().unwrap(), AttentionPath::Legacy);
        assert!("auto".parse::<AttentionPath>().is_err());
        let expected = if cfg!(feature = "attention-chunked") { AttentionPath::Chunked } else { AttentionPath::Legacy };
        assert_eq!(AttentionPath::default(), expected);
        let mut plan = AttentionDispatch::new(8, 1e-6).unwrap();
        assert_eq!(plan.set_attention_path(AttentionPath::Chunked).is_ok(), cfg!(feature = "attention-chunked"));
        assert!(plan.set_attention_path(AttentionPath::Legacy).is_ok());
    }

    #[cfg(feature = "kv-shared")]
    #[cfg(all(feature = "speculative", feature = "prefill-fp16", feature = "attention-matrix"))]
    #[test]
    fn a_pass_at_the_end_of_a_prompt_takes_the_reader_of_plain_steps() {
        let mut plan = AttentionDispatch::new(8192, 1e-6).unwrap();
        plan.set_attention_path(AttentionPath::Chunked).unwrap();
        let matrix = |plan: &AttentionDispatch, start, rows| plan.as_plain_steps(start, rows).unwrap().matrix;
        // Plain steps without a head never take the matrix reader, and lanes do.
        plan.set_matrix_reader(MatrixReader::auto()).unwrap();
        assert_eq!(matrix(&plan, 100, 16), MatrixReader::auto());
        for start in [2040, 2047, 5000] { assert_eq!(matrix(&plan, start, 16), MatrixReader::Off); }
        // With one, the position alone decides.
        plan.set_matrix_reader(MatrixReader::drafted()).unwrap();
        for start in [100, 2990, 5000] { assert_eq!(matrix(&plan, start, 16), MatrixReader::drafted()); }
        plan.set_attention_path(AttentionPath::Legacy).unwrap();
        assert!(plan.as_plain_steps(100, 2).is_none());
    }

    #[test]
    fn modes_use_the_visible_prefix_including_the_current_token() {
        let auto=KvSharing::auto();
        assert_eq!(auto.kernel(2047), Kernel::Attention);
        assert_eq!(auto.kernel(2048), Kernel::AttentionShared);
        let custom="auto:1900".parse::<KvSharing>().unwrap();
        assert_eq!(custom.kernel(1899), Kernel::Attention);
        assert_eq!(custom.kernel(1900), Kernel::AttentionShared);
        assert_eq!(KvSharing::Always.kernel(1), Kernel::AttentionShared);
        assert_eq!(KvSharing::Off.kernel(u32::MAX), Kernel::Attention);
    }
}
