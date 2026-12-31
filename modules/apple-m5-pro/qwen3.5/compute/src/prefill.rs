//! Layer-major processing of known prompt positions. Never selects a token;
//! the ordinary decode path handles the real last input position and output.
use std::io;

use crate::{
    attention_inputs::{KV_FP16_ENABLED, KV_SLOT_BYTES, KvSlot, ROTARY_PAIRS},
    embedding,
    embedding_table::EmbeddingTable,
    metal::{Encoder, Kernel, Slice},
    model_bindings::{Bindings, BoundMixer},
    qwen35::{FFN, KV_WIDTH, RECURRENT_QKV, RECURRENT_RANK, WIDTH},
    residual_rms,
};

const HIDDEN: usize = WIDTH as usize;
const INTERMEDIATE: usize = FFN as usize;
const KEY_VALUE: usize = KV_WIDTH as usize;
const QKV: usize = RECURRENT_QKV as usize;
const RANK: usize = RECURRENT_RANK as usize;
const CHUNK_WIDTHS: [usize; 2] = [512, 4];
const TILE: usize = 32;
const MIN_PADDED_TAIL: usize = 16;
pub(crate) const MIN_PROMPT: usize = MIN_PADDED_TAIL + 1;

#[cfg(test)]
fn legacy_tail() -> bool { std::env::var_os("LWIE_TEST_LEGACY_PREFILL_TAIL").is_some() }
#[cfg(not(test))]
fn legacy_tail() -> bool { false }

/// Measure embeddings with the blocks of a generation prompt.
#[cfg(test)]
pub(crate) fn split_tail() -> bool { legacy_tail() || std::env::var_os("LWIE_TEST_SPLIT_PREFILL_TAIL").is_some() }
#[cfg(not(test))]
fn split_tail() -> bool { false }

pub(crate) fn min_prompt() -> usize {
    if legacy_tail() { TILE + 1 } else { MIN_PROMPT }
}
#[cfg(feature="prefill-hybrid")]
const HYBRID_FULL_WIDTH: usize = 1024;
#[cfg(feature="prefill-hybrid")]
pub(crate) const MIN_WIDE_HYBRID_PROMPT: usize = HYBRID_FULL_WIDTH + 1;
/// Wide block of the FP16 route for prompts that fill at least one: the
/// FP16 copy of the weights is staged once per block, so a block twice as
/// wide pays it half as often per position. It adds 144 MiB of block workspace.
#[cfg(feature="prefill-hybrid")]
pub(crate) const HALF_FULL_WIDTH: usize = 2048;
#[cfg(feature = "prefill-fp16")]
pub(crate) fn device_query_capacity(capacity: usize) -> bool {
    // At least one earlier block, one eligible block, and the final token.
    capacity > 2 * HALF_FULL_WIDTH
}

#[cfg(feature = "prefill-fp16")]
pub(crate) const DICTIONARY_MAX_POSITIONS: usize = 896;

/// Automatic wide block width for the selected prompt and arithmetic.
#[cfg(feature="prefill-hybrid")]
pub(crate) fn auto_width(prompt:usize,half:bool)->usize {
    if half && prompt>HALF_FULL_WIDTH {HALF_FULL_WIDTH} else {HYBRID_FULL_WIDTH}
}

/// Blocks that share one expansion of the weights. The scratch of eight takes
/// 805 MB. The peak above llama.cpp stays under 1 GB with it only for long
/// prompts, where the K/V cache of llama.cpp has grown.
#[cfg(feature = "prefill-fp16")]
///
/// `tight` is a session that also holds a prediction head and three prefix
/// copies, 158 MB more. Fewer blocks then keep it under that limit: three
/// instead of four until the cache of llama.cpp has grown, six instead of
/// eight for long prompts. Up to 7,168 tokens the fourth block is at most half
/// full, so four fit.
pub(crate) fn auto_shared_blocks(prompt: usize, tight: bool) -> usize {
    match prompt {
        90_000.. => if tight { 6 } else { 8 },
        7_169..=32_000 if tight => 3,
        _ => 4,
    }
}

/// Prompt lengths at which eight blocks were timed against the count above and won,
/// by 1.1% at the first and 0.5% at the last (issue 264).
#[cfg(feature = "prefill-fp16")]
const EIGHT_BLOCKS: std::ops::RangeInclusive<usize> = 10_000..=50_000;

/// More blocks than `auto_shared_blocks` selects, for a session that is not `tight`.
/// They take up to 256 MiB more where the caches have no room for them, so the
/// caller goes back to the count above when they do not fit.
#[cfg(feature = "prefill-fp16")]
pub(crate) fn more_shared_blocks(prompt: usize, tight: bool) -> Option<usize> {
    (!tight && EIGHT_BLOCKS.contains(&prompt)).then_some(8)
}

#[cfg(feature = "prefill-fp16")]
pub(crate) const FULL_RECURRENT_QKV_BYTES: usize = QKV * HALF_FULL_WIDTH * size_of::<f32>();

/// What a block hands the model's MTP head: its weights and cache, as
/// slices of the encoder's buffer table. A block given one completes its
/// last layer, so that every position's final normalized hidden state
/// exists, then catches the head's cache up on the block's positions in one
/// batch: the head's input stage, its K and V projections, and its key
/// normalization and rotation, as the head's own catch-up does for one
/// position (`native_model::mtp`).
#[cfg(feature = "mtp")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeadFeed {
    pub enorm: Slice,
    pub hnorm: Slice,
    pub eh_proj: Slice,
    pub attn_norm: Slice,
    pub key: Slice,
    pub value: Slice,
    pub query_norm: Slice,
    pub key_norm: Slice,
    pub key_cache: Slice,
    pub value_cache: Slice,
    /// The trunk's final normalized hidden state of the position before the
    /// block, which the block's first position reads; the block leaves its
    /// own last one here.
    pub pending: Slice,
    /// The head's cache slot of absolute position p is `p - origin`.
    pub origin: usize,
    pub capacity: usize,
}

#[cfg(all(test, feature = "mtp"))]
thread_local! {
    /// The (first position, count) of every catch-up handed to a head, in
    /// encoding order: blocks here, serial steps in `native_model`.
    pub(crate) static FED: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Where blocks keep the final normalized hidden state of every position that they hand to a head.
    pub(crate) static KEPT_ROWS: std::cell::Cell<Option<Slice>> = const { std::cell::Cell::new(None) };
}

/// Without the `mtp` feature no block feeds a head: the type has no value,
/// so every test of one folds away.
#[cfg(not(feature = "mtp"))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum HeadFeed {}

#[derive(Clone, Copy)]
enum WeightLayout {
    RowBlocks = 0,
    SplitRows = 1,
    DownTiles = 2,
}

#[derive(Clone, Copy)]
struct Plane {
    slice: Slice,
    stride: usize,
}

impl Plane {
    fn at(self, position: usize) -> Slice {
        Slice {
            byte_offset: self.slice.byte_offset + position * self.stride * 4,
            ..self.slice
        }
    }
}

pub(crate) trait PrefillEncoder: Encoder {
    #[cfg(feature = "prefill-hybrid")]
    fn use_half_ffn(&self, _positions: u32) -> bool { false }

    /// The blocks that share one expansion of the weights, and the memory for
    /// the workspaces and inputs of all but the first of them.
    #[cfg(feature = "prefill-fp16")]
    fn shared_blocks(&self) -> Option<(SharedLayout, Slice)> { None }

    /// A layer starts.
    #[cfg(feature = "prefill-fp16")]
    fn begin_layer(&mut self) {}

    /// Whether the block that began runs the kernels of a full one of 2,048
    /// positions at its own width.
    #[cfg(feature = "prefill-fp16")]
    fn has_full_kernels(&self) -> bool { false }

    /// Whether the kernels that make the inputs of this block's products of
    /// `stored` positions can write their FP16 copy.
    #[cfg(feature = "prefill-fp16")]
    fn stages_inputs(&self, _stored: usize) -> bool { false }

    /// The next projection adds its output to the plane it is given, which holds the hidden state.
    #[cfg(feature = "prefill-fp16")]
    fn add_next_projection(&mut self) -> io::Result<()> { Err(unsupported()) }

    /// Add the residual and write the norm before a mixer, in FP32 and as the
    /// input of the next projection. The bindings are hidden, residual, RMS
    /// weight and norm, which may be the residual. A residual that is the hidden
    /// plane has been added, here and in `stage_ffn_half_norm`. `rows` holds the live
    /// positions and those of the plane, here and below.
    #[cfg(feature = "prefill-fp16")]
    fn stage_mixer_norm(&mut self, _rows: [u32; 2], _slices: [Slice; 4]) -> io::Result<()> { Err(unsupported()) }

    /// Whether the recurrence takes blocks of positions.
    #[cfg(feature = "prefill-fp16")]
    fn solves_recurrence(&self) -> bool { false }

    /// Run the convolution, the recurrence and its gated output in blocks of
    /// positions, from absolute position `start`. A caller that copies the state
    /// does so before `stage_solved_recurrence`.
    #[cfg(feature = "prefill-fp16")]
    fn solve_recurrence(&mut self, _positions: u32, _start: u32, _ranges: Recurrence) -> io::Result<()> { Err(unsupported()) }

    /// Make that output, of `_stored` positions, the input of the next projection,
    /// which names `_mixed`. Only that projection may follow.
    #[cfg(feature = "prefill-fp16")]
    fn stage_solved_recurrence(&mut self, _stored: u32, _mixed: Slice) {}

    /// Keep what the recurrence is about to read: the raw projections, Z, the two gates,
    /// the ring and the state.
    #[cfg(all(test, feature = "prefill-fp16", feature = "mtp"))]
    fn capture_recurrence(&mut self, _start: usize, _layer: usize, _inputs: [Slice; 6]) -> io::Result<()> { Ok(()) }

    /// Write the gated output of the recurrence only as the input of the next
    /// projection. The bindings are the output, Z and the norm weight.
    #[cfg(feature = "prefill-fp16")]
    fn stage_recurrent_output(&mut self, _rows: [u32; 2], _slices: [Slice; 3]) -> io::Result<()> { Err(unsupported()) }

    /// Record the next block, whose staged inputs go to `inputs` or to X.
    #[cfg(feature = "prefill-fp16")]
    fn record_block(&mut self, _inputs: Option<Slice>) -> io::Result<()> { Err(unsupported()) }

    /// Encode the recorded blocks with one expansion of each tensor.
    #[cfg(feature = "prefill-fp16")]
    fn run_recorded(&mut self) -> io::Result<()> { Err(unsupported()) }

    #[cfg(feature = "prefill-fp16")]
    fn attend_with_device_queries(&mut self, _positions: [u32; 2], _queries: [Slice; 4], _packed: Slice)
        -> io::Result<bool> { Ok(false) }

    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
    fn reset_recurrent_weight_witness(&mut self) {}

    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
    fn check_recurrent_weight_witness(&self, _weight: Slice, _destination: Slice) {}

    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences", feature = "sampling", feature = "mtp", feature = "kv-fp16"))]
    fn capture_owner_and_queries(&mut self, _start: usize, _layer: usize, _planes: [Slice; 3])
        -> io::Result<()> { Ok(()) }

    /// Choose an alternate QKV range only after runtime eligibility succeeds.
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    fn recurrent_inputs_destination(&self, _layout: impl FnOnce() -> Option<Slice>) -> Option<Slice> {
        None
    }

    /// The bindings are raw QKV, alternate QKV, ring, filters, rank and gate weights.
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    fn prepare_recurrent_inputs(&mut self, _bindings: [Slice; 7], _start_rows: [u32; 3]) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "Recurrent preparation is unavailable"))
    }
}

impl PrefillEncoder for crate::native_encoder::MetalEncoder<'_> {}

/// What the recurrence in blocks reads and writes. `pairs` and `solved` are its
/// scratch: the keys and queries as FP16 parts, and the factors of the blocks.
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy)]
pub(crate) struct Recurrence {
    pub qkv: Slice,
    pub z: Slice,
    pub alpha: Slice,
    pub beta: Slice,
    pub history: Slice,
    pub state: Slice,
    pub convolution: Slice,
    pub a: Slice,
    pub dt_bias: Slice,
    pub norm: Slice,
    pub pairs: Slice,
    pub solved: Slice,
}

#[cfg(feature = "prefill-fp16")]
impl Recurrence {
    /// The dispatches for `n` positions in their order, with a barrier after each.
    /// The gated output goes to `output`, in FP16.
    pub(crate) fn dispatches(&self, n: u32, output: Slice) -> [(Kernel, u32, u32, Vec<Slice>); 3] {
        let r = self;
        [
            (Kernel::PrefillRecurrentSolve, n.div_ceil(16) * 16, 128,
                vec![r.history, r.qkv, r.alpha, r.beta, r.convolution, r.a, r.dt_bias, r.pairs, r.solved]),
            (Kernel::PrefillRecurrentScan, HIDDEN as u32 / 128, 256,
                vec![r.state, r.pairs, r.solved, r.qkv, r.history, r.convolution, r.norm, r.z, output]),
            (Kernel::PrefillRecurrentKeep, QKV as u32 / 512, 128, vec![r.qkv, r.history]),
        ]
    }
}

/// Bytes of a solved block of 16 positions for one value head.
#[cfg(feature = "prefill-fp16")]
const SOLVED_BYTES: usize = 2304;

#[derive(Clone)]
struct Workspace {
    wide_rows: bool,
    compact_ffn: bool,
    n: usize,          // Live positions allowed to update model state.
    storage_n: usize,  // Physical width of the independent projection plane.
    len: usize,
    hidden: Plane,
    norm: Plane,
    qkv: Plane,
    z: Plane,
    alpha: Plane,
    beta: Plane,
    gates: Plane,
    mixed: Plane,
    projected: Plane,
    gate: Plane,
    up: Plane,
    key: Plane,
    value: Plane,
    packed: Slice,
    /// Whether the products of this block add their residuals, so that only
    /// `hidden` lives between layers.
    #[cfg(feature = "prefill-fp16")]
    adds: bool,
    /// Bytes of each plane of a further block that lives between layers, where
    /// some blocks of the prompt add their residuals, or zero.
    #[cfg(feature = "prefill-fp16")]
    slot: usize,
}

impl Workspace {
    fn new(buffer: usize, n: usize, wide_rows: bool) -> Self {
        #[cfg(test)]
        if std::env::var_os("LWIE_TEST_DISJOINT_PREFILL").is_some() {
            return Self::new_disjoint(buffer, n, wide_rows);
        }
        let mut len = 0;
        let mut plane = |width: usize| {
            let stride = width.div_ceil(64) * 64;
            let slice = Slice { buffer, byte_offset: len };
            len += stride * 4 * n;
            Plane { slice, stride }
        };
        let hidden = plane(HIDDEN);
        let norm = plane(HIDDEN);
        let projected = plane(HIDDEN);
        let gate = plane(INTERMEDIATE);
        let up = plane(INTERMEDIATE);
        let packed = Slice { buffer, byte_offset: len };
        len += HIDDEN * INTERMEDIATE / 32 * 34;

        // A mixer no longer needs these planes when the FFN projections
        // start. The gate becomes the activation, then the head input.
        const RANK_STRIDE: usize = RANK.div_ceil(64) * 64;
        const GATE_STRIDE: usize = (2 * RANK).div_ceil(64) * 64;
        const _: () = assert!(QKV % 64 == 0 && HIDDEN % 64 == 0 && KEY_VALUE % 64 == 0);
        const _: () = assert!(QKV + HIDDEN <= INTERMEDIATE);
        const _: () = assert!(HIDDEN + 2 * KEY_VALUE + 2 * RANK_STRIDE + GATE_STRIDE <= INTERMEDIATE);
        let qkv = Plane { slice: gate.slice, stride: QKV };
        let z = Plane { slice: qkv.at(n), stride: HIDDEN };
        let mixed = Plane { slice: up.slice, stride: HIDDEN };
        let key = Plane { slice: mixed.at(n), stride: KEY_VALUE };
        let value = Plane { slice: key.at(n), stride: KEY_VALUE };
        let alpha = Plane { slice: value.at(n), stride: RANK_STRIDE };
        let beta = Plane { slice: alpha.at(n), stride: RANK_STRIDE };
        let gates = Plane { slice: beta.at(n), stride: GATE_STRIDE };
        Self { wide_rows, compact_ffn: false, n, storage_n:n, len, hidden, norm, qkv, z, alpha, beta, gates, mixed, projected,
            gate, up, key, value, packed,
            #[cfg(feature = "prefill-fp16")]
            adds: false,
            #[cfg(feature = "prefill-fp16")]
            slot: 0 }
    }

    #[cfg(feature = "prefill-hybrid")]
    fn for_prepared(buffer: usize, n: usize, wide_rows: bool) -> Self {
        let mut work = Self::new(buffer, n, wide_rows);
        // Keep the mixer and the old FP16 up plane. Only the FP32 FFN
        // changes its two temporary views after O has been consumed.
        if (32..=HALF_FULL_WIDTH).contains(&n) && n % 32 == 0
            && work.qkv.slice == work.gate.slice && work.mixed.slice == work.up.slice
        {
            let plane_bytes = n * HIDDEN * size_of::<f32>();
            work.packed.byte_offset -= plane_bytes;
            work.len -= plane_bytes;
            work.compact_ffn = true;
        }
        work
    }

    fn tail(&self, positions: usize) -> Self {
        let original = Self::new(self.hidden.slice.buffer, positions, self.wide_rows);
        #[cfg(feature = "prefill-hybrid")]
        if self.compact_ffn && original.len > self.len {
            return Self::for_prepared(self.hidden.slice.buffer, positions, self.wide_rows);
        }
        original
    }

    /// The lengths of the ranges that a kernel addresses as one, in order.
    /// The mixer's planes live inside `gate` and `up`.
    fn pieces(&self) -> [usize; 6] {
        let [wide, narrow] = [INTERMEDIATE, HIDDEN].map(|width| width * 4 * self.storage_n);
        [narrow, narrow, narrow, wide, wide, self.len - self.packed.byte_offset]
    }

    /// Whether the planes follow each other as `pieces` says.
    fn in_pieces(&self) -> bool {
        !self.compact_ffn && self.qkv.slice == self.gate.slice && self.mixed.slice == self.up.slice
    }

    /// This narrower block with each plane in the piece of `full` that holds
    /// the same one, so that no plane crosses two pieces.
    fn within(&self, full: &Self) -> Self {
        let mut work = self.clone();
        for (planes, from, to) in [
            (vec![&mut work.hidden], self.hidden, full.hidden),
            (vec![&mut work.norm], self.norm, full.norm),
            (vec![&mut work.projected], self.projected, full.projected),
            (vec![&mut work.gate, &mut work.qkv, &mut work.z], self.gate, full.gate),
            (vec![&mut work.up, &mut work.mixed, &mut work.key, &mut work.value, &mut work.alpha, &mut work.beta,
                &mut work.gates], self.up, full.up),
        ] {
            for plane in planes { plane.slice = offset(to.slice, plane.slice.byte_offset - from.slice.byte_offset); }
        }
        work.packed = full.packed;
        work.len = full.len;
        work
    }

    /// Bytes of the planes, without the packing buffer.
    #[cfg(feature = "prefill-fp16")]
    fn planes_len(&self) -> usize {
        if self.compact_ffn { self.up.at(self.storage_n).byte_offset } else { self.packed.byte_offset }
    }

    /// Bytes of a further block beside the first one.
    #[cfg(feature = "prefill-fp16")]
    fn beside_len(&self, turn: Turn) -> usize {
        let planes = 2 * self.storage_n * HIDDEN * 4;
        match turn {
            Turn::Tensor => self.planes_len() + self.storage_n * INTERMEDIATE * 2,
            // Two planes of a narrow block share a slot.
            Turn::Layer if self.slot != 0 => if self.adds || planes <= self.slot { self.slot } else { 2 * self.slot },
            Turn::Layer => planes,
        }
    }

    /// The workspace of a further block at `base`, and its place for staged
    /// inputs when it has one. The rest belongs to the group's `first` block.
    /// Small projections always pack in its buffer, because no block holds
    /// them for longer. Between layers only `hidden` and `norm` live, or
    /// `hidden` alone when the products add their residuals.
    #[cfg(feature = "prefill-fp16")]
    fn beside(&self, base: Slice, first: &Self, turn: Turn) -> (Self, Option<Slice>) {
        let mut work = self.clone();
        if turn == Turn::Layer {
            // A narrower block keeps the first one's places, which are clear
            // of its live planes.
            work = first.clone();
            (work.n, work.storage_n) = (self.n, self.storage_n);
            work.hidden.slice = base;
            (work.adds, work.slot) = (self.adds, self.slot);
            if self.adds && first.adds { return (work, None); }
            work.norm.slice = offset(base, self.beside_len(turn) / 2);
            return (work, None);
        }
        for plane in [&mut work.hidden, &mut work.norm, &mut work.qkv, &mut work.z, &mut work.alpha, &mut work.beta,
            &mut work.gates, &mut work.mixed, &mut work.projected, &mut work.gate, &mut work.up, &mut work.key, &mut work.value]
        {
            plane.slice = offset(base, plane.slice.byte_offset);
        }
        work.packed = first.packed;
        work.len = base.byte_offset + self.planes_len();
        (work, Some(offset(base, self.planes_len())))
    }

    fn ffn_planes(&self, half: bool) -> (Plane, Plane, bool) {
        if self.compact_ffn && !half {
            let gate = Plane { slice: self.z.slice, ..self.gate };
            let up = Plane { slice: self.projected.slice, ..self.up };
            (gate, up, true)
        } else {
            (self.gate, self.up, false)
        }
    }

    #[cfg(test)]
    fn new_disjoint(buffer: usize, n: usize, wide_rows: bool) -> Self {
        let mut len = 0;
        let mut plane = |width: usize| {
            let stride = width.div_ceil(64) * 64;
            let slice = Slice { buffer, byte_offset: len };
            len += stride * 4 * n;
            Plane { slice, stride }
        };
        let hidden = plane(HIDDEN);
        let norm = plane(HIDDEN);
        let qkv = plane(QKV);
        let z = plane(HIDDEN);
        let alpha = plane(RANK);
        let beta = plane(RANK);
        let gates = plane(2 * RANK);
        let mixed = plane(HIDDEN);
        let projected = plane(HIDDEN);
        // Preserve the original separate activation allocation in this layout control.
        let _activation = plane(INTERMEDIATE);
        let gate = plane(INTERMEDIATE);
        let up = plane(INTERMEDIATE);
        let key = plane(KEY_VALUE);
        let value = plane(KEY_VALUE);
        let packed = Slice { buffer, byte_offset: len };
        // One reusable matrix; no extra copy of the complete model.
        len += HIDDEN * INTERMEDIATE / 32 * 34;
        Self { wide_rows, compact_ffn: false, n, storage_n:n, len, hidden, norm, qkv, z, alpha, beta, gates, mixed, projected,
            gate, up, key, value, packed,
            #[cfg(feature = "prefill-fp16")]
            adds: false,
            #[cfg(feature = "prefill-fp16")]
            slot: 0 }
    }

    #[cfg(feature = "prefill-fp16")]
    fn device_query_panel(&self, full: bool, feeds_head: bool) -> Option<Slice> {
        let packed = self.z.slice;
        let bytes = HIDDEN * self.storage_n * 2;
        // The encoder chooses among the narrower blocks.
        (!feeds_head && self.wide_rows && self.n <= HALF_FULL_WIDTH
            && (full || self.n < HALF_FULL_WIDTH) && self.storage_n == self.n.next_multiple_of(64)
            && !(full && self.n != self.storage_n)
            && self.qkv.slice == self.gate.slice && self.mixed.slice == self.up.slice
            // Beside another block a narrow one has the places of that wider one.
            && packed.buffer == self.qkv.slice.buffer
            && (if full { packed == self.qkv.at(self.n) } else { packed.byte_offset >= self.qkv.at(self.storage_n).byte_offset })
            && packed.buffer == self.mixed.slice.buffer
            && packed.byte_offset + bytes <= self.mixed.slice.byte_offset)
            .then_some(packed)
    }

    fn project(&self, e: &mut impl Encoder, weights: Slice, input: Plane, output: Plane,
               rows: usize, cols: usize) -> io::Result<()> {
        self.project_layout(e,weights,input,output,rows,cols,WeightLayout::RowBlocks)
    }

    fn project_layout(&self,e:&mut impl Encoder, weights:Slice,input:Plane,output:Plane,
                      rows:usize,cols:usize,layout:WeightLayout)->io::Result<()> {
        let p = params([rows as u32, (cols/32) as u32, input.stride as u32,
            output.stride as u32, (self.storage_n/32) as u32]);
        if self.storage_n == 4 {
            #[cfg(feature = "ffn-down-tile")]
            if matches!(layout,WeightLayout::DownTiles) {
                for i in 0..self.storage_n {
                    e.dispatch(Kernel::FfnDownTile,(rows/16) as u32,128,
                        &[weights,input.at(i),output.at(i)],None)?;
                }
                return e.buffer_barrier();
            }
            debug_assert!(matches!(layout,WeightLayout::RowBlocks));
            return e.dispatch(Kernel::Q8Four,(rows/4) as u32,128,
                &[weights,input.slice,output.slice], Some((3,&p[..16])));
        }
        // Read ordinary Q8_0 and transpose its blocks and scales, preserving
        // their exact bytes. Keep the existing resident layout for generation.
        let (kernel, tile_rows) = if self.wide_rows && rows % 64 == 0 {
            (Kernel::PrefillTileWide, 64)
        } else {
            (Kernel::PrefillTile, 32)
        };
        // The pack shader uses rows, blocks and source layout. The
        // hybrid encoder uses the other words for projection geometry.
        let pack=params([rows as u32,(cols/32) as u32,self.storage_n as u32,tile_rows as u32,layout as u32]);
        e.dispatch(Kernel::PrefillPack,(rows/16*(cols/256)) as u32,128,
            &[weights,self.packed],Some((2,&pack)))?;
        e.buffer_barrier()?;
        e.dispatch(kernel,(rows/tile_rows*(self.storage_n/32)) as u32,128,
            &[self.packed,input.slice,output.slice],Some((3,&p)))?;
        e.buffer_barrier()
    }

    /// The rows from one plane of the rank projections to the next.
    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    fn rank_rows(&self) -> usize {
        self.beta.slice.byte_offset.saturating_sub(self.alpha.slice.byte_offset) / (64 * size_of::<f32>())
    }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    fn recurrent_source(&self) -> Option<Slice> {
        let raw = self.qkv.slice;
        let up = self.up.slice;
        // The first bytes of the planes, and the rows that lie between the three last ones.
        // A narrower block has a smaller layout or, beside another block, the places of that one.
        let [z, alpha, beta, gates] = [self.z, self.alpha, self.beta, self.gates].map(|plane| plane.slice.byte_offset);
        let rows = if self.n == HALF_FULL_WIDTH { self.n } else { self.rank_rows() };
        if self.n < TILE || self.n.next_multiple_of(64) != self.storage_n || self.storage_n > HALF_FULL_WIDTH
            || !(self.storage_n..=HALF_FULL_WIDTH).contains(&rows)
            || self.qkv.stride != QKV || self.z.stride != HIDDEN || self.mixed.stride != HIDDEN
            || self.alpha.stride != 64 || self.beta.stride != 64 || self.gates.stride != 64
            || [self.z.slice, up, self.alpha.slice, self.beta.slice, self.gates.slice]
                .iter().any(|slice| slice.buffer != raw.buffer)
            || self.mixed.slice != up
        {
            return None;
        }
        let rank_bytes = rows * 64 * size_of::<f32>();
        // A block that does not start at the pieces of a full one keeps `up` in a piece of its own.
        let apart = raw.byte_offset.checked_add(rows * QKV * size_of::<f32>()) == Some(z)
            && (rows < HALF_FULL_WIDTH || z.checked_add(rows * HIDDEN * size_of::<f32>()) == Some(up.byte_offset))
            && up.byte_offset.checked_add(rows * 24 * 1024) == Some(alpha)
            && alpha.checked_add(rank_bytes) == Some(beta) && beta.checked_add(rank_bytes) == Some(gates)
            && gates.checked_add(rank_bytes)? <= self.len;
        apart.then_some(raw)
    }

    /// Bind one transient list of table indices per grid. Only the trunk
    /// starts with an RMS norm. The head needs raw rows for concatenation.
    fn embed(&self, e:&mut impl Encoder, table:&EmbeddingTable, tokens:&[u32], norm:Option<Slice>) -> io::Result<()> {
        debug_assert_eq!((self.hidden.stride, self.norm.stride), (HIDDEN, HIDDEN));
        embedding::encode_rows::<{ crate::metal::EMBED_ROWS }>(e, table, self.hidden.slice,
            tokens, norm.map(|weights| (weights, self.norm.slice)))
    }

    /// The scratch of the recurrence in blocks: the plane of its output, which
    /// goes to X, then the keys and values of the attention layers.
    #[cfg(feature = "prefill-fp16")]
    fn recurrence_scratch(&self) -> [Slice; 2] {
        const { assert!(SOLVED_BYTES * HIDDEN / 128 / 16 <= 2 * KEY_VALUE * size_of::<f32>()) };
        [self.mixed.slice, self.key.slice]
    }

    fn normalize(&self,e:&mut impl Encoder, residual:Plane, weights:Slice) -> io::Result<()> {
        let p=params([1e-6f32.to_bits(),1]);
        e.dispatch(Kernel::PrefillRms,self.n as u32,residual_rms::THREADS,
            &[self.hidden.slice,residual.slice,weights,self.norm.slice],Some((4,&p[..8])))?;
        e.buffer_barrier()
    }

    fn encode(&self,e:&mut impl PrefillEncoder, b:&Bindings, start:usize, tokens:&[u32],
              head:Option<&HeadFeed>,_full_block:bool,_copy:Option<Slice>)->io::Result<()> {
        debug_assert_eq!(tokens.len(),self.n);
        // Without a head the last layer stops at its K/V, the only part of
        // it later decode reads. With one it runs to the output norm.
        let complete=head.is_some();
        e.begin_prefill_block(self.n as u32, self.storage_n as u32, _full_block);
        #[cfg(feature="prefill-fp16")]
        let full_kernels = e.has_full_kernels();
        #[cfg(feature="prefill-fp16")]
        let share = !complete && (full_kernels || (_full_block && self.storage_n == self.n && self.n == HALF_FULL_WIDTH));
        #[cfg(not(feature="prefill-fp16"))]
        let full_kernels = false;
        #[cfg(not(feature="prefill-fp16"))]
        let share = false;
        // Fixed for this physical block. Do not select a layout per layer.
        #[cfg(feature = "prefill-hybrid")]
        let half_ffn = self.compact_ffn && e.use_half_ffn(self.storage_n as u32);
        #[cfg(not(feature = "prefill-hybrid"))]
        let half_ffn = false;
        let (gate, up, _shifted) = self.ffn_planes(half_ffn);
        #[cfg(feature = "prefill-fp16")]
        let staged = share && !_shifted && e.stages_inputs(self.storage_n);
        #[cfg(feature = "prefill-fp16")]
        let solves = staged && self.n >= 32 && e.solves_recurrence();
        #[cfg(not(feature = "prefill-fp16"))]
        let solves = false;
        #[cfg(feature = "prefill-fp16")]
        let rows = [self.n as u32, self.storage_n as u32];
        #[cfg(feature = "prefill-fp16")]
        let adds = self.adds;
        #[cfg(not(feature = "prefill-fp16"))]
        let adds = false;
        // The layout of the blocks counts on it.
        #[cfg(feature = "prefill-fp16")]
        if adds && !staged { return Err(io::Error::other("A block cannot add its residuals")); }
        let residual = if adds { self.hidden } else { self.projected };
        #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
        let recurrent = if share && !solves {
            e.recurrent_inputs_destination(|| self.recurrent_source())
        } else {
            None
        };
        #[cfg(not(all(feature = "prefill-fp16", feature = "sequences")))]
        let recurrent: Option<Slice> = None;
        self.embed(e,&b.embedding,tokens,Some(b.layers().first().ok_or_else(unsupported)?.norm))?;
        #[cfg(feature = "speculative")]
        let mut copy = _copy.map(|to| (to, recurrent_copy(b)));
        for (index,layer) in b.layers().iter().enumerate() {
            let last=index+1==b.layers().len();
            #[cfg(feature = "prefill-fp16")]
            if index != 0 {
                e.begin_layer();
                // The layer before left its residual in the plane of the norm,
                // which lives between layers. X does not.
                if staged {
                    let residual = if adds { self.hidden } else { self.norm };
                    e.stage_mixer_norm(rows, [self.hidden.slice, residual.slice, layer.norm, self.norm.slice])?;
                }
            }
            match &layer.mixer {
                BoundMixer::Recurrent {weights:w,work}=>{
                    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
                    if recurrent.is_some() { e.reset_recurrent_weight_witness(); }
                    #[cfg(feature = "prefill-fp16")]
                    let dictionary = index == 0 && share && e.project_first_recurrent(
                        [w.qkv, w.z], self.norm.slice, [self.qkv.slice, self.z.slice],
                        [self.up.slice, offset(self.up.slice, QKV * self.n * 4)], tokens,
                    )?;
                    #[cfg(not(feature = "prefill-fp16"))]
                    let dictionary = false;
                    if !dictionary {
                        self.project(e, w.qkv, self.norm, self.qkv, QKV, HIDDEN)?;
                        #[cfg(feature = "prefill-fp16")]
                        if staged { e.share_prefill_input(); }
                        self.project(e, w.z, self.norm, self.z, HIDDEN, HIDDEN)?;
                    }
                    // Scatter has released the temporary up plane before
                    // these rank projections use their ordinary dense views.
                    self.project(e, w.alpha, self.norm, self.alpha, RANK, HIDDEN)?;
                    self.project(e, w.beta, self.norm, self.beta, RANK, HIDDEN)?;
                    e.buffer_barrier()?;
                    #[cfg(all(test, feature = "prefill-fp16", feature = "mtp"))]
                    e.capture_recurrence(start, index, [self.qkv.slice, self.z.slice, self.alpha.slice, self.beta.slice,
                        work.history, work.state])?;
                    if solves {
                        #[cfg(feature = "prefill-fp16")]
                        {
                            let [pairs, solved] = self.recurrence_scratch();
                            e.solve_recurrence(self.n as u32, start as u32, Recurrence {
                                qkv: self.qkv.slice, z: self.z.slice, alpha: self.alpha.slice, beta: self.beta.slice,
                                history: work.history, state: work.state, convolution: w.convolution, a: w.a, dt_bias: w.dt_bias,
                                norm: w.norm, pairs, solved,
                            })?;
                            // The next block may write the state before this block's next barrier.
                            #[cfg(feature = "speculative")]
                            if copy.is_some() {
                                copy_state(e, &mut copy)?;
                                e.buffer_barrier()?;
                            }
                            e.stage_solved_recurrence(self.storage_n as u32, self.mixed.slice);
                            if adds { e.add_next_projection()?; }
                            self.project(e, w.output, self.mixed, residual, HIDDEN, HIDDEN)?;
                        }
                    } else {
                        let p=params([self.n as u32,(start%3) as u32]);
                        let eps=1e-6f32.to_le_bytes();
                        let prepared = if let Some(alternate) = recurrent {
                            #[cfg(all(test, feature = "prefill-fp16", feature = "sequences"))]
                            e.check_recurrent_weight_witness(w.qkv, alternate);
                            #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
                            e.prepare_recurrent_inputs([self.qkv.slice, alternate, work.history, w.convolution,
                                self.alpha.slice, w.dt_bias, w.a],
                                [(start % 3) as u32, self.n as u32, self.rank_rows() as u32])?;
                            alternate
                        } else {
                            e.dispatch(Kernel::PrefillConv,64,128,
                                &[self.qkv.slice,work.history,w.convolution],Some((3,&p[..8])))?;
                            e.buffer_barrier()?;
                            e.dispatch(Kernel::PrefillDeltaInputs,(self.n*32) as u32,32,
                                &[self.qkv.slice,self.alpha.slice,self.beta.slice,w.dt_bias,w.a,self.gates.slice],Some((6,&eps)))?;
                            e.buffer_barrier()?;
                            self.qkv.slice
                        };
                        e.dispatch(Kernel::PrefillDeltaStep,1024,128,
                            &[prepared,self.gates.slice,work.state,self.mixed.slice],Some((4,&p[..4])))?;
                        e.buffer_barrier()?;
                        #[cfg(all(test, feature = "prefill-fp16", feature = "sequences", feature = "sampling", feature = "mtp", feature = "kv-fp16"))]
                        if share {
                            e.capture_owner_and_queries(start, index, [work.history, work.state, self.mixed.slice])?;
                        }
                        // The next block may run this layer before this block runs
                        // the next one, so each layer copies its own state.
                        #[cfg(feature = "speculative")]
                        copy_state(e, &mut copy)?;
                        #[cfg(feature = "prefill-fp16")]
                        if staged { e.stage_recurrent_output(rows, [self.mixed.slice, self.z.slice, w.norm])?; }
                        #[cfg(not(feature = "prefill-fp16"))]
                        let staged = false;
                        if !staged {
                            e.dispatch(Kernel::PrefillDeltaOutput,(self.n*32) as u32,32,
                                &[self.mixed.slice,self.z.slice,w.norm],Some((3,&eps)))?;
                            e.buffer_barrier()?;
                        }
                        #[cfg(feature = "prefill-fp16")]
                        if adds { e.add_next_projection()?; }
                        self.project(e, w.output, self.mixed, residual, HIDDEN, HIDDEN)?;
                    }
                }
                BoundMixer::Attention {weights:w,work}=>{
                    if !last || complete { self.project(e,w.query_gate,self.norm,self.qkv,2*HIDDEN,HIDDEN)?; }
                    let slot=KvSlot::new(start,b.workspace.capacity()).ok_or_else(unsupported)?;
                    let key=offset(work.key_cache,slot.byte_offset);
                    let value=offset(work.value_cache,slot.byte_offset);
                    let padded=self.n!=self.storage_n;
                    let targets=if KV_FP16_ENABLED || padded {(self.key,self.value)} else {
                        (Plane {slice:key,stride:KV_SLOT_BYTES/4}, Plane {slice:value,stride:KV_SLOT_BYTES/4})
                    };
                    if (!last || complete) && share { e.share_prefill_input(); }
                    self.project(e,w.key,self.norm,targets.0,KEY_VALUE,HIDDEN)?;
                    if share { e.share_prefill_input(); }
                    self.project(e,w.value,self.norm,targets.1,KEY_VALUE,HIDDEN)?;
                    e.buffer_barrier()?;
                    let rope=offset(work.rotation_table,start*ROTARY_PAIRS*8);
                    let eps=1e-6f32.to_le_bytes();
                    // Both kernels normalize and rotate keys with the same arithmetic.
                    let keys_only=last && !complete;
                    let prep=if keys_only {Kernel::PrefillKeys} else {Kernel::PrefillPrepare};
                    e.dispatch(prep,(self.n*if keys_only{4}else{20}) as u32,32,
                        &[self.qkv.slice,targets.0.slice,w.query_norm,w.key_norm,rope],Some((5,&eps)))?;
                    e.buffer_barrier()?;
                    #[cfg(feature="kv-fp16")]
                    if KV_FP16_ENABLED {
                        e.dispatch(Kernel::PackKvF16,(self.n*2) as u32,128,
                            &[self.key.slice,self.value.slice,key,value],None)?;
                        e.buffer_barrier()?;
                    }
                    if padded && !KV_FP16_ENABLED {
                        e.dispatch(Kernel::PrefillCacheLive,(self.n*2) as u32,128,
                            &[self.key.slice,self.value.slice,key,value],None)?;
                        e.buffer_barrier()?;
                    }
                    // Later decode only observes this last layer's cached K/V.
                    if last && !complete { return Ok(()); }
                    let paired=self.wide_rows && self.n>=32;
                    #[cfg(test)]
                    let paired=paired && std::env::var_os("LWIE_TEST_SINGLE_PREFILL_ATTENTION").is_none();
                    let attention=match (KV_FP16_ENABLED,paired) {
                        (true,true)=>Kernel::PrefillAttentionPairHalf,
                        (false,true)=>Kernel::PrefillAttentionPair,
                        (true,false)=>Kernel::PrefillAttentionHalf,
                        (false,false)=>Kernel::PrefillAttention,
                    };
                    let inputs = [self.qkv.slice, work.key_cache, work.value_cache, self.mixed.slice];
                    #[cfg(feature = "prefill-fp16")]
                    let device_queries = if KV_FP16_ENABLED && paired {
                        match self.device_query_panel(_full_block, complete) {
                            Some(packed) => e.attend_with_device_queries([start as u32, self.n as u32], inputs, packed)?,
                            None => false,
                        }
                    } else { false };
                    #[cfg(not(feature = "prefill-fp16"))]
                    let device_queries = false;
                    if !device_queries {
                        // An odd block pairs its last live row with a padding
                        // row, whose key is the slot of the ID kept for decode.
                        let rows = if paired { self.n.next_multiple_of(2) } else { self.n };
                        e.dispatch(attention, (rows * if paired { 2 } else { 4 }) as u32,
                            128, &inputs, Some((4, &(start as u32).to_le_bytes())))?;
                    }
                    e.buffer_barrier()?;
                    #[cfg(all(test, feature = "prefill-fp16", feature = "sequences", feature = "sampling", feature = "mtp", feature = "kv-fp16"))]
                    if share {
                        e.capture_owner_and_queries(start, index, [key, value, self.mixed.slice])?;
                    }
                    #[cfg(feature = "prefill-fp16")]
                    if adds { e.add_next_projection()?; }
                    self.project(e, w.output, self.mixed, residual, HIDDEN, HIDDEN)?;
                }
            }
            e.buffer_barrier()?;
            #[cfg(feature = "prefill-fp16")]
            let half_norm = !_shifted && share && e.stage_ffn_half_norm([self.n as u32, self.storage_n as u32],
                [self.hidden.slice, residual.slice, layer.post_attention_norm, self.norm.slice])?;
            #[cfg(not(feature = "prefill-fp16"))]
            let half_norm = false;
            if adds && !half_norm { return Err(io::Error::other("Missing norm for added residuals")); }
            if !half_norm { self.normalize(e,self.projected,layer.post_attention_norm)?; }
            let mut activation = gate;
            if self.storage_n==4 {
                let p=params([INTERMEDIATE as u32,(HIDDEN/32) as u32,HIDDEN as u32,INTERMEDIATE as u32]);
                e.dispatch(Kernel::FfnFour,(INTERMEDIATE/4) as u32,128,
                    &[layer.ffn_gate,layer.ffn_up,self.norm.slice,gate.slice],Some((4,&p[..16])))?;
            } else {
                let layout=if cfg!(feature="split-ffn") {WeightLayout::SplitRows} else {WeightLayout::RowBlocks};
                self.project_layout(e,layer.ffn_gate,self.norm,gate,INTERMEDIATE,HIDDEN,layout)?;
                let fused = !_shifted && (self.storage_n == self.n || full_kernels)
                    && e.fuse_prefill_up(gate.slice, self.storage_n);
                self.project_layout(e,layer.ffn_up,self.norm,up,INTERMEDIATE,HIDDEN,layout)?;
                if fused {
                    activation = up;
                } else {
                    e.dispatch(Kernel::PrefillActivate,(INTERMEDIATE*self.n/128) as u32,128,
                        &[gate.slice,up.slice],None)?;
                }
            }
            e.buffer_barrier()?;
            let layout=if cfg!(all(feature="ffn-down-tile",not(feature="batch-verify"))) {WeightLayout::DownTiles} else {WeightLayout::RowBlocks};
            #[cfg(feature = "prefill-fp16")]
            if staged && !last {
                if adds { e.add_next_projection()?; }
                let output = if adds { self.hidden } else { self.norm };
                self.project_layout(e, layer.ffn_down, activation, output, HIDDEN, INTERMEDIATE, layout)?;
                e.buffer_barrier()?;
                continue;
            }
            self.project_layout(e,layer.ffn_down,activation,self.projected,HIDDEN,INTERMEDIATE,layout)?;
            e.buffer_barrier()?;
            let next_norm=b.layers().get(index+1).map_or(b.output_norm,|l|l.norm);
            self.normalize(e,self.projected,next_norm)?;
        }
        // A test can time the completed last layer without the catch-up.
        #[cfg(all(test,feature="mtp"))]
        let head=head.filter(|_| std::env::var_os("LWIE_TEST_FEED_LAYER_ONLY").is_none());
        #[cfg(feature="mtp")]
        if let Some(head)=head {
            #[cfg(feature = "prefill-fp16")]
            e.begin_layer();
            self.encode_head(e,b,start,tokens,head)?;
        }
        Ok(())
    }

    /// Catch the head's cache up on this block's positions after the last
    /// layer left their final normalized hidden states in `norm`: slot
    /// `start + r` from the token at `start + r` and the hidden state of the
    /// position before it. Leaves the block's last hidden state in the
    /// head's pending row. Writes only the block's scratch planes (`hidden`
    /// is dead after the output norm) and the head's cache and pending row;
    /// never the trunk's state or caches.
    #[cfg(feature="mtp")]
    fn encode_head(&self,e:&mut impl Encoder,b:&Bindings,start:usize,tokens:&[u32],head:&HeadFeed)->io::Result<()> {
        let local=start.checked_sub(head.origin).ok_or_else(unsupported)?;
        if local+self.n>head.capacity { return Err(unsupported()); }
        #[cfg(test)]
        FED.with(|f| f.borrow_mut().push((start,self.n)));
        #[cfg(test)]
        if let Some(to) = KEPT_ROWS.get() {
            let words = (self.n * HIDDEN / 4) as u32;
            e.dispatch(Kernel::SpecCopy, words.div_ceil(256), 256, &[self.norm.slice, offset(to, start * HIDDEN * 4)],
                Some((2, &words.to_le_bytes())))?;
        }
        self.embed(e,&b.embedding,tokens,None)?;
        // The FFN is done. Its gate holds the concatenation until eh_proj
        // consumes it, before the head can reuse the mixer planes.
        let concat=Plane {slice:self.gate.slice,stride:2*HIDDEN};
        let mut input=[0u8;8];
        input[..4].copy_from_slice(&1e-6f32.to_le_bytes());
        input[4..].copy_from_slice(&(concat.stride as u32).to_le_bytes());
        e.dispatch(Kernel::MtpPrefillInput,(self.n*2) as u32,256,
            &[self.hidden.slice,self.norm.slice,head.pending,head.enorm,head.hnorm,concat.slice],Some((6,&input)))?;
        e.buffer_barrier()?;
        e.dispatch(Kernel::MtpCopy,32,128,&[self.norm.at(self.n-1),head.pending],None)?;
        self.project(e,head.eh_proj,concat,self.projected,HIDDEN,2*HIDDEN)?;
        let rms=params([1e-6f32.to_bits(),0]);
        e.dispatch(Kernel::PrefillRms,self.n as u32,residual_rms::THREADS,
            &[self.projected.slice,self.projected.slice,head.attn_norm,self.mixed.slice],Some((4,&rms[..8])))?;
        e.buffer_barrier()?;
        self.project(e,head.key,self.mixed,self.key,KEY_VALUE,HIDDEN)?;
        self.project(e,head.value,self.mixed,self.value,KEY_VALUE,HIDDEN)?;
        e.buffer_barrier()?;
        let rope=offset(b.workspace.rotation().start,start*ROTARY_PAIRS*8);
        e.dispatch(Kernel::PrefillKeys,(self.n*4) as u32,32,
            &[self.qkv.slice,self.key.slice,head.query_norm,head.key_norm,rope],Some((5,&1e-6f32.to_le_bytes())))?;
        e.buffer_barrier()?;
        let slot=local*KV_SLOT_BYTES;
        let caches=[offset(head.key_cache,slot),offset(head.value_cache,slot)];
        #[cfg(feature="kv-fp16")]
        if KV_FP16_ENABLED {
            e.dispatch(Kernel::PackKvF16,(self.n*2) as u32,128,&[self.key.slice,self.value.slice,caches[0],caches[1]],None)?;
            return e.buffer_barrier();
        }
        e.dispatch(Kernel::PrefillCacheLive,(self.n*2) as u32,128,&[self.key.slice,self.value.slice,caches[0],caches[1]],None)?;
        e.buffer_barrier()
    }
}

/// Full blocks a prompt skips because their state is already in place, and
/// the copies of the recurrent state it takes after others (`crate::prefix`).
#[derive(Default)]
pub(crate) struct Replay {
    /// Positions skipped, a multiple of the full block's width.
    pub skip: usize,
    /// Prompt position and destination of each copy, ascending.
    pub copies: Vec<(usize, Slice)>,
}

impl Replay {
    /// The destination of the copy due at the end of the block at `consumed`.
    fn copy_at(&self, consumed: usize) -> Option<Slice> {
        self.copies.iter().find(|c| c.0 == consumed).map(|c| c.1)
    }
}

/// Every recurrent range of the selected sequence and its offset in a copy,
/// two for each recurrent layer in order.
#[cfg(feature = "speculative")]
pub(crate) fn recurrent_copy(b: &Bindings) -> impl Iterator<Item = (crate::decode_workspace::Range, usize)> + '_ {
    let mut end = 0;
    b.workspace.reset_ranges().map(move |range| {
        let at = end;
        end = (at + range.byte_len).next_multiple_of(256);
        (range, at)
    })
}

/// Copy the two ranges of the next recurrent layer, when the block takes a copy.
#[cfg(feature = "speculative")]
fn copy_state(e: &mut impl Encoder, copy: &mut Option<(Slice, impl Iterator<Item = (crate::decode_workspace::Range, usize)>)>)
    -> io::Result<()>
{
    let Some((to, ranges)) = copy.as_mut() else { return Ok(()) };
    for (range, at) in ranges.by_ref().take(2) {
        let words = (range.byte_len / 16) as u32;
        e.dispatch(Kernel::SpecCopy, words.div_ceil(256), 256, &[range.start, offset(*to, at)], Some((2, &words.to_le_bytes())))?;
    }
    Ok(())
}

/// Bytes of one copy.
#[cfg(feature = "speculative")]
pub(crate) fn recurrent_copy_bytes(b: &Bindings) -> usize {
    recurrent_copy(b).last().map_or(0, |(range, at)| at + range.byte_len)
}

pub(crate) struct Plan {
    widths: [Workspace; CHUNK_WIDTHS.len()],
    #[cfg(feature="prefill-hybrid")]
    wide_hybrid: Option<Workspace>,
    /// The stretch of a long prompt that runs, or none (`crate::prompt_space`).
    #[cfg(feature = "prefill-fp16")]
    pub(crate) stretch: Option<Stretch>,
    /// Pad the whole remainder of a prompt into one block. Its operands round
    /// differently from two blocks, so it serves embeddings only.
    pub(crate) one_tail: bool,
    /// Leave a remainder of up to 15 positions to the caller, not to blocks of four.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) leave_rest: bool,
    /// Pad the last block of a generation prompt to a tile of 64 positions.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) padded_tail: bool,
    /// Pad the last tiles to 64 positions, and take a rest of 16 to 31 into them.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) padded_tiles: bool,
    /// The products add their residuals, in the blocks that can.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) added: Option<Added>,
    /// The work space is in pieces (`crate::prompt_space`).
    pub(crate) seated: bool,
}

/// How the blocks of a prompt add their residuals (`PromptForms::added_residuals`).
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Added {
    /// Whether a last block that fills tiles of 64 positions does too.
    pub tails: bool,
}

impl Plan {
    pub(crate) fn new(buffer:usize,wide_rows:bool)->Self {
        Self {
            widths: CHUNK_WIDTHS.map(|n| Workspace::new(buffer, n, wide_rows)),
            #[cfg(feature="prefill-hybrid")]
            wide_hybrid: None,
            #[cfg(feature = "prefill-fp16")]
            stretch: None,
            one_tail: false,
            #[cfg(feature = "prefill-fp16")]
            leave_rest: false,
            #[cfg(feature = "prefill-fp16")]
            padded_tail: false,
            #[cfg(feature = "prefill-fp16")]
            padded_tiles: false,
            #[cfg(feature = "prefill-fp16")]
            added: None,
            seated: false,
        }
    }

    pub(crate) fn bytes(&self)->usize {
        #[cfg(feature="prefill-hybrid")]
        if let Some(full)=&self.wide_hybrid { return full.len; }
        self.widths[0].len
    }

    #[cfg(all(feature = "prefill-hybrid", feature = "sequences"))]
    pub(crate) fn working_set_bytes(&self) -> usize {
        let reserved_plane = self.wide_hybrid.as_ref().filter(|w| w.compact_ffn)
            .map_or(0, |w| w.storage_n * HIDDEN * size_of::<f32>());
        self.bytes() + reserved_plane
    }

    #[cfg(feature="prefill-hybrid")]
    pub(crate) fn with_wide_hybrid(mut self,width:usize) -> Self {
        let w=&self.widths[0];
        self.wide_hybrid=Some(Workspace::new(w.hidden.slice.buffer,width,w.wide_rows));
        self
    }

    #[cfg(all(feature = "prefill-hybrid", feature = "sequences"))]
    pub(crate) fn with_prepared_full_ffn(mut self) -> Self {
        let first = &self.widths[0];
        self.wide_hybrid = Some(Workspace::for_prepared(first.hidden.slice.buffer, HALF_FULL_WIDTH, first.wide_rows));
        self
    }

    /// Whether the plan holds a wide hybrid block of exactly `width`.
    #[cfg(feature="prefill-hybrid")]
    pub(crate) fn has_wide_hybrid(&self,width:usize)->bool { self.wide_hybrid.as_ref().is_some_and(|w|w.n==width) }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    pub(crate) fn has_recurrent_source(&self) -> bool {
        self.wide_hybrid.as_ref().and_then(Workspace::recurrent_source).is_some()
    }

    /// Positions of the widest block the plan encodes.
    #[cfg(feature="prefill-hybrid")]
    pub(crate) fn widest(&self)->usize { self.wide_hybrid.as_ref().unwrap_or(&self.widths[0]).n }

    #[cfg(feature="prefill-hybrid")]
    fn full_for(&self, prompt: usize) -> &Workspace {
        #[cfg(feature = "prefill-fp16")]
        if self.stretch.is_some() { return self.wide_hybrid.as_ref().unwrap_or(&self.widths[0]); }
        if prompt>=MIN_WIDE_HYBRID_PROMPT {
            self.wide_hybrid.as_ref().unwrap_or(&self.widths[0])
        } else {
            &self.widths[0]
        }
    }

    /// Positions of each full block of a hybrid prompt of `prompt` IDs.
    #[cfg(all(feature = "prefill-fp16", feature = "speculative"))]
    pub(crate) fn hybrid_width(&self,prompt:usize)->usize { self.full_for(prompt).n }

    /// Take the blocks of `stretch`, or those of a prompt without stretches,
    /// `width` positions wide.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn set_stretch(&mut self, stretch: Option<Stretch>, width: usize) {
        let first = &self.widths[0];
        let mut full = Workspace::new(first.hidden.slice.buffer, stretch.map_or(width, |s| s.width), first.wide_rows);
        // Only the rank projections pack Q8_0 on the FP16 route.
        if stretch.is_some_and(|s| s.cut) { full.len = full.packed.byte_offset + RANK_PACK_BYTES; }
        (self.wide_hybrid, self.stretch) = (Some(full), stretch);
    }

    /// A plan of the same prompt on which stretches can be tried.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn trial(&self) -> Self {
        let first = &self.widths[0];
        Self { one_tail: self.one_tail, padded_tiles: self.padded_tiles, leave_rest: self.leave_rest, padded_tail: self.padded_tail,
            added: self.added, ..Self::new(first.hidden.slice.buffer, first.wide_rows) }
    }

    /// Whether the expanded tensors are in parts (`WEIGHT_PART_BYTES`).
    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn cuts_weights(&self) -> bool { self.stretch.is_some_and(|s| s.cut) }

    /// The pieces of the work space of a prompt of `prompt` IDs on the hybrid
    /// route or the plain one. Empty for a layout that has none.
    pub(crate) fn pieces(&self, prompt: usize, hybrid: bool) -> Vec<usize> {
        #[cfg(feature = "prefill-hybrid")]
        let full = if hybrid { self.full_for(prompt) } else { &self.widths[0] };
        #[cfg(not(feature = "prefill-hybrid"))]
        let full = { let _ = (prompt, hybrid); &self.widths[0] };
        if full.in_pieces() { full.pieces().to_vec() } else { Vec::new() }
    }

    /// The pieces of the memory that `layout` shares between blocks: two
    /// feed-forward tensors, the two halves of the mixer's, and the planes of
    /// each further block, or each plane where the blocks add their residuals.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn shared_pieces(&self, prompt: usize, layout: &SharedLayout) -> Vec<usize> {
        let full = self.full_for(prompt);
        let planes = if self.adds_in_full(full) { 1 } else { 2 };
        let block = planes * full.storage_n * HIDDEN * 4;
        let mut pieces = if self.cuts_weights() { vec![WEIGHT_PART_BYTES; CUT_BANK_BYTES / WEIGHT_PART_BYTES] } else {
            if layout.turn == Turn::Tensor { return vec![layout.bytes]; }
            let ffn = 2 * HIDDEN * INTERMEDIATE;
            let mixer = (LAYER_BANK_BYTES - 2 * ffn) / 2;
            let mut bank = vec![ffn, ffn, mixer, mixer];
            // The room for prepared recurrent inputs.
            if layout.blocks > layout.bank { bank.push(layout.blocks - layout.bank); }
            bank
        };
        let mut left = layout.bytes - layout.blocks;
        while left > 0 {
            pieces.push(left.min(block));
            left -= left.min(block);
        }
        pieces
    }

    /// `tokens` is the whole prompt, whose first position is `start`, also
    /// when `replay` skips blocks of it.
    #[cfg(feature="prefill-hybrid")]
    pub(crate) fn encode_hybrid(&self,e:&mut impl PrefillEncoder,b:&Bindings,start:usize,
                                tokens:&[u32],head:Option<&HeadFeed>,replay:&Replay)->io::Result<usize> {
        self.encode_with_width(e,b,start,tokens,self.full_for(tokens.len()),head,replay)
    }

    /// How `encode_hybrid` shares expansions between up to `count` blocks of a
    /// prompt after its first `skip` positions, with the least memory.
    /// `scratch` reserves room for prepared recurrent inputs. `None` for a
    /// single block.
    #[cfg(feature = "prefill-fp16")]
    pub(crate) fn shared_layout(&self, skip: usize, prompt: usize, count: usize, scratch: bool) -> Option<SharedLayout> {
        let blocks = self.blocks(self.full_for(prompt), skip, prompt);
        // A block that adds its residuals keeps one plane between layers, not
        // two, so more of them share an expansion where they take no more memory.
        let most = |count, bytes: &dyn Fn(&Workspace) -> usize| groups(&blocks, count).iter()
            .map(|group| group[1..].iter().map(|block| bytes(&block.work)).sum::<usize>()).max().unwrap_or(0);
        let count = if blocks.first().is_some_and(|block| block.work.adds) {
            let usual = most(count, &|work| 2 * work.storage_n * HIDDEN * 4);
            (count..2 * count).rev().find(|&more| most(more, &|work| work.beside_len(Turn::Layer)) <= usual).unwrap_or(count)
        } else { count };
        let groups = groups(&blocks, count);
        if groups.iter().all(|group| group.len() < 2) { return None; }
        let turns = if self.cuts_weights() { &[Turn::Layer][..] } else { &[Turn::Tensor, Turn::Layer] };
        let layer = if self.cuts_weights() { CUT_BANK_BYTES } else { LAYER_BANK_BYTES };
        turns.iter().map(|&turn| {
            let blocks = groups.iter().map(|group| group[1..].iter().map(|block| block.work.beside_len(turn)).sum::<usize>())
                .max().unwrap_or(0);
            let (bank, scratch) = if turn == Turn::Layer { (layer, if scratch { FULL_RECURRENT_QKV_BYTES } else { 0 }) } else { (0, 0) };
            SharedLayout { count, turn, bank, blocks: bank + scratch, bytes: bank + scratch + blocks }
        }).min_by_key(|layout| layout.bytes)
    }

    /// Whether full blocks like `full` add their residuals.
    #[cfg(feature = "prefill-fp16")]
    fn adds_in_full(&self, full: &Workspace) -> bool {
        self.added.is_some() && (self.cuts_weights() || full.n == HALF_FULL_WIDTH)
    }

    /// The blocks of at least one tile that a prompt runs as after its first
    /// `skip` positions, a multiple of the full block.
    fn blocks(&self, full: &Workspace, skip: usize, prompt: usize) -> Vec<Block> {
        #[allow(unused_mut)]
        let mut blocks = self.split(full, skip, prompt);
        #[cfg(feature = "prefill-fp16")]
        if let Some(added) = self.added {
            for Block { work, full: whole, .. } in &mut blocks {
                work.adds = if *whole { self.adds_in_full(full) } else { added.tails && work.storage_n % 64 == 0 };
            }
            // The first block of a group lends its norm to the others.
            let any = blocks.first().is_some_and(|block| block.work.adds);
            for block in &mut blocks {
                block.work.adds &= any;
                block.work.slot = if any { full.storage_n * HIDDEN * 4 } else { 0 };
            }
        }
        blocks
    }

    fn split(&self, full: &Workspace, skip: usize, prompt: usize) -> Vec<Block> {
        let mut blocks: Vec<Block> = Vec::new();
        let mut consumed = skip;
        let mut push = |work: Workspace, full: bool| {
            let positions = consumed..consumed + work.n;
            consumed += work.n;
            blocks.push(Block { work, positions, full });
            consumed
        };
        let mut done = skip;
        while done + full.n < prompt { done = push(full.clone(), true); }
        let rest = prompt.saturating_sub(1 + done);
        if self.one_tail && rest >= TILE && !split_tail() {
            // Each projection packs its weights only once for the rest.
            let mut work = full.tail(rest.next_multiple_of(TILE));
            work.n = rest;
            push(work, false);
            return blocks;
        }
        #[cfg(feature = "prefill-fp16")]
        if self.padded_tail && rest >= MIN_PADDED_TAIL {
            let mut work = full.tail(rest.next_multiple_of(2 * TILE).min(full.n));
            work.n = rest;
            push(work, false);
            if let Some(stretch) = self.stretch { blocks.retain(|block| block.positions.end <= stretch.end); }
            return blocks;
        }
        // The kernels of a full block write tiles of 64 positions. Padding keeps the bits of
        // the live ones, as in a padded rest of 16 to 31, which joins the block.
        #[cfg(feature = "prefill-fp16")]
        if self.padded_tiles && rest >= TILE {
            let live = if rest % TILE >= MIN_PADDED_TAIL { rest } else { rest / TILE * TILE };
            let mut work = full.tail(live.next_multiple_of(2 * TILE).min(full.n));
            work.n = live;
            push(work, false);
            if let Some(stretch) = self.stretch { blocks.retain(|block| block.positions.end <= stretch.end); }
            return blocks;
        }
        // Keep the remaining complete 32-position tiles in a single block
        // so each projection packs its weights only once for this tail.
        let tail = rest / TILE * TILE;
        if tail != 0 { done = push(full.tail(tail), false); }
        // The last partial tile uses the existing workspace. Projection
        // lanes do not exchange data across positions; stateful dispatches
        // and cache writes see only the live prefix, not its padding.
        let remaining = prompt.saturating_sub(1 + done);
        if remaining >= MIN_PADDED_TAIL && !legacy_tail() {
            debug_assert!(remaining < TILE);
            let mut work = full.tail(TILE);
            work.n = remaining;
            push(work, false);
        }
        #[cfg(feature = "prefill-fp16")]
        if let Some(stretch) = self.stretch { blocks.retain(|block| block.positions.end <= stretch.end); }
        blocks
    }

    /// Encode full blocks, retaining at least the last ID for greedy decode.
    /// With `head`, every block also catches the MTP head's cache up on its
    /// positions, in order; the caller feeds it the positions left.
    pub(crate) fn encode(&self,e:&mut impl PrefillEncoder,b:&Bindings,start:usize,
                         tokens:&[u32],head:Option<&HeadFeed>)->io::Result<usize> {
        self.encode_with_width(e,b,start,tokens,&self.widths[0],head,&Replay::default())
    }

    fn encode_with_width(&self,e:&mut impl PrefillEncoder,b:&Bindings,start:usize,
                         tokens:&[u32],full:&Workspace,head:Option<&HeadFeed>,replay:&Replay)->io::Result<usize> {
        if tokens.is_empty() { return Ok(0); }
        if replay.skip % full.n != 0 || replay.skip >= tokens.len() { return Err(unsupported()); }
        let blocks = self.blocks(full, replay.skip, tokens.len());
        let mut consumed = blocks.last().map_or(replay.skip, |block| block.positions.end);
        #[cfg(feature = "prefill-fp16")]
        let shared = e.shared_blocks();
        #[cfg(feature = "prefill-fp16")]
        let groups = groups(&blocks, shared.map_or(1, |(layout, _)| layout.count));
        #[cfg(not(feature = "prefill-fp16"))]
        let groups = blocks.chunks(1);
        let seat = |work: &Workspace| if self.seated { work.within(full) } else { work.clone() };
        for group in groups {
            #[cfg(feature = "prefill-fp16")]
            if let Some((layout, memory)) = shared.filter(|_| group.len() > 1) {
                let mut place = offset(memory, layout.blocks);
                let first = seat(&group[0].work);
                for (index, Block { work, positions, full }) in group.iter().enumerate() {
                    let beside = (index != 0).then(|| work.beside(place, &first, layout.turn));
                    e.record_block(beside.as_ref().and_then(|&(_, inputs)| inputs))?;
                    if index != 0 { place = offset(place, work.beside_len(layout.turn)); }
                    beside.as_ref().map_or(&first, |(work, _)| work)
                        .encode(e, b, start + positions.start, &tokens[positions.clone()], head, *full,
                            replay.copy_at(positions.end))?;
                }
                e.run_recorded()?;
                continue;
            }
            for Block { work, positions, full } in group {
                seat(work).encode(e, b, start + positions.start, &tokens[positions.clone()], head, *full, replay.copy_at(positions.end))?;
            }
        }
        // The next stretch goes on from here.
        #[cfg(feature = "prefill-fp16")]
        if self.leave_rest || self.stretch.is_some_and(|s| s.end < tokens.len()) { return Ok(consumed); }
        let small = seat(&self.widths[1]);
        while consumed + small.n < tokens.len() {
            small.encode(e, b, start + consumed, &tokens[consumed..consumed + small.n], head, false, None)?;
            consumed += small.n;
        }
        Ok(consumed)
    }
}

/// The part of every block that runs before the next block takes its turn.
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Turn {
    /// The work up to the next expansion. W holds one tensor, and each block
    /// has every plane of a workspace.
    Tensor,
    /// A layer. W holds all the tensors of one, and a block keeps only the
    /// planes that live between layers.
    Layer,
}

/// FP16 bytes of a layer's tensors beside the first feed-forward one, which
/// uses W: two feed-forward tensors, QKV, Z and the output projection.
#[cfg(feature = "prefill-fp16")]
pub(crate) const LAYER_BANK_BYTES: usize = 2 * HIDDEN * (2 * INTERMEDIATE + QKV + 2 * HIDDEN);

/// A part of an expanded tensor: 4,224 rows of 4,096 columns or 1,408 of
/// 12,288. Each part has whole tiles, so the products take one at a time.
#[cfg(feature = "prefill-fp16")]
pub(crate) const WEIGHT_PART_BYTES: usize = 33 << 20;

/// The bank of a layer in parts: three for each of two feed-forward tensors,
/// two for QKV and one for each other tensor.
#[cfg(feature = "prefill-fp16")]
const CUT_BANK_BYTES: usize = 10 * WEIGHT_PART_BYTES;

/// Q8_0 bytes of the largest tensor that packs beside the FP16 route.
#[cfg(feature = "prefill-fp16")]
pub(crate) const RANK_PACK_BYTES: usize = 2 * RANK * HIDDEN / 32 * 34;

/// Positions of a long prompt that run in one command, with the work space at
/// the ends of the caches after them.
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Stretch {
    /// The position after the last one, or the prompt's length.
    pub end: usize,
    /// Positions of a full block.
    pub width: usize,
    /// Blocks that share an expansion, at most.
    pub count: usize,
    /// Whether the expanded tensors are in parts.
    pub cut: bool,
}

/// The memory with which the blocks of a prompt share expansions.
#[cfg(feature = "prefill-fp16")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SharedLayout {
    pub(crate) count: usize,
    pub(crate) turn: Turn,
    /// Bytes for the expanded tensors of a layer, at the start.
    pub(crate) bank: usize,
    /// Where the planes of the further blocks start.
    pub(crate) blocks: usize,
    pub(crate) bytes: usize,
}

struct Block {
    work: Workspace,
    positions: std::ops::Range<usize>,
    full: bool,
}

/// The blocks that share expansions, `count` at a time. A padded last tile
/// needs little memory, so it joins the group before it.
#[cfg(feature = "prefill-fp16")]
fn groups(blocks: &[Block], count: usize) -> Vec<&[Block]> {
    let mut groups = Vec::new();
    let mut rest = blocks;
    while !rest.is_empty() {
        let mut size = count.max(1).min(rest.len());
        if rest.len() == size + 1 && rest[size].work.n < TILE { size += 1; }
        let (group, later) = rest.split_at(size);
        groups.push(group);
        rest = later;
    }
    groups
}

fn offset(s:Slice,bytes:usize)->Slice {Slice {byte_offset:s.byte_offset+bytes,..s}}

fn params<const N:usize>(words:[u32;N])->[u8;20] {
    assert!(N<=5);
    let mut bytes=[0;20];
    for (out,word) in bytes.chunks_exact_mut(4).zip(words) {out.copy_from_slice(&word.to_le_bytes());}
    bytes
}

fn unsupported()->io::Error {io::Error::other("Invalid blocked prefill layout")}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_embeddings_keep_live_rows_and_validate_the_table() {
        #[derive(Default)]
        struct Record(Vec<(Kernel,u32,u32,Vec<Slice>,Vec<u32>)>,usize);
        impl PrefillEncoder for Record {}
        impl Encoder for Record {
            fn dispatch(&mut self, k:Kernel, groups:u32, threads:u32, bindings:&[Slice],
                inline:Option<(usize,&[u8])>) -> io::Result<()>
            {
                let (index,bytes)=inline.unwrap();
                assert_eq!(index,bindings.len());
                let ids=bytes.chunks_exact(4).map(|id|u32::from_le_bytes(id.try_into().unwrap())).collect();
                self.0.push((k,groups,threads,bindings.to_vec(),ids));
                Ok(())
            }
            fn buffer_barrier(&mut self)->io::Result<()> { self.1+=1; Ok(()) }
        }
        let table=Slice{buffer:1,byte_offset:128};
        let weights=Slice{buffer:2,byte_offset:64};
        let max=crate::qwen35::VOCABULARY as u32-1;
        let mut ids=vec![0;515];
        ids[255]=max;
        ids[256]=11;
        ids[514]=max;
        let w=Workspace::new(9,ids.len(),true);
        for norm in [Some(weights),None] {
            let mut r=Record::default();
            w.embed(&mut r,&EmbeddingTable::resident(table),&ids,norm).unwrap();
            assert_eq!((r.0.len(),r.1),(3,1));
            for (i,(k,g,t,b,data)) in r.0.into_iter().enumerate() {
                let start=i*256;
                let tokens=&ids[start..ids.len().min(start+256)];
                assert_eq!(data,tokens);
                if norm.is_some() {
                    assert_eq!((k,g,t),(Kernel::PrefillEmbedNorm,tokens.len() as u32,256));
                    assert_eq!(b,[table,w.hidden.at(start),weights,w.norm.at(start)]);
                } else {
                    assert_eq!((k,g,t),(Kernel::PrefillEmbed,tokens.len() as u32*32,128));
                    assert_eq!(b,[table,w.hidden.at(start)]);
                }
            }
        }
        let mut r=Record::default();
        ids[514]=max+1;
        assert_eq!(w.embed(&mut r,&EmbeddingTable::resident(table),&ids,None).unwrap_err().kind(),io::ErrorKind::InvalidInput);
        ids[514]=0;
        let overflow=Slice{byte_offset:usize::MAX,..table};
        assert_eq!(w.embed(&mut r,&EmbeddingTable::resident(overflow),&ids,None).unwrap_err().kind(),io::ErrorKind::InvalidInput);
        assert!(r.0.is_empty());
    }

    #[cfg(feature="prefill-hybrid")]
    #[test]
    fn wide_hybrid_plan_fits_every_complete_tail_tile() {
        for width in [1024,2048,4096] {
            let p=Plan::new(9,true);
            let small=p.bytes();
            let p=p.with_wide_hybrid(width);
            assert_eq!(p.widths[0].n,512);
            assert!(p.has_wide_hybrid(width) && !p.has_wide_hybrid(width/2));
            assert_eq!(p.widest(),width);
            assert_eq!(p.bytes(),Workspace::new(9,width,true).len);
            assert!(p.bytes()>small);
            for n in (32..width).step_by(32) {
                assert!(Workspace::new(9,n,true).len<=p.bytes());
            }
        }
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    fn a_padded_tail_takes_every_position_after_the_full_blocks() {
        let mut plan = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
        (plan.leave_rest, plan.padded_tail) = (true, true);
        for prompt in 2050..=2 * HALF_FULL_WIDTH + 80 {
            let blocks = plan.blocks(plan.full_for(prompt), 0, prompt);
            let rest = (prompt - 2) % HALF_FULL_WIDTH + 1;
            let end = blocks.last().unwrap().positions.end;
            assert_eq!(blocks.iter().map(|b| b.positions.len()).sum::<usize>(), end);
            if rest < MIN_PADDED_TAIL {
                // The pass at the end holds the rest and the last position.
                assert!(blocks.last().unwrap().full && prompt - end == rest + 1);
                continue;
            }
            let tail = &blocks.last().unwrap().work;
            assert_eq!((prompt - end, tail.n), (1, rest));
            assert!(tail.storage_n % 64 == 0 && tail.storage_n >= rest && tail.storage_n <= HALF_FULL_WIDTH && tail.len <= plan.bytes());
        }
        plan.padded_tail = false;
        let last = |prompt| plan.blocks(plan.full_for(prompt), 0, prompt).last().unwrap().positions.end;
        assert_eq!([last(10_000), last(20_000)], [9_984, 19_999]);
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    fn padded_tiles_leave_the_same_positions_to_the_steps() {
        let usual = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
        let mut plan = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
        plan.padded_tiles = true;
        for prompt in (300..=600).chain(2050..=2 * HALF_FULL_WIDTH + 80).chain([30_000, 80_000]) {
            let blocks = |plan: &Plan| plan.blocks(plan.full_for(prompt), 0, prompt);
            let (before, after) = (blocks(&usual), blocks(&plan));
            assert_eq!(before.last().unwrap().positions.end, after.last().unwrap().positions.end, "{prompt}");
            let last = &after.last().unwrap().work;
            if (prompt - 1) % plan.full_for(prompt).n < TILE { continue; }
            assert!(last.storage_n % 64 == 0 && (0..64).contains(&(last.storage_n - last.n)), "{prompt}");
            assert!(last.storage_n <= HALF_FULL_WIDTH && last.len <= plan.bytes(), "{prompt}");
        }
        // 41 tiles after 14 full blocks, and a rest of 15.
        let blocks = plan.blocks(plan.full_for(30_000), 0, 30_000);
        assert_eq!((blocks.len(), blocks[14].work.n, blocks[14].work.storage_n), (15, 1_312, 1_344));
    }

    #[cfg(feature="prefill-hybrid")]
    #[test]
    fn only_the_fp16_route_widens_and_only_for_a_prompt_that_fills_the_wide_block() {
        assert_eq!(auto_width(50_000,false),1024);
        assert_eq!(auto_width(2048,true),1024);
        assert_eq!(auto_width(2049,true),2048);
        assert_eq!(auto_width(50_000,true),2048);
    }

    #[test]
    fn smaller_blocks_fit_the_reused_workspace_with_aligned_slices() {
        let p=Plan::new(9,false);
        for w in p.widths.into_iter().chain((32..512).step_by(32).map(|n| Workspace::new(9,n,false))) {
            assert_eq!(w.packed.buffer,9);
            assert_eq!(w.packed.byte_offset%256,0);
            assert_eq!(w.len,w.packed.byte_offset+HIDDEN*INTERMEDIATE/32*34);
            assert!(w.len<=Workspace::new(9,512,false).len);
        }
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;
    use std::ops::Range;

    #[test]
    #[cfg(feature = "prefill-fp16")]
    fn blocks_that_share_expansions_cover_the_prompt_in_separate_memory() {
        let base = Slice { buffer: 11, byte_offset: 0 };
        for compact in [false, true] {
            let mut plan = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
            if compact { plan.wide_hybrid = Some(Workspace::for_prepared(9, HALF_FULL_WIDTH, true)); }
            for prompt in [257, 497, 500, 2049, 3000, 4097, 6145, 10_000, 10_017] {
                for one_tail in [false, true] {
                    plan.one_tail = one_tail;
                    let blocks = plan.blocks(plan.full_for(prompt), 0, prompt);
                    let mut position = 0;
                    for block in &blocks {
                        assert_eq!((block.positions.start, block.positions.len()), (position, block.work.n));
                        position = block.positions.end;
                    }
                    assert!((1..=MIN_PADDED_TAIL).contains(&(prompt - position)), "{prompt}");
                    for count in 1..=8 {
                        let groups = groups(&blocks, count);
                        assert_eq!(groups.iter().map(|group| group.len()).sum::<usize>(), blocks.len());
                        let Some(layout) = plan.shared_layout(0, prompt, count, compact) else {
                            assert!(groups.iter().all(|group| group.len() == 1));
                            continue;
                        };
                        let mut widest = 0;
                        for group in groups {
                            let first = &group[0].work;
                            let mut place = offset(base, layout.blocks);
                            for block in &group[1..] {
                                let (work, inputs) = block.work.beside(place, first, layout.turn);
                                let end = place.byte_offset + block.work.beside_len(layout.turn);
                                let own = [work.hidden, work.norm];
                                let rest = [work.projected, work.gate, work.up, work.qkv, work.z, work.mixed, work.key,
                                    work.value, work.alpha, work.beta, work.gates];
                                let planes = own.iter().chain(if layout.turn == Turn::Tensor { &rest[..] } else { &[] });
                                for &plane in planes {
                                    let range = extent(plane, work.storage_n);
                                    assert!(plane.slice.buffer == base.buffer && range.start >= place.byte_offset
                                        && range.end <= inputs.map_or(end, |x| x.byte_offset), "{prompt} {count}");
                                }
                                assert!(!extent(work.hidden, work.storage_n).contains(&work.norm.slice.byte_offset));
                                if layout.turn == Turn::Layer {
                                    // What the first block keeps between layers is out of reach.
                                    assert!(work.storage_n <= first.storage_n);
                                    let live = extent(first.norm, first.storage_n).end;
                                    assert!(rest.iter().all(|p| p.slice.buffer == 9 && p.slice.byte_offset >= live));
                                }
                                assert_eq!(work.packed.buffer, 9);
                                // Rank weights pack while the first block still holds its mixer planes.
                                for plane in [first.hidden, first.norm, first.qkv, first.z, first.mixed, first.key, first.value,
                                    first.alpha, first.beta, first.gates] {
                                    assert!(extent(plane, first.storage_n).end <= first.packed.byte_offset);
                                }
                                place = offset(base, end);
                            }
                            widest = widest.max(place.byte_offset);
                        }
                        assert_eq!(layout.bytes, widest);
                    }
                }
            }
        }
        let layout = |prompt, count| Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH).shared_layout(0, prompt, count, false);
        // The blocks that a resumed prompt skips need no memory.
        let resumed = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
        assert!(resumed.shared_layout(8192, 10_000, 8, false).is_none());
        assert!(resumed.shared_layout(4096, 10_000, 8, false).unwrap().bytes < resumed.shared_layout(0, 10_000, 8, false).unwrap().bytes);
        assert!(layout(2049, 2).is_none());
        let counts = |tight| [257, 7168, 7169, 32_000, 32_001, 89_999, 90_000, 262_144].map(|n| auto_shared_blocks(n, tight));
        assert_eq!(counts(false), [4, 4, 4, 4, 4, 4, 8, 8]);
        assert_eq!(counts(true), [4, 4, 3, 3, 4, 4, 6, 6]);
        let more = |tight| [257, 9_999, 10_000, 32_000, 50_000, 50_001, 90_000].map(|n| more_shared_blocks(n, tight));
        assert_eq!(more(false), [None, None, Some(8), Some(8), Some(8), None, None]);
        assert_eq!(more(true), [None; 7]);
        assert!([10_000, 17_000, 50_000].iter()
            .all(|&n| layout(n, 8).unwrap().bytes - layout(n, auto_shared_blocks(n, false)).unwrap().bytes <= 256 << 20));
        let bytes = |prompt, tight| layout(prompt, auto_shared_blocks(prompt, tight)).unwrap().bytes;
        assert_eq!(bytes(9313, false) - bytes(9313, true), 64 << 20);
        assert_eq!(bytes(97_452, false) - bytes(97_452, true), 128 << 20);
        assert!((6146..=7168).all(|n| bytes(n, true) <= bytes(9313, true) + (32 << 20)));
        assert!([2049, 3000, 10_000, 17_000, 89_999].iter()
            .all(|&n| layout(n, auto_shared_blocks(n, false)).map_or(0, |l| l.bytes) <= 512 << 20));
        assert_eq!(layout(4097, 2).unwrap().turn, Turn::Tensor);
        assert_eq!(layout(10_000, 4).unwrap().turn, Turn::Layer);
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    fn blocks_that_add_their_residuals_keep_one_plane_between_layers() {
        let base = Slice { buffer: 11, byte_offset: 0 };
        let usual = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
        for (tails, padded) in [(false, false), (true, false), (true, true)] {
            let mut plan = Plan::new(9, true).with_wide_hybrid(HALF_FULL_WIDTH);
            plan.added = Some(Added { tails });
            (plan.leave_rest, plan.padded_tail) = (padded, padded);
            for prompt in [8_193, 10_000, 10_017, 30_000, 50_000, 100_000] {
                for count in [3, 4, 6, 8] {
                    let layout = plan.shared_layout(0, prompt, count, false).unwrap();
                    let before = usual.shared_layout(0, prompt, count, false).unwrap();
                    if layout.turn != Turn::Layer { continue; }
                    // More blocks share only where they take no more memory. A
                    // narrow block still takes a whole plane.
                    assert!(layout.count == count || layout.bytes <= before.bytes, "{prompt} {count}");
                    assert!(layout.bytes < before.bytes + (32 << 20), "{prompt} {count}");
                    if padded && prompt >= 50_000 { assert_eq!(layout.count, 2 * count - 1); }
                    if prompt >= 50_000 { assert!(layout.count >= 2 * count - 2, "{prompt} {count} {}", layout.count); }
                    let mut ends = Vec::new();
                    for piece in plan.shared_pieces(prompt, &layout) { ends.push(ends.last().unwrap_or(&0) + piece); }
                    assert_eq!(ends.last(), Some(&layout.bytes));
                    let blocks = plan.blocks(plan.full_for(prompt), 0, prompt);
                    for group in groups(&blocks, layout.count) {
                        let first = &group[0].work;
                        assert!(first.adds || group[1..].iter().all(|block| !block.work.adds));
                        let mut place = offset(base, layout.blocks);
                        for block in &group[1..] {
                            let (work, _) = block.work.beside(place, first, Turn::Layer);
                            assert_eq!(work.adds, work.norm.slice.buffer == 9);
                            for plane in [work.hidden, work.norm].into_iter().filter(|p| p.slice.buffer == 11) {
                                let range = extent(plane, work.storage_n);
                                assert!(range.start >= place.byte_offset
                                    && range.end <= place.byte_offset + block.work.beside_len(Turn::Layer));
                                assert!(ends.iter().all(|&end| end <= range.start || end >= range.end), "{prompt} {count}");
                            }
                            place = offset(place, block.work.beside_len(Turn::Layer));
                        }
                        assert!(place.byte_offset <= layout.bytes);
                    }
                }
            }
        }
    }

    fn extent(plane: Plane, n: usize) -> Range<usize> {
        plane.slice.byte_offset..plane.slice.byte_offset + plane.stride * 4 * n
    }

    fn disjoint(w: &Workspace, planes: &[Plane]) -> bool {
        let mut ranges: Vec<_> = planes.iter().map(|&p| extent(p, w.storage_n)).collect();
        ranges.push(w.packed.byte_offset..w.packed.byte_offset + HIDDEN * INTERMEDIATE / 32 * 34);
        ranges.sort_unstable_by_key(|r| r.start);
        ranges.iter().all(|r| r.start % 256 == 0 && r.end <= w.len)
            && ranges.windows(2).all(|p| p[0].end <= p[1].start)
    }

    fn mixers(w: &Workspace) -> bool {
        disjoint(w, &[w.hidden, w.norm, w.projected, w.qkv, w.z, w.alpha, w.beta, w.gates, w.mixed])
            && disjoint(w, &[w.hidden, w.norm, w.projected, w.qkv, w.key, w.value, w.mixed])
    }

    fn feed(w: &Workspace) -> bool {
        let concat = Plane { stride: 2 * HIDDEN, ..w.gate };
        disjoint(w, &[w.hidden, w.norm, concat, w.projected])
            && disjoint(w, &[w.projected, w.mixed, w.key, w.value, w.qkv])
    }

    #[cfg(all(feature = "prefill-fp16", feature = "sequences"))]
    #[test]
    fn recurrent_source_requires_exact_live_layout_without_packed_overlap() {
        let mut work = Workspace::new(0, HALF_FULL_WIDTH, true);
        let packed = work.packed;
        assert_eq!(work.recurrent_source(), Some(work.qkv.slice));
        work.len = packed.byte_offset;
        assert_eq!(work.recurrent_source(), Some(work.qkv.slice));
        work.n -= 64;
        assert!(work.recurrent_source().is_none());
        work.n += 64;
        work.storage_n += 32;
        assert!(work.recurrent_source().is_none());
        work.storage_n -= 32;
        work.alpha.stride += 64;
        assert!(work.recurrent_source().is_none());
        work.alpha.stride -= 64;
        work.z.slice.buffer += 1;
        assert!(work.recurrent_source().is_none());
        work.z.slice.buffer -= 1;
        work.gates.slice.byte_offset = usize::MAX;
        assert!(work.recurrent_source().is_none());
        assert!(Workspace::new_disjoint(0, HALF_FULL_WIDTH, true).recurrent_source().is_none());
        // A last block that fills tiles of 64, by itself and in the pieces of a full one.
        let full = Workspace::new(0, HALF_FULL_WIDTH, true);
        for rows in [64, 1_024, 1_792] {
            let tail = full.tail(rows);
            assert_eq!(tail.recurrent_source(), Some(tail.qkv.slice), "{rows}");
            assert_eq!(tail.within(&full).recurrent_source(), Some(full.qkv.slice), "{rows}");
            // Beside a full block it has the places of that one.
            let beside = tail.beside(Slice { buffer: 1, byte_offset: 0 }, &full, Turn::Layer).0;
            assert_eq!((beside.recurrent_source(), beside.rank_rows()), (Some(full.qkv.slice), HALF_FULL_WIDTH), "{rows}");
            assert_eq!(tail.rank_rows(), rows);
        }
        // Tiles of 32 leave the last 64 half empty.
        let mut padded = full.tail(1_344);
        padded.n = 1_312;
        assert_eq!(padded.within(&full).recurrent_source(), Some(full.qkv.slice));
        padded.n = 1_280;
        assert!(padded.recurrent_source().is_none() && full.tail(1_760).recurrent_source().is_none());
    }

    #[test]
    fn every_plane_of_a_seated_block_stays_in_one_piece() {
        for (wide, wide_rows) in [512, 1024, 2048].into_iter().flat_map(|n| [(n, true), (n, false)]) {
            let full = Workspace::new(9, wide, wide_rows);
            assert!(full.in_pieces());
            let mut at = 0;
            let pieces = full.pieces().map(|len| { at += len; at - len..at });
            assert_eq!(at, full.len);
            for n in std::iter::once(4).chain((32..=wide).step_by(32)) {
                let own = Workspace::new(9, n, wide_rows);
                let w = own.within(&full);
                let concat = |w: &Workspace| Plane { stride: 2 * HIDDEN, ..w.gate };
                let planes = |w: &Workspace| [w.hidden, w.norm, w.projected, w.gate, w.up, w.qkv, w.z, w.mixed, w.key,
                    w.value, w.alpha, w.beta, w.gates, concat(w)];
                for plane in planes(&w) {
                    let used = extent(plane, n);
                    assert!(pieces.iter().any(|p| p.start <= used.start && used.end <= p.end), "{wide} {n}");
                }
                assert_eq!(w.packed.byte_offset..w.len, pieces[5]);
                // Planes share memory exactly where they did.
                for (i, j) in (0..14).flat_map(|i| (0..i).map(move |j| (i, j))) {
                    let meet = |p: [Plane; 14]| {
                        let (a, b) = (extent(p[i], n), extent(p[j], n));
                        a.start < b.end && b.start < a.end
                    };
                    assert_eq!(meet(planes(&w)), meet(planes(&own)), "{wide} {n} {i} {j}");
                }
            }
        }
    }

    fn ffn(w: &Workspace) -> bool {
        disjoint(w, &[w.hidden, w.norm, w.projected, w.gate, w.up])
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    fn prepared_full_block_fits_mixer_and_both_ffns_in_307_mib() {
        let bytes = 307 * 1024 * 1024;
        let work = Workspace::for_prepared(9, HALF_FULL_WIDTH, true);
        let packed = work.packed.byte_offset..work.len;
        assert!(packed.end <= bytes, "prepared full FP16/FP32 projections must fit the 307 MiB owner");
        assert_eq!(packed.end - packed.start, HIDDEN * INTERMEDIATE / 32 * 34);
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    fn compact_phase_layout_keeps_all_live_ranges_disjoint() {
        let widest = Workspace::for_prepared(9, HALF_FULL_WIDTH, true);
        for n in (32..=HALF_FULL_WIDTH).step_by(32) {
            let w = widest.tail(n);
            let block_bytes = HIDDEN * n * size_of::<f32>();
            let old = Workspace::new(9, n, true);
            let shifted = old.len > widest.len;
            assert_eq!(w.compact_ffn, shifted);
            assert_eq!(w.packed.byte_offset, old.packed.byte_offset - usize::from(shifted) * block_bytes);
            assert!(w.len <= widest.len);
            assert_eq!(w.len, old.len - usize::from(shifted) * block_bytes);
            assert_eq!(w.qkv.slice, old.qkv.slice);
            assert_eq!(w.z.slice, old.z.slice);
            assert_eq!(w.mixed.slice, old.mixed.slice);
            assert!(mixers(&w));
            assert!(feed(&w));

            let (gate, up, shift_ffn) = w.ffn_planes(false);
            assert_eq!(shift_ffn, shifted);
            assert_eq!(gate.slice.byte_offset, if shifted { 5 } else { 3 } * block_bytes);
            assert_eq!(up.slice.byte_offset, if shifted { 2 } else { 6 } * block_bytes);
            assert!(disjoint(&w, &[w.hidden, w.norm, gate, up]));
            assert!(disjoint(&w, &[w.hidden, gate, up]));
            assert!(disjoint(&w, &[w.hidden, gate, w.projected]));
            assert_eq!(up.slice == w.projected.slice, shifted);

            let (gate, up, shifted) = w.ffn_planes(true);
            assert!(!shifted);
            assert_eq!(gate.slice, old.gate.slice);
            assert_eq!(up.slice, old.up.slice);
            assert!(extent(up, n).end <= w.len);
            assert!(extent(w.projected, n).end <= extent(gate, n).start);
            assert!(extent(gate, n).end <= extent(up, n).start);
            assert_eq!(w.packed.byte_offset + HIDDEN * INTERMEDIATE / 32 * 34, w.len);
        }
        let padded = widest.tail(32);
        assert!(!padded.compact_ffn && padded.len <= widest.len);
        assert!(!widest.tail(4).compact_ffn);
        assert!(!Workspace::for_prepared(9, 4096, true).compact_ffn);
    }

    #[test]
    fn mixer_planes_share_only_dead_ffn_storage_at_every_physical_width() {
        for wide in [false, true] {
            for n in std::iter::once(4).chain((32..=4096).step_by(32)) {
                let w = Workspace::new(9, n, wide);
                assert_eq!(w.qkv.slice, w.gate.slice);
                assert_eq!(w.mixed.slice, w.up.slice);
                assert!(mixers(&w) && ffn(&w) && feed(&w), "overlap at {n}, wide={wide}");
                assert!(extent(w.z, n).end <= extent(w.gate, n).end);
                assert!(extent(w.gates, n).end <= extent(w.up, n).end);
                let packed = HIDDEN * INTERMEDIATE / 32 * 34;
                assert_eq!(w.len, (3 * HIDDEN + 2 * INTERMEDIATE) * 4 * n + packed);
                #[cfg(feature = "sequences")]
                assert!(w.len >= crate::first_projection::CACHE_BYTES);

            }
        }
        let mut tail = Workspace::new(9, 32, true);
        let full = tail.len;
        for live in 16..32 {
            tail.n = live;
            assert_eq!(tail.len, full);
            assert!(mixers(&tail) && ffn(&tail) && feed(&tail));
        }
    }

    #[cfg(feature = "prefill-fp16")]
    #[test]
    fn device_query_sidecar_reuses_only_dead_full_attention_storage() {
        let mut work = Workspace::new(9, HALF_FULL_WIDTH, true);
        let sidecar = work.device_query_panel(true, false).unwrap();
        let mib = 1024 * 1024;
        assert_eq!(sidecar, work.z.slice);
        assert_eq!(sidecar.byte_offset, 160 * mib);
        let active = sidecar.byte_offset..sidecar.byte_offset + HALF_FULL_WIDTH * HIDDEN * 2;
        for plane in [work.hidden, work.norm, work.projected, work.qkv, work.mixed, work.key, work.value] {
            let other = extent(plane, work.storage_n);
            assert!(active.start >= other.end || active.end <= other.start);
        }
        assert_eq!(work.len, 339 * mib);
        assert!(work.device_query_panel(false, false).is_none());
        assert!(work.device_query_panel(true, true).is_none());
        work.n -= 1;
        assert!(work.device_query_panel(true, false).is_none());
        // A narrower block packs in the same dead plane.
        for n in [512, 1024, 1792] {
            let narrow = Workspace::new(9, n, true).within(&Workspace::new(9, HALF_FULL_WIDTH, true));
            let packed = narrow.device_query_panel(false, false).unwrap();
            assert_eq!(packed, narrow.qkv.at(n));
            assert!(packed.byte_offset + n * HIDDEN * 2 <= narrow.mixed.slice.byte_offset);
            let full = Workspace::new(9, HALF_FULL_WIDTH, true);
            let beside = narrow.beside(Slice { buffer: 1, byte_offset: 0 }, &full, Turn::Layer).0;
            assert_eq!(beside.device_query_panel(false, false), Some(full.z.slice));
        }
        work.n += 1;
        work.z.slice = work.qkv.slice;
        assert!(work.device_query_panel(true, false).is_none());
        work.z.slice = Slice { buffer: 0, byte_offset: 0 };
        assert!(work.device_query_panel(true, false).is_none());
        for too_small in [1, 2048, 2049, 4095, 4096] {
            assert!(!device_query_capacity(too_small));
        }
        assert!(device_query_capacity(4097));
        assert!(device_query_capacity(51_200));
        assert!(Workspace::new(9, 4096, true).device_query_panel(true, false).is_none());
        assert!(Workspace::new_disjoint(9, HALF_FULL_WIDTH, true).device_query_panel(true, false).is_none());
    }

    #[test]
    fn overlap_checker_rejects_mixer_and_ffn_planes_poisoned_with_live_aliases() {
        let mut w = Workspace::new(9, 2048, true);
        assert!(mixers(&w) && ffn(&w) && feed(&w));
        w.z.slice = w.qkv.slice;
        assert!(!mixers(&w));
        w.up.slice = w.gate.slice;
        assert!(!ffn(&w));
        w.key.slice = w.mixed.slice;
        assert!(!feed(&w));
    }

    /// Every dispatch of a prompt path, and nothing executed.
    #[cfg(all(feature = "speculative", feature = "prefill-hybrid"))]
    #[derive(Default)]
    struct Trace(Vec<(Kernel, u32, u32, Vec<Slice>, Vec<u8>)>);
    #[cfg(all(feature = "speculative", feature = "prefill-hybrid"))]
    impl PrefillEncoder for Trace {}
    #[cfg(all(feature = "speculative", feature = "prefill-hybrid"))]
    impl Encoder for Trace {
        fn dispatch(&mut self, k: Kernel, groups: u32, threads: u32, bindings: &[Slice],
            inline: Option<(usize, &[u8])>) -> io::Result<()>
        {
            self.0.push((k, groups, threads, bindings.to_vec(), inline.map_or(Vec::new(), |(_, b)| b.to_vec())));
            Ok(())
        }
        fn buffer_barrier(&mut self) -> io::Result<()> { Ok(()) }
    }

    #[cfg(all(feature = "speculative", feature = "prefill-hybrid"))]
    #[test]
    fn a_resumed_prompt_dispatches_the_rest_of_the_whole_prompt() {
        let b = Bindings::new(&crate::test_directory::directory(), 8192, 2 * 1024 * 1024 * 1024).unwrap();
        let plan = Plan::new(90, true).with_wide_hybrid(2048);
        let ids: Vec<u32> = (0..6500).collect();
        let run = |ids: &[u32], replay: Replay| {
            let mut e = Trace::default();
            let consumed = plan.encode_hybrid(&mut e, &b, 0, ids, None, &replay).unwrap();
            (consumed, e.0)
        };
        let (consumed, whole) = run(&ids, Replay::default());
        for skip in [2048, 4096, 6144] {
            let (end, rest) = run(&ids, Replay { skip, copies: Vec::new() });
            assert_eq!(end, consumed);
            assert!(!rest.is_empty() && whole.ends_with(&rest));
            // The skipped part is what a shorter prompt runs before its tail.
            let (_, shorter) = run(&ids[..skip + 1], Replay::default());
            assert_eq!(whole.len(), shorter.len() + rest.len());
            assert!(whole.starts_with(&shorter));
        }
        for skip in [1024, 6500, 8192] {
            let replay = Replay { skip, copies: Vec::new() };
            assert!(plan.encode_hybrid(&mut Trace::default(), &b, 0, &ids, None, &replay).is_err());
        }
    }

    #[cfg(all(feature = "speculative", feature = "prefill-fp16"))]
    #[test]
    fn stretches_run_every_position_once_and_begin_like_the_whole_prompt() {
        let b = Bindings::new(&crate::test_directory::directory(), 8192, 2 * 1024 * 1024 * 1024).unwrap();
        let ids: Vec<u32> = (0..6500).collect();
        let run = |plan: &Plan, skip: usize| {
            let mut e = Trace::default();
            let consumed = plan.encode_hybrid(&mut e, &b, 0, &ids, None, &Replay { skip, copies: Vec::new() }).unwrap();
            (consumed, e.0)
        };
        let mut plan = Plan::new(90, true).with_wide_hybrid(2048);
        let (consumed, whole) = run(&plan, 0);
        let steps = |trace: &[(Kernel, u32, u32, Vec<Slice>, Vec<u8>)]| trace.iter().filter(|d| d.0 == Kernel::PrefillDeltaStep)
            .map(|d| u32::from_le_bytes(d.4[..4].try_into().unwrap()) as usize).sum::<usize>();
        let (mut from, mut positions) = (0, 0);
        for stretch in [Stretch { end: 4096, width: 2048, count: 8, cut: false }, Stretch { end: 6144, width: 1024, count: 2, cut: true },
            Stretch { end: 6500, width: 512, count: 4, cut: true }]
        {
            plan.set_stretch(Some(stretch), stretch.width);
            let (end, trace) = run(&plan, from);
            assert_eq!(end, stretch.end.min(consumed));
            assert!(from != 0 || whole.starts_with(&trace));
            positions += steps(&trace);
            from = end;
        }
        assert_eq!(positions, steps(&whole));
        plan.set_stretch(None, 2048);
        assert_eq!(run(&plan, 0).1, whole);
    }

    #[cfg(all(feature = "speculative", feature = "prefill-fp16"))]
    #[test]
    fn a_short_rest_after_the_tiles_is_left_to_the_pass_at_the_end() {
        let b = Bindings::new(&crate::test_directory::directory(), 8192, 2 * 1024 * 1024 * 1024).unwrap();
        for padded_tiles in [false, true] {
            for rest in 0..32 {
                // The last position is always a step.
                let ids: Vec<u32> = (0..2048 + 96 + rest + 1).collect();
                let run = |leave_rest: bool| {
                    let mut plan = Plan::new(90, true).with_wide_hybrid(2048);
                    (plan.leave_rest, plan.padded_tiles) = (leave_rest, padded_tiles);
                    let mut e = Trace::default();
                    (plan.encode_hybrid(&mut e, &b, 0, &ids, None, &Replay::default()).unwrap(), e.0)
                };
                let (usual, form) = (run(false), run(true));
                assert!(usual.1.starts_with(&form.1));
                if rest < 16 { assert_eq!(form.0, 2048 + 96); } else { assert!(form == usual); }
                assert!((1..=16).contains(&(ids.len() - form.0)), "{rest}");
            }
        }
    }

    #[cfg(all(feature = "speculative", feature = "prefill-hybrid"))]
    #[test]
    fn copies_hold_every_recurrent_range_at_the_end_of_their_block() {
        let b = Bindings::new(&crate::test_directory::directory(), 8192, 2 * 1024 * 1024 * 1024).unwrap();
        let plan = Plan::new(90, true).with_wide_hybrid(2048);
        let ids: Vec<u32> = (0..6500).collect();
        let run = |copies: Vec<(usize, Slice)>| {
            let mut e = Trace::default();
            plan.encode_hybrid(&mut e, &b, 0, &ids, None, &Replay { skip: 0, copies }).unwrap();
            e.0
        };
        let to = Slice { buffer: 91, byte_offset: 0 };
        let plain = run(Vec::new());
        let copied = run(vec![(4096, to)]);
        let copies: Vec<_> = copied.iter().filter(|d| d.0 == Kernel::SpecCopy).collect();
        assert_eq!(copies.len(), 48);
        assert_eq!(copied.iter().filter(|d| d.0 != Kernel::SpecCopy).cloned().collect::<Vec<_>>(), plain);
        // Each layer copies right after its own state update in the block that
        // ends there, so a block that runs beside it cannot have changed it.
        let steps: Vec<_> = copied.iter().enumerate().filter(|(_, d)| d.0 == Kernel::PrefillDeltaStep).collect();
        for (i, pair) in copies.chunks(2).enumerate() {
            let (at, step) = steps[24 + i];
            assert_eq!([&copied[at + 1], &copied[at + 2]], [pair[0], pair[1]]);
            assert_eq!(step.3[2], pair[1].3[0]);
        }
        let mut end = 0;
        for (d, range) in copies.iter().zip(b.workspace.reset_ranges()) {
            assert_eq!((d.3[0], d.3[1].buffer), (range.start, 91));
            assert!(d.3[1].byte_offset >= end);
            assert_eq!(u32::from_le_bytes(d.4[..].try_into().unwrap()) as usize * 16, range.byte_len);
            end = d.3[1].byte_offset + range.byte_len;
        }
        assert_eq!(end, recurrent_copy_bytes(&b));
    }
}
