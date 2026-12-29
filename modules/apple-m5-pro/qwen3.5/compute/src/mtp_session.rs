//! The MTP head on the GPU, next to a resident [`NativeModel`]: its own
//! weights and K/V cache in buffers of its own, the trunk's embedding, output
//! matrix and decode scratch borrowed. A child of `native_model`, so that it
//! encodes into the session's command buffers with the session's pipelines.
//!
//! Buffers. The head's buffer table follows the trunk's in every encoder it
//! uses: a head slice of buffer i binds as buffer `base + i`, `base` being the
//! trunk's buffer count at encoding time ([`crate::mtp::rebase`]).
//!
//! Scratch. Between two trunk steps the trunk's decode scratch is dead: the
//! next step writes every range before reading it. The head computes in it
//! (the normalized vector, Q/gate, mixed, projected, the attention partials,
//! the logits, the arg-max tiles and the `vocab-prune` arena past its norms)
//! and keeps in its own buffer only what must survive: its K/V cache, its
//! residual stream, its output row, the pending hidden state and its drafted
//! IDs. It never writes the trunk's hidden vector, recurrent state, K/V cache
//! or selected token, so drafting leaves the generated tokens unchanged.
//!
//! Positions. The head's cache slot for absolute position p is `p - origin`.
//! With origin 0 the head has seen every position; with origin P its cache
//! starts empty at position P. Rotation always uses the absolute position,
//! so scores are those of an engine whose head cache started at P.
use super::*;
use crate::{
    attention_dispatch::{self as attention, AttentionDispatch, AttentionPath, KvSharing},
    attention_inputs::{KvSlot, KV_FP16_ENABLED, ROTARY_PAIRS},
    embedding,
    embedding_table::DeviceRows,
    ffn::{self, FfnDispatch},
    metal::{
        project_q8, Encoder, Kernel, Q8Dispatch, ATTENTION_INPUTS_THREADGROUPS,
        ATTENTION_INPUTS_THREADS_PER_GROUP,
    },
    mtp::{self as head, rebase, DraftVocab, HeadPlan, BACKLOG_ROWS, MAX_DRAFT, MAX_VARIANTS},
    output::{self, OutputDispatch},
    qwen35::{VOCABULARY, WIDTH},
    residual_rms,
};
use std::{fs::File, path::Path};

extern "C" {
    fn lwie_metal_gpu_seconds(command: *const c_void) -> f64;
}

const EPSILON: f32 = 1e-6;
#[cfg(feature = "sequences")]
const PREPARED_VOCAB_PREFIX: u32 = 16_384;
const WIDTH_BYTES: usize = WIDTH as usize * size_of::<f32>();
const ROTATION_ROW_BYTES: usize = ROTARY_PAIRS * 2 * size_of::<f32>();

/// Offsets inside the `vocab-prune` arena and weights (see `vocab_prune.rs`).
#[cfg(feature = "vocab-prune")]
mod prune {
    pub const ROWS: usize = crate::qwen35::VOCABULARY as usize;
    pub const HIGH_BYTES: usize = ROWS * 128 * 18;
    const TILES: usize = ROWS.div_ceil(1024);
    pub const BOUNDS: usize = ROWS * 8;
    pub const PARTIAL: usize = ROWS * 12;
    pub const NORM: usize = ROWS * 16 + TILES * 32 + 32;
}

/// Where a token the head embeds comes from.
#[derive(Clone, Copy, Debug)]
pub enum Token {
    /// An ID the host knows.
    Host(u32),
    /// Four bytes on the GPU, as a slice of the encoder's buffer table.
    Device(Slice),
    /// The same, chosen by the previous draft.
    Drafted(Slice),
}

/// Arg-max of the first `rows` scores into `token`, ties to the smallest ID,
/// with the trunk's two reduction kernels. Ends behind a barrier.
fn encode_argmax(
    e: &mut impl Encoder,
    scores: Slice,
    tiles: Slice,
    token: Slice,
    rows: u32,
) -> io::Result<()> {
    let groups = rows.div_ceil(512);
    e.dispatch(
        Kernel::ArgmaxTiles,
        groups,
        128,
        &[scores, tiles],
        Some((2, &rows.to_le_bytes())),
    )?;
    e.buffer_barrier()?;
    e.dispatch(
        Kernel::ArgmaxFinal,
        1,
        128,
        &[tiles, token],
        Some((2, &groups.to_le_bytes())),
    )?;
    e.buffer_barrier()
}

fn bad(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

pub struct MtpHead {
    plan: HeadPlan,
    buffers: Vec<OwnedMetal>,
    attention: AttentionDispatch,
    ffn: FfnDispatch,
    output: OutputDispatch,
    eh_proj: Q8Dispatch,
    kv: Q8Dispatch,
    epsilon: [u8; 4],
    capacity: usize,
    origin: usize,
    variants: Vec<DraftVocab>,
    rows: Vec<Option<Q8Dispatch>>,
    /// Lazy catch-up: the first position whose K/V slot no catch-up has
    /// written yet, and the IDs the trunk kept from there on.
    caught: usize,
    backlog: Vec<u32>,
    /// Rows of the backlog ring in use: `BACKLOG_ROWS`, fewer in a test
    /// that forces the bound.
    ring: usize,
    /// The pending row still has to be copied into the backlog ring.
    seed: bool,
    /// The second submissions of the speculative loop, timed.
    pub(crate) clock: TailClock,
    /// Catch-ups the backlog ring's bound forced into a pass's buffer.
    clock_flushes: usize,
    /// What each sequence that is not selected keeps of the fields above
    /// (its origin and its lazy catch-up); its cache, pending row, drafted
    /// IDs and backlog ring are its own work ranges in the plan.
    parked: Vec<HeadSequence>,
    /// The selected sequence's draft vocabulary (`DraftVocab::Context`).
    subset: DraftSubset,
    /// The drafts being encoded take resident embedding rows whatever they
    /// choose, because [`Self::settle_drafts`] repeats those that lacked one.
    pub(crate) settles: bool,
    #[cfg(feature = "sequences")]
    prepared_vocab: Option<std::rc::Rc<()>>,
}

/// One sequence's host-side head state while another is selected.
#[derive(Clone, Debug, Default)]
struct HeadSequence {
    origin: usize,
    caught: usize,
    backlog: Vec<u32>,
    seed: bool,
    subset: DraftSubset,
}

/// A sequence's draft vocabulary for `DraftVocab::Context`: the token ID of
/// each gathered row in row order, which IDs it holds, and the fallback to
/// the full high-plane step once too many of the model's choices fell
/// outside it.
#[derive(Clone, Debug, Default)]
struct DraftSubset {
    ids: Vec<u32>,
    member: Vec<u64>,
    /// `EmbeddingTable::trims` when the list began: a later trim dropped rows.
    trims: usize,
    /// Proof that the local first rows were gathered in canonical order from
    /// this prepared model's immutable output. Private rows stay local.
    #[cfg(feature = "sequences")]
    canonical_vocab: Option<std::rc::Rc<()>>,
    /// Draft with `High(VOCABULARY)` instead (see `judge_vocab`).
    full: bool,
    /// In the current window: drafted proposals the passes judged, and the
    /// rejections whose model token was outside the subset then.
    judged: usize,
    outside: usize,
    /// Windows that drafted over the full vocabulary.
    full_windows: usize,
}

impl DraftSubset {
    fn holds(&self, id: u32) -> bool {
        self.member
            .get(id as usize / 64)
            .is_some_and(|w| w >> (id % 64) & 1 == 1)
    }
}

/// The window of judged drafts the rule of `judge_vocab` decides on, and
/// the share of them rejected at a token outside the subset above which the
/// next window drafts over the full vocabulary.
const SUBSET_JUDGED: usize = 64;
const SUBSET_OUTSIDE: f64 = 0.10;

/// Time spent on the speculative loop's second command buffers: how many
/// were sent, the CPU time encoding them, the wall time from commit to
/// completion, and the GPU time between the buffer's first and last work.
#[derive(Clone, Copy, Debug, Default)]
pub struct TailClock {
    pub submissions: usize,
    /// Submissions that repeated drafts after a token without a resident row.
    pub repeats: usize,
    pub encode_ms: f64,
    pub wait_ms: f64,
    pub gpu_ms: f64,
}

/// What one shadow step returns: the trunk's greedy token and, per
/// vocabulary variant, the head's draft of the tokens after it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Shadow {
    pub next: u32,
    pub drafts: Vec<Vec<u32>>,
}

/// One timed piece of the head's work, encoded alone in a command buffer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Part {
    /// A draft chain of `k` tokens with one vocabulary variant.
    Chain { variant: usize, k: usize },
    /// The input stage and the head's layer for one token, no vocabulary.
    Layer,
    /// One vocabulary step on the head's last output row.
    Vocab { variant: usize },
    /// The catch-up (input stage, K and V) of `rows` positions.
    CatchUp { rows: usize },
}

/// Refuses a head whose buffers do not fit beside those of the trunk.
fn check_memory(device: &OwnedMetal, trunk: &Bindings, plan: &HeadPlan) -> io::Result<()> {
    let needed = trunk
        .buffer_lengths()
        .iter()
        .map(|&n| n as u64)
        .sum::<u64>()
        + plan.resident_bytes();
    let recommended = unsafe { lwie_metal_working_set(device.0) };
    if recommended != 0 && needed > recommended {
        return Err(io::Error::other(format!(
            "LWIE with the MTP head needs {needed} resident bytes; Metal recommends at most {recommended}")));
    }
    Ok(())
}

impl MtpHead {
    /// Read the 15 head tensors from the GGUF at `path` into resident
    /// buffers sized for the model's context capacity, with the trunk's FFN
    /// layouts. Refuses a file without a valid head, naming the tensor, and a
    /// total that exceeds Metal's recommended working set.
    pub fn load(model: &NativeModel, path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut reader = io::BufReader::new(file);
        let directory = head::read_head(&mut reader, len)?;
        let layout = head::bind_head(&directory)?;
        let device = object(
            unsafe { lwie_metal_device() },
            "No Apple Silicon Metal device",
        )?;
        let limit = unsafe { lwie_metal_max_buffer(device.0) }.min(isize::MAX as usize);
        let capacity = model.bindings.workspace.capacity();
        let sequences = model.bindings.workspace.sequences();
        let plan = HeadPlan::with_sequences(&layout, capacity, limit, sequences)?;
        check_memory(&device, &model.bindings, &plan)?;
        let mut buffers = Vec::with_capacity(plan.buffer_lengths().len());
        for &len in plan.buffer_lengths() {
            buffers.push(object(
                unsafe { lwie_metal_shared_buffer(device.0, len) },
                "Couldn't allocate MTP head memory",
            )?);
        }
        let mut packed = Vec::new();
        for item in plan.uploads() {
            reader.seek(SeekFrom::Start(item.source_offset))?;
            let dest = buffer_bytes(&mut buffers, item.destination, item.byte_len)?;
            #[cfg(feature = "ffn-down-tile")]
            if item.tile_down {
                crate::weights::load_tiled_down(&mut reader, dest)?;
                continue;
            }
            if item.split_ffn {
                packed.resize(item.byte_len, 0);
                reader.read_exact(&mut packed)?;
                crate::weights::split_q8_planes(&packed, dest)?;
            } else {
                reader.read_exact(dest)?;
            }
        }
        let mut result = Self {
            plan,
            buffers,
            attention: AttentionDispatch::new(capacity, EPSILON)?,
            ffn: FfnDispatch::new()?,
            output: OutputDispatch::new()?,
            eh_proj: Q8Dispatch::new(WIDTH as usize, 2 * WIDTH as usize)?,
            kv: Q8Dispatch::new(crate::qwen35::KV_WIDTH as usize, WIDTH as usize)?,
            epsilon: EPSILON.to_le_bytes(),
            capacity,
            origin: 0,
            variants: Vec::new(),
            rows: Vec::new(),
            caught: 0,
            backlog: Vec::new(),
            ring: BACKLOG_ROWS,
            seed: false,
            clock: TailClock::default(),
            clock_flushes: 0,
            parked: vec![HeadSequence::default(); sequences],
            subset: DraftSubset::default(),
            settles: false,
            #[cfg(feature = "sequences")]
            prepared_vocab: None,
        };
        result.set_variants(&[DraftVocab::Exact])?;
        for s in (0..sequences).rev() {
            result.select(s)?;
            result.reset(0)?;
        }
        Ok(result)
    }

    /// Whether the head at `path`, the pass's scratch and the widest prompt
    /// arena fit Metal's recommended working set beside the model. Refuses a
    /// file without a valid head. Reads no tensor payload.
    #[cfg(all(feature = "speculative", feature = "prefill-fp16"))]
    pub fn fits<R: ModelSource>(model: &Planned<R>, path: impl AsRef<Path>) -> io::Result<bool> {
        Ok(model.speculation_fits(Self::plan(model, path)?.resident_bytes()))
    }

    /// Refuses the head at `path` where `enable_speculation` or `load` would,
    /// before the model reads its weights. Reads no tensor payload.
    pub fn check<R>(model: &Planned<R>, path: impl AsRef<Path>) -> io::Result<()> {
        let plan = Self::plan(model, path)?;
        let scratch = crate::speculate::Scratch::new(0, model.bindings.workspace.sequences()).len;
        check_scratch(&model.device, model.bytes, scratch)?;
        check_memory(&model.device, &model.bindings, &plan)
    }

    fn plan<R>(model: &Planned<R>, path: impl AsRef<Path>) -> io::Result<HeadPlan> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        let directory = head::read_head(io::BufReader::new(file), len)?;
        let layout = head::bind_head(&directory)?;
        let workspace = &model.bindings.workspace;
        HeadPlan::with_sequences(
            &layout,
            workspace.capacity(),
            model.limit,
            workspace.sequences(),
        )
    }

    /// The sequence the head acts on: its cache, pending row, drafted IDs,
    /// backlog and origin. Select it with the model's own sequence.
    pub fn selected(&self) -> usize {
        self.plan.selected()
    }

    /// Make `s` the sequence every method of the head acts on.
    pub fn select(&mut self, s: usize) -> io::Result<()> {
        let old = self.plan.selected();
        if s == old {
            return Ok(());
        }
        self.plan.select(s)?;
        let backlog = std::mem::take(&mut self.parked[s].backlog);
        let subset = std::mem::take(&mut self.parked[s].subset);
        self.parked[old] = HeadSequence {
            origin: self.origin,
            caught: self.caught,
            backlog: std::mem::replace(&mut self.backlog, backlog),
            seed: self.seed,
            subset: std::mem::replace(&mut self.subset, subset),
        };
        let next = &self.parked[s];
        (self.origin, self.caught, self.seed) = (next.origin, next.caught, next.seed);
        Ok(())
    }

    /// Extra resident bytes: weights, K/V cache and work ranges.
    pub fn resident_bytes(&self) -> u64 {
        self.plan.resident_bytes()
    }

    /// The vocabulary variants drafts are made with, one chain each.
    pub fn set_variants(&mut self, variants: &[DraftVocab]) -> io::Result<()> {
        if variants.is_empty() || variants.len() > MAX_VARIANTS {
            return Err(bad("One to four MTP vocabulary variants"));
        }
        let mut rows = Vec::with_capacity(variants.len());
        for &variant in variants {
            if matches!(variant, DraftVocab::High(_) | DraftVocab::Context(_))
                && !cfg!(feature = "vocab-prune")
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "The high-plane MTP vocabulary needs vocab-prune",
                ));
            }
            rows.push(match variant {
                DraftVocab::Rows(n) => Some(Q8Dispatch::new(n as usize, WIDTH as usize)?),
                _ => None,
            });
        }
        self.variants = variants.to_vec();
        self.rows = rows;
        Ok(())
    }

    pub fn variants(&self) -> &[DraftVocab] {
        &self.variants
    }

    /// Opt in to prepared high-plane scoring for two-sequence speculative
    /// generation with `Context(16_384)` on an M5 Pro using FP16 KV. Set the
    /// draft variant and enable model speculation first, then call this
    /// before feeding either sequence. This compiles two optional Metal
    /// pipelines without submitting a command. Returns false if unavailable;
    /// the original scorer stays usable. Success applies only to this head
    /// and model pair and survives their sequence resets.
    #[cfg(feature = "sequences")]
    pub fn prepare_vocab_scoring(&mut self, model: &mut NativeModel) -> bool {
        if self.uses_prepared_vocab(model) {
            return true;
        }
        if !KV_FP16_ENABLED
            || model.poisoned
            || model.sequences() != 2
            || self.parked.len() != 2
            || self.variants != [DraftVocab::Context(PREPARED_VOCAB_PREFIX)]
            || model.speculation.is_none()
            || model.bindings.vocab_prune.is_none()
            || (0..2).any(|s| model.position_of(s) != Some(0))
            || !unsafe { lwie_metal_is_m5_pro(model.device.0) }
        {
            return false;
        }
        let Some(identity) = (unsafe { model.pipelines.prepare_mtp_vocab(model.device.0) }) else {
            return false;
        };
        self.prepared_vocab = Some(identity.clone());
        true
    }

    #[cfg(feature = "sequences")]
    pub(crate) fn uses_prepared_vocab(&self, model: &NativeModel) -> bool {
        self.prepared_vocab
            .as_ref()
            .zip(model.pipelines.mtp_vocab_identity())
            .is_some_and(|(head, model)| std::rc::Rc::ptr_eq(head, model))
    }

    /// Choose the head's attention reader as the trunk's is chosen.
    pub fn set_attention_path(&mut self, path: AttentionPath) -> io::Result<()> {
        self.attention.set_attention_path(path)
    }
    pub fn set_kv_sharing(&mut self, policy: KvSharing) -> io::Result<()> {
        self.attention.set_kv_sharing(policy)
    }

    /// Start a new sequence whose head cache begins at absolute position
    /// `origin` (0: the head sees every position). Zeroes the pending hidden
    /// state, as the reference engine does before the first position. Call
    /// it with the model's own reset.
    pub fn reset(&mut self, origin: usize) -> io::Result<()> {
        if origin >= self.capacity {
            return Err(bad("MTP head origin outside the context"));
        }
        let work = *self.plan.work();
        buffer_bytes(&mut self.buffers, work.pending, WIDTH_BYTES)?.fill(0);
        buffer_bytes(&mut self.buffers, work.no_cutoff, 16)?.fill(0xff);
        self.origin = origin;
        #[cfg(feature = "sequences")]
        {
            self.subset.canonical_vocab = None;
        }
        Ok(())
    }

    fn slice(&self, local: Slice, base: usize) -> Slice {
        rebase(local, base)
    }

    fn at(slice: Slice, bytes: usize) -> Slice {
        Slice {
            byte_offset: slice.byte_offset + bytes,
            ..slice
        }
    }

    fn slot(&self, position: usize) -> io::Result<KvSlot> {
        let local = position
            .checked_sub(self.origin)
            .ok_or_else(|| bad("Position before the MTP head's origin"))?;
        KvSlot::new(local, self.capacity)
            .ok_or_else(|| bad("Position outside the MTP head's cache"))
    }

    /// Whether the selected sequence drafts among `subset.ids`, whose
    /// embedding rows `observe_vocab` holds, without a trim since the list began.
    fn drafts_listed(&self, b: &Bindings) -> bool {
        matches!(self.variants[..], [DraftVocab::Context(_)])
            && !self.subset.full
            && !self.subset.ids.is_empty()
            && self.subset.trims == b.embedding.trims()
    }

    /// Whether a draft may choose a token without a resident embedding row,
    /// which [`Self::settle_drafts`] then has to look for.
    fn drafts_open(&self, b: &Bindings) -> bool {
        self.settles && !self.drafts_listed(b)
    }

    /// Keep the hidden state of draft `index` of a chain of `k` where a later
    /// draft may have to be repeated from it. Its output row is written.
    fn encode_draft_row(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        index: usize,
        k: usize,
    ) -> io::Result<()> {
        if index + 1 >= k || !self.drafts_open(b) || !b.embedding.has_room() {
            return Ok(());
        }
        let k = self.plan.work();
        e.dispatch(
            Kernel::MtpCopy,
            32,
            128,
            &[self.slice(k.hidden_out, base), self.draft_row(base, index)],
            None,
        )
    }

    fn draft_row(&self, base: usize, index: usize) -> Slice {
        Self::at(
            self.slice(self.plan.work().draft_rows, base),
            index * WIDTH_BYTES,
        )
    }

    /// Embed the token and normalize both inputs to the head projection.
    fn encode_concat(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        token: Token,
        hidden: Slice,
        concat: Slice,
    ) -> io::Result<()> {
        let (w, k) = (self.plan.weights(), self.plan.work());
        let embedded = self.slice(k.embedding, base);
        match token {
            Token::Host(id) => embedding::encode(e, &b.embedding, embedded, id)?,
            Token::Device(id) | Token::Drafted(id) => {
                let listed =
                    matches!(token, Token::Drafted(_)) && (self.settles || self.drafts_listed(b));
                match b.embedding.device_rows(listed) {
                    DeviceRows::Whole(table) => {
                        e.dispatch(Kernel::MtpEmbed, 32, 128, &[table, id, embedded], None)?
                    }
                    DeviceRows::Held { rows, slots } => e.dispatch(
                        Kernel::MtpEmbedHeld,
                        32,
                        128,
                        &[rows, id, embedded, slots],
                        None,
                    )?,
                }
            }
        }
        e.buffer_barrier()?;
        residual_rms::encode(
            e,
            embedded,
            None,
            self.slice(w.enorm, base),
            concat,
            EPSILON,
        )?;
        residual_rms::encode(
            e,
            hidden,
            None,
            self.slice(w.hnorm, base),
            Self::at(concat, WIDTH_BYTES),
            EPSILON,
        )?;
        e.buffer_barrier()
    }

    /// Input stage: project the normalized embedding/hidden concatenation
    /// into the residual and normalize the residual in the trunk scratch.
    fn encode_input(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        token: Token,
        hidden: Slice,
    ) -> io::Result<()> {
        let (w, k) = (self.plan.weights(), self.plan.work());
        let concat = self.slice(k.concat, base);
        self.encode_concat(e, b, base, token, hidden, concat)?;
        let residual = self.slice(k.residual, base);
        project_q8(
            e,
            &self.eh_proj,
            self.slice(w.eh_proj, base),
            concat,
            residual,
        )?;
        e.buffer_barrier()?;
        residual_rms::encode(
            e,
            residual,
            None,
            self.slice(w.attn_norm, base),
            b.workspace.ffn().normalized,
            EPSILON,
        )?;
        e.buffer_barrier()
    }

    /// Catch-up after the input stage: K and V of `position` into the head's
    /// cache, K normalized and rotated, as the trunk's attention layers store
    /// them. The query heads are not projected; the preparation kernel
    /// normalizes whatever the Q/gate scratch holds and nothing reads it.
    fn encode_kv(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        position: usize,
    ) -> io::Result<()> {
        let (w, k) = (self.plan.weights(), self.plan.work());
        let slot = self.slot(position)?;
        let key = Self::at(self.slice(k.key_cache, base), slot.byte_offset);
        let value = Self::at(self.slice(k.value_cache, base), slot.byte_offset);
        let scratch = b
            .workspace
            .attention(3)
            .ok_or_else(|| bad("Layer 3 is not an attention layer"))?;
        let (key_projection, value_projection) = if KV_FP16_ENABLED {
            (scratch.output, scratch.mixed)
        } else {
            (key, value)
        };
        let normalized = b.workspace.ffn().normalized;
        project_q8(
            e,
            &self.kv,
            self.slice(w.k, base),
            normalized,
            key_projection,
        )?;
        project_q8(
            e,
            &self.kv,
            self.slice(w.v, base),
            normalized,
            value_projection,
        )?;
        e.buffer_barrier()?;
        let rotation = Self::at(b.workspace.rotation().start, position * ROTATION_ROW_BYTES);
        e.dispatch(
            Kernel::PrepareHeads,
            ATTENTION_INPUTS_THREADGROUPS,
            ATTENTION_INPUTS_THREADS_PER_GROUP,
            &[
                scratch.query_gate,
                key_projection,
                self.slice(w.q_norm, base),
                self.slice(w.k_norm, base),
                rotation,
            ],
            Some((5, &self.epsilon)),
        )?;
        e.buffer_barrier()?;
        #[cfg(feature = "kv-fp16")]
        if KV_FP16_ENABLED {
            e.dispatch(
                Kernel::PackKvF16,
                2,
                128,
                &[scratch.output, scratch.mixed, key, value],
                None,
            )?;
            e.buffer_barrier()?;
        }
        Ok(())
    }

    /// The head's decoder block after the input stage, at `position`:
    /// attention over the head's cache (writing its K/V slot), the residual,
    /// the SwiGLU FFN, the residual, then `RMSNorm·shared_head_norm` into the
    /// head's output row. Ends behind a barrier.
    fn encode_layer(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        position: usize,
    ) -> io::Result<()> {
        let (w, k) = (self.plan.weights(), self.plan.work());
        self.slot(position)?;
        let mut work = b
            .workspace
            .attention(3)
            .ok_or_else(|| bad("Layer 3 is not an attention layer"))?;
        work.key_cache = self.slice(k.key_cache, base);
        work.value_cache = self.slice(k.value_cache, base);
        work.rotation_table = Self::at(work.rotation_table, self.origin * ROTATION_ROW_BYTES);
        let weights = attention::Weights {
            query_gate: self.slice(w.q, base),
            key: self.slice(w.k, base),
            value: self.slice(w.v, base),
            query_norm: self.slice(w.q_norm, base),
            key_norm: self.slice(w.k_norm, base),
            output: self.slice(w.output, base),
        };
        self.attention
            .encode(e, &weights, &work, position - self.origin)?;
        let scratch = b.workspace.ffn();
        let residual = self.slice(k.residual, base);
        residual_rms::encode(
            e,
            residual,
            Some(scratch.projected),
            self.slice(w.post_attention_norm, base),
            scratch.normalized,
            EPSILON,
        )?;
        e.buffer_barrier()?;
        self.ffn.encode(
            e,
            &ffn::Weights {
                gate: self.slice(w.ffn_gate, base),
                up: self.slice(w.ffn_up, base),
                down: self.slice(w.ffn_down, base),
            },
            &scratch,
        )?;
        residual_rms::encode(
            e,
            residual,
            Some(scratch.projected),
            self.slice(w.shared_head_norm, base),
            self.slice(k.hidden_out, base),
            EPSILON,
        )?;
        e.buffer_barrier()
    }

    /// Choose a token from the head's output row with `variant`, into `token`.
    fn encode_vocab(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        variant: usize,
        token: Slice,
        _prepared_solo: bool,
    ) -> io::Result<()> {
        let k = self.plan.work();
        let scratch = b.workspace.output();
        let work = output::Workspace {
            normalized: self.slice(k.hidden_out, base),
            logits: scratch.logits,
            tiles: scratch.tiles,
            token,
        };
        match self
            .variants
            .get(variant)
            .copied()
            .ok_or_else(|| bad("No such MTP vocabulary variant"))?
        {
            DraftVocab::Exact => {
                #[cfg(feature = "vocab-prune")]
                if let Some(arena) = b.vocab_prune {
                    crate::vocab_prune::encode(e, b.output, &work, arena)?;
                    OutputDispatch::select(e, &work)?;
                    return e.buffer_barrier();
                }
                self.output.encode(e, b.output, &work)?;
                e.buffer_barrier()
            }
            DraftVocab::Rows(rows) => {
                #[cfg(feature = "vocab-prune")]
                if let Some(arena) = b.vocab_prune {
                    // Exact Q8_0 scores of the first rows: a NaN cutoff prunes none.
                    let high = Slice {
                        byte_offset: b.output.byte_offset + prune::HIGH_BYTES,
                        ..b.output
                    };
                    e.dispatch(
                        Kernel::VocabExactKept,
                        rows / 4,
                        128,
                        &[
                            b.output,
                            high,
                            work.normalized,
                            Self::at(arena, prune::BOUNDS),
                            self.slice(k.no_cutoff, base),
                            work.logits,
                        ],
                        None,
                    )?;
                    e.buffer_barrier()?;
                    return encode_argmax(e, work.logits, work.tiles, work.token, rows);
                }
                let shape = self.rows[variant]
                    .as_ref()
                    .ok_or_else(|| bad("Missing MTP row projection"))?;
                project_q8(e, shape, b.output, work.normalized, work.logits)?;
                e.buffer_barrier()?;
                encode_argmax(e, work.logits, work.tiles, work.token, rows)
            }
            DraftVocab::High(_rows) => {
                #[cfg(feature = "vocab-prune")]
                if let Some(arena) = b.vocab_prune {
                    let norm = Self::at(arena, prune::NORM);
                    let partial = Self::at(arena, prune::PARTIAL);
                    e.dispatch(Kernel::VocabNorm, 1, 128, &[work.normalized, norm], None)?;
                    e.buffer_barrier()?;
                    e.dispatch(
                        Kernel::VocabHigh,
                        _rows / 4,
                        128,
                        &[
                            b.output,
                            work.normalized,
                            arena,
                            partial,
                            Self::at(arena, prune::BOUNDS),
                            norm,
                        ],
                        None,
                    )?;
                    e.buffer_barrier()?;
                    return encode_argmax(e, partial, work.tiles, work.token, _rows);
                }
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "The high-plane MTP vocabulary needs vocab-prune",
                ))
            }
            DraftVocab::Context(_) => {
                #[cfg(feature = "vocab-prune")]
                if let Some(arena) = b.vocab_prune {
                    let all = VOCABULARY as u32;
                    let (weights, rows) = if self.subset.full || self.subset.ids.is_empty() {
                        (b.output, all)
                    } else {
                        (self.slice(k.vocab_rows, base), self.subset.ids.len() as u32)
                    };
                    let norm = Self::at(arena, prune::NORM);
                    let partial = Self::at(arena, prune::PARTIAL);
                    e.dispatch(Kernel::VocabNorm, 1, 128, &[work.normalized, norm], None)?;
                    e.buffer_barrier()?;
                    // Score complete SIMD groups, but only live rows can win.
                    // A reused head may still hold another request's rows in the padding.
                    #[cfg(feature = "sequences")]
                    let tuned =
                        _prepared_solo && variant == 0 && self.prepared_subset(&self.subset);
                    #[cfg(not(feature = "sequences"))]
                    let tuned = false;
                    #[cfg(feature = "sequences")]
                    if tuned {
                        e.dispatch(
                            Kernel::MtpHighSolo,
                            rows.div_ceil(16),
                            256,
                            &[weights, work.normalized, partial, norm],
                            Some((4, &rows.to_le_bytes())),
                        )?;
                    }
                    if !tuned {
                        e.dispatch(
                            Kernel::VocabHigh,
                            rows.div_ceil(4),
                            128,
                            &[
                                weights,
                                work.normalized,
                                arena,
                                partial,
                                Self::at(arena, prune::BOUNDS),
                                norm,
                            ],
                            None,
                        )?;
                    }
                    e.buffer_barrier()?;
                    encode_argmax(e, partial, work.tiles, work.token, rows)?;
                    if rows != all {
                        e.dispatch(
                            Kernel::MtpMap,
                            1,
                            32,
                            &[work.token, self.slice(k.vocab_ids, base)],
                            Some((2, &rows.to_le_bytes())),
                        )?;
                        e.buffer_barrier()?;
                    }
                    return Ok(());
                }
                Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "The per-request MTP vocabulary needs vocab-prune",
                ))
            }
        }
    }

    /// Start the selected sequence's draft vocabulary (`DraftVocab::Context`
    /// with N): the first N output rows, then every distinct token of
    /// `context`, gathered from the model's high planes into the sequence's
    /// own rows. Nothing to do for another variant.
    pub fn start_vocab(&mut self, model: &mut NativeModel, context: &[u32]) -> io::Result<()> {
        let Some(DraftVocab::Context(first)) = self.variants.first().copied() else {
            return Ok(());
        };
        self.subset = DraftSubset {
            member: vec![0; (VOCABULARY as usize).div_ceil(64)],
            trims: model.bindings.embedding.trims(),
            ..Default::default()
        };
        let low: Vec<u32> = (0..first).collect();
        self.observe_vocab(model, &low)?;
        self.observe_vocab(model, context)?;
        #[cfg(feature = "sequences")]
        if first == PREPARED_VOCAB_PREFIX
            && self.subset.ids.len() >= first as usize
            && self.uses_prepared_vocab(model)
        {
            self.subset.canonical_vocab = self.prepared_vocab.clone();
        }
        Ok(())
    }

    /// Add the IDs the selected sequence's subset does not hold yet, while
    /// it has room. Call between commands: the rows are written by the CPU.
    pub fn observe_vocab(&mut self, model: &mut NativeModel, ids: &[u32]) -> io::Result<()> {
        if !matches!(self.variants.first(), Some(DraftVocab::Context(_)))
            || self.subset.member.is_empty()
        {
            return Ok(());
        }
        let work = *self.plan.work();
        let listed = self.subset.ids.len();
        for &id in ids {
            if self.subset.ids.len() == head::CONTEXT_ROWS || u64::from(id) >= VOCABULARY {
                break;
            }
            if self.subset.holds(id) {
                continue;
            }
            let row = Slice {
                byte_offset: model.bindings.output.byte_offset + id as usize * head::HIGH_ROW_BYTES,
                ..model.bindings.output
            };
            let source = buffer_bytes(&mut model.buffers, row, head::HIGH_ROW_BYTES)?;
            let at = self.subset.ids.len();
            let dest = buffer_bytes(
                &mut self.buffers,
                Self::at(work.vocab_rows, at * head::HIGH_ROW_BYTES),
                head::HIGH_ROW_BYTES,
            )?;
            dest.copy_from_slice(source);
            buffer_bytes(&mut self.buffers, Self::at(work.vocab_ids, at * 4), 4)?
                .copy_from_slice(&id.to_le_bytes());
            self.subset.ids.push(id);
            self.subset.member[id as usize / 64] |= 1 << (id % 64);
        }
        model.bindings.embedding.hold(&self.subset.ids[listed..]);
        Ok(())
    }

    /// After a pass judged `carried` of the selected sequence's drafts and
    /// kept `keep - 1` of them, the model choosing `next` after the last
    /// kept: count a rejection at a token the subset did not hold (whichever
    /// vocabulary drafted). At the end of each window of `SUBSET_JUDGED`
    /// judged drafts, the next window drafts over the full vocabulary if more
    /// than `SUBSET_OUTSIDE` of this one's were such rejections, over the
    /// subset otherwise; the subset grows meanwhile. Call before
    /// `observe_vocab` adds `next`.
    pub fn judge_vocab(&mut self, carried: usize, keep: usize, next: u32) {
        let subset = &mut self.subset;
        if subset.member.is_empty() || carried == 0 {
            return;
        }
        subset.judged += carried.min(keep);
        if keep - 1 < carried && !subset.holds(next) {
            subset.outside += 1;
        }
        if subset.judged >= SUBSET_JUDGED {
            subset.full = subset.outside as f64 > SUBSET_OUTSIDE * subset.judged as f64;
            subset.full_windows += usize::from(subset.full);
            (subset.judged, subset.outside) = (0, 0);
        }
    }

    /// The selected sequence's draft vocabulary: rows held, and the windows
    /// that drafted over the full vocabulary.
    pub fn vocab_state(&self) -> (usize, usize) {
        (self.subset.ids.len(), self.subset.full_windows)
    }

    fn token_slot(&self, base: usize, variant: usize, index: usize) -> Slice {
        Self::at(
            self.slice(self.plan.work().tokens, base),
            (variant * MAX_DRAFT + index) * size_of::<u32>(),
        )
    }

    /// Draft `k` tokens after `anchor` with vocabulary `variant`.
    ///
    /// The caller has encoded, before this call and behind a buffer barrier:
    /// `anchor`, the token at absolute `position` (the trunk's selected token,
    /// on the host or in a four-byte device slice), and `hidden`, a row of
    /// 4,096 FP32 holding the trunk's final normalized hidden state (after
    /// `output_norm`) at `position - 1`, the position whose logits chose the
    /// anchor. The head's cache must hold every position from its origin to
    /// `position - 1` ([`Self::encode_catch_up`]). `hidden` may be the
    /// trunk's normalized scratch only if nothing has overwritten it since;
    /// [`Self::encode_keep`] keeps it in the head's pending row.
    ///
    /// It leaves, behind a barrier: draft i (i < k) in the head's token slot
    /// `(variant, i)` ([`Self::read_drafts`]), the head's K/V slots `position`
    /// to `position + k - 1` written (slot `position` with the same values a
    /// catch-up of the anchor writes; later ones are the drafts' own and are
    /// overwritten by the catch-up before any read), the head's output row
    /// holding the last draft's hidden state, and the trunk's scratch dirty.
    /// The trunk's hidden vector, state, caches and selected token are untouched.
    pub fn encode_draft(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        anchor: Token,
        hidden: Slice,
        position: usize,
        k: usize,
        variant: usize,
    ) -> io::Result<()> {
        self.encode_draft_from(e, b, base, anchor, hidden, position, 0, k, variant, false)
    }

    pub(crate) fn encode_draft_from(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        anchor: Token,
        hidden: Slice,
        position: usize,
        first: usize,
        k: usize,
        variant: usize,
        prepared_solo: bool,
    ) -> io::Result<()> {
        if first >= k || k > MAX_DRAFT || variant >= self.variants.len() {
            return Err(bad("Invalid MTP draft length or variant"));
        }
        self.slot(position + k - 1)?;
        let hidden_out = self.slice(self.plan.work().hidden_out, base);
        for i in first..k {
            let token = if i == first {
                anchor
            } else {
                Token::Drafted(self.token_slot(base, variant, i - 1))
            };
            self.encode_input(
                e,
                b,
                base,
                token,
                if i == first { hidden } else { hidden_out },
            )?;
            self.encode_layer(e, b, base, position + i)?;
            self.encode_draft_row(e, b, base, i, k)?;
            self.encode_vocab(
                e,
                b,
                base,
                variant,
                self.token_slot(base, variant, i),
                prepared_solo,
            )?;
        }
        Ok(())
    }

    /// Bring the head's cache up to date for positions the trunk accepted:
    /// token `tokens[r]` at absolute position `start + r`, paired with
    /// `hidden + r * stride`, the trunk's final normalized hidden state at
    /// position `start + r - 1` (for r = 0, the state before the pass, which
    /// [`Self::encode_keep`] keeps in the pending row: pass `self.pending(base)`
    /// with a stride of 0 for a single position). Positions before the
    /// head's origin are skipped. Leaves the K/V slots written behind a
    /// barrier and the trunk's scratch dirty.
    pub fn encode_catch_up(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        start: usize,
        tokens: &[u32],
        hidden: Slice,
        stride: usize,
    ) -> io::Result<()> {
        for (r, &id) in tokens.iter().enumerate() {
            if start + r < self.origin {
                continue;
            }
            self.encode_input(e, b, base, Token::Host(id), Self::at(hidden, r * stride))?;
            self.encode_kv(e, b, base, start + r)?;
        }
        Ok(())
    }

    /// Copy a 4,096-float row (the trunk's final normalized hidden state of
    /// the last accepted position) into the head's pending row. Behind a barrier.
    pub fn encode_keep(&self, e: &mut impl Encoder, base: usize, source: Slice) -> io::Result<()> {
        e.dispatch(
            Kernel::MtpCopy,
            32,
            128,
            &[source, self.pending(base)],
            None,
        )?;
        e.buffer_barrier()
    }

    /// The pending row in the encoder's table.
    pub fn pending(&self, base: usize) -> Slice {
        self.slice(self.plan.work().pending, base)
    }

    /// Read the drafts of every variant after the command that made them completed.
    pub fn read_drafts(&mut self, k: usize) -> io::Result<Vec<Vec<u32>>> {
        let tokens = self.plan.work().tokens;
        let bytes = buffer_bytes(&mut self.buffers, tokens, MAX_VARIANTS * MAX_DRAFT * 4)?;
        Ok((0..self.variants.len())
            .map(|v| {
                (0..k)
                    .map(|i| {
                        let at = (v * MAX_DRAFT + i) * 4;
                        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
                    })
                    .collect()
            })
            .collect())
    }

    /// Let the next command's drafts take the resident embedding rows even
    /// where they choose among the full vocabulary. If they do, returns how
    /// many rows are held: pass that to [`Self::settle_drafts`] for each
    /// sequence that drafts, and clear `settles` once they are encoded.
    /// `anchors` get their rows first, so none is refused during encoding.
    #[cfg(feature = "speculative")]
    pub(crate) fn begin_drafts(
        &mut self,
        model: &NativeModel,
        anchors: impl Iterator<Item = u32>,
    ) -> Option<usize> {
        let rows = &model.bindings.embedding;
        for id in anchors {
            rows.hold(&[id]);
        }
        self.settles = matches!(self.variants[..], [DraftVocab::Context(_)]) && rows.has_room();
        if self.settles {
            rows.held_rows()
        } else {
            None
        }
    }

    /// Read the `k` drafts of the selected sequence, the first one at
    /// `position`, after their command. `settles` is what
    /// [`Self::begin_drafts`] returned. A draft that followed a token without
    /// a resident row read another token's: hold the row, then repeat the
    /// chain from there. The mapped table stays out of the GPU's memory.
    /// Another sequence may have held the row since, so the count tells which
    /// tokens lacked one in that command. The repeat runs this sequence alone:
    /// where joint products round, its drafts may differ from joint ones.
    #[cfg(feature = "speculative")]
    pub(crate) fn settle_drafts(
        &mut self,
        model: &mut NativeModel,
        position: usize,
        k: usize,
        settles: Option<usize>,
    ) -> io::Result<Vec<u32>> {
        let mut ids = self.read_drafts(k)?.swap_remove(0);
        let Some(mut held) = settles.filter(|_| !self.drafts_listed(&model.bindings)) else {
            return Ok(ids);
        };
        let mut from = 0;
        while let Some(at) =
            (from..k.saturating_sub(1)).find(|&i| model.bindings.embedding.lacked(ids[i], held))
        {
            let began = std::time::Instant::now();
            // Without room, the rest of the chain reads the whole table.
            let settles = self.begin_drafts(model, std::iter::once(ids[at]));
            let handles = self.handles(model);
            let base = model.handles.len();
            let command = Pending::begin(&model.queue)?;
            let encoded =
                unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles) }
                    .and_then(|mut e| {
                        self.encode_draft_from(
                            &mut e,
                            &model.bindings,
                            base,
                            Token::Host(ids[at]),
                            self.draft_row(base, at),
                            position,
                            at + 1,
                            k,
                            0,
                            false,
                        )
                    });
            self.settles = false;
            encoded?;
            self.submit_tail(model, command, began)?;
            self.clock.repeats += 1;
            ids = self.read_drafts(k)?.swap_remove(0);
            let Some(now) = settles else { break };
            (held, from) = (now, at + 1);
        }
        Ok(ids)
    }

    fn handles(&self, model: &NativeModel) -> Vec<*const c_void> {
        model
            .handles
            .iter()
            .copied()
            .chain(self.buffer_handles())
            .collect()
    }

    /// The head's own buffers, in the order its slices number them.
    pub(crate) fn buffer_handles(&self) -> impl Iterator<Item = *const c_void> + '_ {
        self.buffers.iter().map(|b| b.0)
    }

    /// What a blocked prefill's blocks need to catch this head's cache up,
    /// its buffers following the trunk's `base` buffers.
    pub(crate) fn prefill_feed(&self, base: usize) -> crate::prefill::HeadFeed {
        let (w, k) = (self.plan.weights(), self.plan.work());
        let at = |s: Slice| self.slice(s, base);
        crate::prefill::HeadFeed {
            enorm: at(w.enorm),
            hnorm: at(w.hnorm),
            eh_proj: at(w.eh_proj),
            attn_norm: at(w.attn_norm),
            key: at(w.k),
            value: at(w.v),
            query_norm: at(w.q_norm),
            key_norm: at(w.k_norm),
            key_cache: at(k.key_cache),
            value_cache: at(k.value_cache),
            pending: at(k.pending),
            origin: self.origin,
            capacity: self.capacity,
        }
    }

    /// Plain greedy step with the head alongside, in one command buffer and
    /// with the trunk's work unchanged: consume `tokens` serially as
    /// [`NativeModel::greedy`] does without blocked prefill, catching the
    /// head up at every position from its origin and keeping each final
    /// hidden state; then, if `k > 0`, draft `k` tokens after the selected
    /// one with every variant. Returns the trunk's token and the drafts.
    pub fn shadow_greedy(
        &mut self,
        model: &mut NativeModel,
        tokens: &[u32],
        k: usize,
    ) -> io::Result<Shadow> {
        let end = model
            .position
            .checked_add(tokens.len())
            .filter(|&end| end + k <= model.bindings.workspace.capacity() && end <= self.capacity)
            .ok_or_else(|| bad("Decode context capacity exceeded"))?;
        if tokens.is_empty() {
            return Err(bad("Expected at least one token"));
        }
        if model.poisoned {
            return Err(io::Error::other(
                "Reset the session after a failed Metal submission",
            ));
        }
        if tokens.iter().any(|&id| u64::from(id) >= VOCABULARY) {
            return Err(bad("Token outside the supported vocabulary"));
        }
        #[cfg(feature = "sampling")]
        if k > 0 && model.sampling().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Shadow drafting reads a greedy anchor on the GPU",
            ));
        }
        #[cfg(feature = "sampling")]
        model.stage(tokens);
        let handles = self.handles(model);
        let base = model.handles.len();
        let command = Pending::begin(&model.queue)?;
        {
            let mut e =
                unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles)? };
            let b = &model.bindings;
            let pending = self.pending(base);
            for (i, &id) in tokens.iter().enumerate() {
                let position = model.position + i;
                self.encode_catch_up(&mut e, b, base, position, &[id], pending, 0)?;
                if i + 1 == tokens.len() {
                    model.dispatch.encode_greedy(&mut e, b, position, id)?;
                    e.buffer_barrier()?;
                } else {
                    model.dispatch.encode_token(&mut e, b, position, id)?;
                }
                self.encode_keep(&mut e, base, b.workspace.ffn().normalized)?;
            }
            if k > 0 {
                for variant in 0..self.variants.len() {
                    self.encode_draft(
                        &mut e,
                        b,
                        base,
                        Token::Device(b.workspace.output().token),
                        pending,
                        end,
                        k,
                        variant,
                    )?;
                }
            }
        }
        model.poisoned = true;
        command.finish()?;
        let next = model.read_selected_token(end)?;
        Ok(Shadow {
            next,
            drafts: self.read_drafts(k)?,
        })
    }

    /// GPU time in milliseconds of one `part` encoded alone, after a
    /// [`Self::shadow_greedy`] left the anchor in the trunk's token slot and
    /// its hidden state in the pending row. Writes only head slots at or past
    /// the model's position and dead scratch, so generation can continue.
    pub fn time(&mut self, model: &mut NativeModel, part: Part) -> io::Result<f64> {
        let position = model.position;
        let handles = self.handles(model);
        let base = model.handles.len();
        let mut command = Pending::begin(&model.queue)?;
        {
            let mut e =
                unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles)? };
            let b = &model.bindings;
            let anchor = Token::Device(b.workspace.output().token);
            match part {
                Part::Chain { variant, k } => self.encode_draft(
                    &mut e,
                    b,
                    base,
                    anchor,
                    self.pending(base),
                    position,
                    k,
                    variant,
                )?,
                Part::Layer => {
                    self.encode_input(&mut e, b, base, anchor, self.pending(base))?;
                    self.encode_layer(&mut e, b, base, position)?;
                }
                Part::Vocab { variant } => self.encode_vocab(
                    &mut e,
                    b,
                    base,
                    variant,
                    self.token_slot(base, variant, 0),
                    false,
                )?,
                Part::CatchUp { rows } => {
                    self.slot(position + rows - 1)?;
                    let ids = vec![0; rows];
                    self.encode_catch_up(&mut e, b, base, position, &ids, self.pending(base), 0)?;
                }
            }
        }
        command.end();
        let mut error = [0; 1024];
        if unsafe { lwie_metal_submit(command.buffer.0, error.as_mut_ptr(), error.len()) } != 0 {
            model.poisoned = true;
            return Err(setup_error("Metal command", &error));
        }
        Ok(unsafe { lwie_metal_gpu_seconds(command.buffer.0) } * 1000.0)
    }

    /// Cost of one drafted token with the loop's vocabulary variant (the
    /// first), in plain steps of `PLAIN_STEP_MS`: the head's layer plus the
    /// vocabulary step, as measured on the M5 Pro (exact) or derived from the bytes
    /// each variant reads at the bandwidth its kernel reached.
    pub fn draft_cost(&self) -> f64 {
        const LAYER_MS: f64 = 1.0;
        let vocab_ms = match self.variants[0] {
            DraftVocab::Exact => 3.2,
            DraftVocab::High(n) => f64::from(n) * 2304.0 / 215e6,
            DraftVocab::Rows(n) => f64::from(n) * 4352.0 / 245e6,
            DraftVocab::Context(n) => {
                let rows = if self.subset.full {
                    VOCABULARY as usize
                } else {
                    self.subset.ids.len().max(n as usize)
                };
                rows as f64 * 2304.0 / 215e6
            }
        };
        (LAYER_MS + vocab_ms) / PLAIN_STEP_MS
    }

    /// The cost of a round of drafts, one for each of several sequences, and
    /// what each draft adds to it, in plain steps. Predicted: one layer for
    /// all, and each lane's attention and vocabulary.
    #[cfg(feature = "sequences")]
    pub(crate) fn group_draft_costs(&self) -> (f64, f64) {
        const SHARED_MS: f64 = 1.2;
        const ATTENTION_MS: f64 = 0.15;
        const LAYER_MS: f64 = 1.0;
        let own = self.draft_cost() - LAYER_MS / PLAIN_STEP_MS;
        (
            SHARED_MS / PLAIN_STEP_MS,
            own + ATTENTION_MS / PLAIN_STEP_MS,
        )
    }

    /// Start drafting after the prompt the model just consumed by itself with
    /// [`NativeModel::greedy`], whose token was `first`. The head's cache
    /// starts empty at the model's position. The prompt runs as it does
    /// without a head, and `first` can be delivered before this call.
    #[cfg(feature = "speculative")]
    pub fn follow(&mut self, model: &mut NativeModel, first: u32) -> io::Result<()> {
        self.reset(model.position)?;
        self.cycle_tail(model, None, model.position, &[], Hidden::Decode, first, 0)?;
        Ok(())
    }

    /// The second submission of a speculative cycle, after the pass's tokens
    /// were read and judged: in one command buffer, the rollback of the
    /// rejected positions (`replay`: the pass's start and kept count), the
    /// head's catch-up of `kept` (the IDs consumed at `start, ...`), the
    /// pending row moved to the last kept position, and a draft of `k`
    /// tokens after `anchor`, the model's token at `start + kept.len()`.
    ///
    /// `hidden` says where the kept positions' final normalized hidden states
    /// are: in the pass's final rows, or (one kept position at most, a plain
    /// step) in the decode scratch, which this keeps before the catch-up
    /// overwrites it. With no kept IDs and `Hidden::Decode`, only the pending
    /// row is loaded from the decode scratch (after a blocked prefill). Returns
    /// the drafted IDs.
    #[cfg(feature = "speculative")]
    fn cycle_tail(
        &mut self,
        model: &mut NativeModel,
        replay: Option<(usize, usize)>,
        start: usize,
        kept: &[u32],
        hidden: Hidden,
        anchor: u32,
        k: usize,
    ) -> io::Result<Vec<u32>> {
        if replay.is_none() && kept.is_empty() && k == 0 && hidden == Hidden::Pass {
            return Ok(Vec::new());
        }
        let began = std::time::Instant::now();
        let settles = self.begin_drafts(model, (k > 0).then_some(anchor).into_iter());
        let handles = self.handles(model);
        let base = model.handles.len();
        let command = Pending::begin(&model.queue)?;
        let encoded = (|| -> io::Result<()> {
            let mut e =
                unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles)? };
            let b = &model.bindings;
            let spec = &model
                .speculation
                .as_ref()
                .ok_or_else(|| io::Error::other("Speculation is not enabled"))?
                .scratch;
            if let Some((at, keep)) = replay {
                spec.encode_replay(&mut e, b, at, keep)?;
            }
            let pending = self.pending(base);
            match hidden {
                Hidden::Decode => {
                    if kept.len() > 1 {
                        return Err(bad("A plain step keeps one position"));
                    }
                    let temporary = self.slice(self.plan.work().hidden_out, base);
                    e.dispatch(
                        Kernel::MtpCopy,
                        32,
                        128,
                        &[b.workspace.ffn().normalized, temporary],
                        None,
                    )?;
                    e.buffer_barrier()?;
                    self.encode_catch_up(&mut e, b, base, start, kept, pending, 0)?;
                    self.encode_keep(&mut e, base, temporary)?;
                }
                Hidden::Pass if !kept.is_empty() => {
                    self.encode_catch_up(&mut e, b, base, start, &kept[..1], pending, 0)?;
                    self.encode_catch_up(
                        &mut e,
                        b,
                        base,
                        start + 1,
                        &kept[1..],
                        spec.final_row(0),
                        spec.final_stride(),
                    )?;
                    self.encode_keep(&mut e, base, spec.final_row(kept.len() - 1))?;
                }
                Hidden::Pass => {}
            }
            if k > 0 {
                self.encode_draft(
                    &mut e,
                    b,
                    base,
                    Token::Host(anchor),
                    pending,
                    start + kept.len(),
                    k,
                    0,
                )?;
            }
            Ok(())
        })();
        self.settles = false;
        encoded?;
        self.submit_tail(model, command, began)?;
        self.settle_drafts(model, start + kept.len(), k, settles)
    }

    /// After a plain step of the selected sequence that consumed `kept` at
    /// `start`: catch the head up from the decode scratch and draft `k`
    /// tokens after `anchor`, as the one-sequence loop's eager tail does.
    #[cfg(feature = "sequences")]
    pub(crate) fn plain_tail(
        &mut self,
        model: &mut NativeModel,
        start: usize,
        kept: u32,
        anchor: u32,
        k: usize,
    ) -> io::Result<Vec<u32>> {
        self.cycle_tail(model, None, start, &[kept], Hidden::Decode, anchor, k)
    }

    /// The selected sequence's share of a joint pass's tail, encoded into a
    /// buffer the caller submits: the head's catch-up of `kept`, the IDs the
    /// sequence consumed at `start, ...` in the pass's columns `column, ...`
    /// (their final rows), the pending row moved to the last of them, and a
    /// draft of `k` tokens after `anchor`, the sequence's next token. `reuse_anchor`
    /// retains an already written first kept slot with the same predecessor. With
    /// nothing kept the pending row already holds the hidden state of the
    /// position before `start` (after its prompt). Read the drafts with
    /// [`Self::read_drafts`] once the buffer completed, this sequence selected.
    #[cfg(feature = "sequences")]
    pub(crate) fn encode_lane_tail(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        start: usize,
        column: usize,
        kept: &[u32],
        anchor: u32,
        k: usize,
        reuse_anchor: bool,
        prepared_solo: bool,
    ) -> io::Result<()> {
        let pending = self.pending(base);
        if !kept.is_empty() {
            if !reuse_anchor {
                self.encode_catch_up(e, b, base, start, &kept[..1], pending, 0)?;
            }
            self.encode_catch_up(
                e,
                b,
                base,
                start + 1,
                &kept[1..],
                spec.final_row(column),
                spec.final_stride(),
            )?;
            self.encode_keep(e, base, spec.final_row(column + kept.len() - 1))?;
        }
        if k > 0 {
            self.encode_draft_from(
                e,
                b,
                base,
                Token::Host(anchor),
                pending,
                start + kept.len(),
                0,
                k,
                0,
                prepared_solo,
            )?;
        }
        Ok(())
    }

    /// Absolute position represented by the first slot of the selected head cache.
    #[cfg(feature = "sequences")]
    pub(crate) fn joint_cache_origin(&self, sequence: usize) -> Option<usize> {
        if sequence == self.selected() {
            Some(self.origin)
        } else {
            self.parked.get(sequence).map(|state| state.origin)
        }
    }

    /// The selected sequence's pending row, to return to a state exactly.
    #[cfg(all(test, feature = "sequences"))]
    pub(crate) fn pending_row(&mut self) -> io::Result<Vec<u8>> {
        let at = self.plan.work().pending;
        Ok(buffer_bytes(&mut self.buffers, at, WIDTH_BYTES)?.to_vec())
    }

    #[cfg(all(test, feature = "sequences"))]
    pub(crate) fn set_pending_row(&mut self, row: &[u8]) -> io::Result<()> {
        let at = self.plan.work().pending;
        buffer_bytes(&mut self.buffers, at, WIDTH_BYTES)?.copy_from_slice(row);
        Ok(())
    }

    /// The trunk's buffer table followed by the head's.
    #[cfg(feature = "sequences")]
    pub(crate) fn table(&self, model: &NativeModel) -> Vec<*const c_void> {
        self.handles(model)
    }

    /// Submit a second command buffer of the speculative loop, wait for it,
    /// and add its encoding, waiting and GPU times to the clock.
    #[cfg(feature = "speculative")]
    fn submit_tail(
        &mut self,
        model: &mut NativeModel,
        mut command: Pending,
        began: std::time::Instant,
    ) -> io::Result<()> {
        command.end();
        let committed = std::time::Instant::now();
        model.poisoned = true;
        let mut error = [0; 1024];
        if unsafe { lwie_metal_submit(command.buffer.0, error.as_mut_ptr(), error.len()) } != 0 {
            return Err(setup_error("Metal command", &error));
        }
        let done = std::time::Instant::now();
        model.poisoned = false;
        let clock = &mut self.clock;
        clock.submissions += 1;
        clock.encode_ms += (committed - began).as_secs_f64() * 1e3;
        clock.wait_ms += (done - committed).as_secs_f64() * 1e3;
        clock.gpu_ms += unsafe { lwie_metal_gpu_seconds(command.buffer.0) } * 1e3;
        Ok(())
    }

    /// Backlog ring row of the trunk's final normalized hidden state at `q`.
    fn backlog_row(&self, base: usize, q: usize) -> Slice {
        Self::at(
            self.slice(self.plan.work().backlog, base),
            (q % self.ring) * WIDTH_BYTES,
        )
    }

    /// Start lazy catch-up at the model's position: the head's cache holds
    /// every position before it and the pending row the hidden state of the
    /// one before, which the next command copies into the backlog ring.
    #[cfg(feature = "speculative")]
    fn start_lazy(&mut self, model: &NativeModel) -> io::Result<()> {
        if model.position == 0 {
            return Err(bad("Lazy catch-up starts after the prompt"));
        }
        self.caught = model.position;
        self.backlog.clear();
        self.seed = true;
        Ok(())
    }

    fn encode_seed(&self, e: &mut impl Encoder, base: usize) -> io::Result<()> {
        if !self.seed {
            return Ok(());
        }
        e.dispatch(
            Kernel::MtpCopy,
            32,
            128,
            &[self.pending(base), self.backlog_row(base, self.caught - 1)],
            None,
        )?;
        e.buffer_barrier()
    }

    /// Catch the head's cache up on the backlog positions before `end`, each
    /// from its kept ID and the ring row of the position before it: the same
    /// inputs, so the same K/V, as the eager catch-up writes.
    fn encode_backlog(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        end: usize,
    ) -> io::Result<()> {
        let count = end
            .checked_sub(self.caught)
            .filter(|&n| n <= self.backlog.len())
            .ok_or_else(|| bad("MTP backlog does not reach the position"))?;
        for (r, &id) in self.backlog[..count].iter().enumerate() {
            let position = self.caught + r;
            self.encode_catch_up(
                e,
                b,
                base,
                position,
                &[id],
                self.backlog_row(base, position - 1),
                0,
            )?;
        }
        Ok(())
    }

    /// After the command that caught the backlog up to `end` completed.
    fn drop_backlog(&mut self, end: usize) {
        self.backlog.drain(..end - self.caught);
        self.caught = end;
    }

    /// The IDs the trunk kept at `start, ...`, waiting for a lazy catch-up.
    #[cfg(feature = "speculative")]
    fn push_backlog(&mut self, start: usize, kept: &[u32]) -> io::Result<()> {
        if self.caught + self.backlog.len() != start {
            return Err(bad("MTP backlog out of step with the model"));
        }
        self.backlog.extend_from_slice(kept);
        Ok(())
    }

    /// A cycle's first command buffer with lazy catch-up: a plain step for
    /// one ID, otherwise the snapshot and the pass over `ids`; then each
    /// position's final normalized hidden row copied into the backlog ring.
    /// When the ring could not hold every row from the one before the oldest
    /// uncaught position to the pass's last, the head first catches up on
    /// the whole backlog, in the same buffer. Returns the model's token at
    /// each position; a plain step advances the position, a pass does not.
    #[cfg(feature = "speculative")]
    fn lazy_pass(&mut self, model: &mut NativeModel, ids: &[u32]) -> io::Result<Vec<u32>> {
        if model.poisoned {
            return Err(io::Error::other(
                "Reset the session after a failed Metal submission",
            ));
        }
        if ids.is_empty() || ids.iter().any(|&id| u64::from(id) >= VOCABULARY) {
            return Err(bad("Expected IDs inside the supported vocabulary"));
        }
        let (start, n) = (model.position, ids.len());
        if start + n > model.bindings.workspace.capacity() {
            return Err(bad("Decode context capacity exceeded"));
        }
        let flush = start + n + 1 - self.caught > self.ring;
        #[cfg(feature = "sampling")]
        model.stage(ids);
        let handles = self.handles(model);
        let base = model.handles.len();
        let command = Pending::begin(&model.queue)?;
        {
            let mut e =
                unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles)? };
            let b = &model.bindings;
            let spec = &model
                .speculation
                .as_ref()
                .ok_or_else(|| io::Error::other("Speculation is not enabled"))?
                .scratch;
            self.encode_seed(&mut e, base)?;
            if flush {
                self.encode_backlog(&mut e, b, base, start)?;
            }
            if n == 1 {
                model.dispatch.encode_greedy(&mut e, b, start, ids[0])?;
                e.buffer_barrier()?;
                e.dispatch(
                    Kernel::MtpCopy,
                    32,
                    128,
                    &[b.workspace.ffn().normalized, self.backlog_row(base, start)],
                    None,
                )?;
            } else {
                let width = crate::speculate::width_for(n)
                    .ok_or_else(|| bad("Pass wider than the widest instance"))?;
                spec.encode_snapshot(&mut e, b)?;
                spec.encode_pass(&mut e, b, model.dispatch.attention(), start, ids, width)?;
                for i in 0..n {
                    e.dispatch(
                        Kernel::MtpCopy,
                        32,
                        128,
                        &[spec.final_row(i), self.backlog_row(base, start + i)],
                        None,
                    )?;
                }
            }
            e.buffer_barrier()?;
        }
        model.poisoned = true;
        command.finish()?;
        self.seed = false;
        if flush {
            self.drop_backlog(start);
            self.clock_flushes += 1;
        }
        if n == 1 {
            return Ok(vec![model.read_selected_token(start + 1)?]);
        }
        let tokens = model.pass_tokens(n)?;
        model.poisoned = false;
        Ok(tokens)
    }

    /// A cycle's second command buffer with lazy catch-up, sent only when
    /// there is something to do: the rollback of the rejected positions, and,
    /// when the head drafts `k > 0` tokens after `anchor` (the model's token
    /// at its position), the catch-up of the whole backlog first.
    #[cfg(feature = "speculative")]
    fn lazy_tail(
        &mut self,
        model: &mut NativeModel,
        replay: Option<(usize, usize)>,
        anchor: u32,
        k: usize,
    ) -> io::Result<Vec<u32>> {
        if replay.is_none() && k == 0 && !self.seed {
            return Ok(Vec::new());
        }
        let began = std::time::Instant::now();
        let position = model.position;
        let settles = self.begin_drafts(model, (k > 0).then_some(anchor).into_iter());
        let handles = self.handles(model);
        let base = model.handles.len();
        let command = Pending::begin(&model.queue)?;
        let encoded = (|| -> io::Result<()> {
            let mut e =
                unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles)? };
            let b = &model.bindings;
            let spec = &model
                .speculation
                .as_ref()
                .ok_or_else(|| io::Error::other("Speculation is not enabled"))?
                .scratch;
            self.encode_seed(&mut e, base)?;
            if let Some((at, keep)) = replay {
                spec.encode_replay(&mut e, b, at, keep)?;
            }
            if k > 0 {
                self.encode_backlog(&mut e, b, base, position)?;
                self.encode_draft(
                    &mut e,
                    b,
                    base,
                    Token::Host(anchor),
                    self.backlog_row(base, position - 1),
                    position,
                    k,
                    0,
                )?;
            }
            Ok(())
        })();
        self.settles = false;
        encoded?;
        self.submit_tail(model, command, began)?;
        self.seed = false;
        if k == 0 {
            return Ok(Vec::new());
        }
        self.drop_backlog(position);
        self.settle_drafts(model, position, k, settles)
    }
}

/// A plain step's length in milliseconds, the unit of the draft cost (measured
/// plain steps took 30.6 to 32.1 ms).
pub const PLAIN_STEP_MS: f64 = 31.0;

/// Where a cycle's kept positions left their final normalized hidden states.
#[cfg(feature = "speculative")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Hidden {
    Decode,
    Pass,
}

/// What a speculative generation with the head did.
#[cfg(feature = "speculative")]
#[derive(Clone, Debug, Default)]
pub struct LoopStats {
    /// Passes by width; index 1 counts plain steps.
    pub passes: [usize; crate::speculate::MAX_WIDTH + 1],
    /// (passes, proposals carried, proposals accepted) by source.
    pub lookup: (usize, usize, usize),
    pub head: (usize, usize, usize),
    /// Tokens the head drafted, used or not.
    pub drafted: usize,
    /// Second submissions and their total wall time.
    pub tails: usize,
    pub tail_ms: f64,
    /// The second submissions' encoding, commit-to-completion and GPU times.
    pub clock: TailClock,
    /// Lazy catch-ups the backlog ring's bound forced into a pass.
    pub flushes: usize,
    /// Cycles whose pass kept every carried proposal (plain steps included)
    /// and after which the head drafted: the cycles a draft at the tail of
    /// the pass would have spared a second submission.
    pub full_then_draft: usize,
    /// Cycles that rejected a carried proposal and after which the head
    /// drafted, and the tokens it drafted then: what a draft at the tail of
    /// those passes would have wasted.
    pub rejected_then_draft: usize,
    pub drafted_after_rejection: usize,
}

/// How the head's cache follows the positions the trunk keeps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CatchUp {
    /// In every cycle's second command buffer, from the pass's final rows.
    Eager,
    /// Only when the head is about to draft, in one batch, from the rows the
    /// passes copied into the backlog ring; no second buffer otherwise.
    Lazy,
}

impl CatchUp {
    /// `LWIE_MTP_CATCH_UP=lazy|eager`.
    pub fn from_env() -> io::Result<Self> {
        match std::env::var("LWIE_MTP_CATCH_UP").as_deref() {
            Ok("lazy") | Err(_) => Ok(Self::Lazy),
            Ok("eager") => Ok(Self::Eager),
            Ok(_) => Err(bad("LWIE_MTP_CATCH_UP must be lazy or eager")),
        }
    }
}

#[cfg(feature = "speculative")]
impl LoopStats {
    pub fn total(&self) -> usize {
        self.passes.iter().sum()
    }
}

/// What a blocked prefill does for the head.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PrefillHead {
    /// Every block completes its last layer and catches the head's cache up
    /// on its positions; serial steps catch it up one by one. The head sees
    /// every prompt position, as after a serial prompt.
    Feed,
    /// The prefill computes nothing for the head, whose cache starts empty
    /// at the first generated token.
    Empty,
    /// `Feed` for a prompt of at most `AUTO_FEED_MAX` IDs, `Empty` above.
    Auto,
}

/// The longest prompt `PrefillHead::Auto` feeds to the head. Feeding cost
/// 125 ms at 3,000 IDs and returned 2.4% to 3.5% at 512 tokens; at 50,000
/// IDs it cost 3.3 s per prompt for 2 to 6 points of acceptance, which
/// 1,024 tokens did not repay.
pub const AUTO_FEED_MAX: usize = 8192;

impl PrefillHead {
    /// `LWIE_MTP_PREFILL=auto|feed|empty`, `auto` by default.
    pub fn from_env() -> io::Result<Self> {
        match std::env::var("LWIE_MTP_PREFILL").as_deref() {
            Ok("auto") | Err(_) => Ok(Self::Auto),
            Ok("feed") => Ok(Self::Feed),
            Ok("empty") => Ok(Self::Empty),
            Ok(_) => Err(bad("LWIE_MTP_PREFILL must be auto, feed or empty")),
        }
    }

    /// What this setting does for a prompt of `ids` IDs: `Feed` or `Empty`.
    pub fn for_prompt(self, ids: usize) -> Self {
        match self {
            Self::Auto if ids <= AUTO_FEED_MAX => Self::Feed,
            Self::Auto => Self::Empty,
            other => other,
        }
    }
}

/// The draft vocabulary of the speculative loops when `LWIE_MTP_VOCAB` is
/// unset: the per-request vocabulary of 16,384 first rows plus the context
/// where the `vocab-prune` layout exists, the exact step otherwise.
pub const DEFAULT_VOCAB: &str = if cfg!(feature = "vocab-prune") {
    "context:16384"
} else {
    "exact"
};

/// [`prefill_with_head_as`] with the setting of `LWIE_MTP_PREFILL`.
#[cfg(feature = "speculative")]
pub fn prefill_with_head(
    model: &mut NativeModel,
    head: &mut MtpHead,
    prompt: &[u32],
) -> io::Result<u32> {
    prefill_with_head_as(model, head, prompt, PrefillHead::from_env()?)
}

/// Consume `prompt` and keep the head ready to draft after it. A serial
/// prompt catches the head up at every position (origin at the model's
/// position). Under blocked prefill, `Feed` does the same through the
/// model's blocks and serial steps; `Empty` starts the head's cache empty
/// at the first generated token. Returns the model's first token.
#[cfg(feature = "speculative")]
pub fn prefill_with_head_as(
    model: &mut NativeModel,
    head: &mut MtpHead,
    prompt: &[u32],
    mode: PrefillHead,
) -> io::Result<u32> {
    #[cfg(feature = "prefill-blocked")]
    let blocked = model.prefill_enabled;
    #[cfg(not(feature = "prefill-blocked"))]
    let blocked = false;
    if !blocked {
        head.reset(model.position)?;
        return Ok(head.shadow_greedy(model, prompt, 0)?.next);
    }
    if mode.for_prompt(prompt.len()) == PrefillHead::Feed {
        if prompt.is_empty() {
            return Err(bad("Expected at least one token"));
        }
        if model.position + prompt.len() > head.capacity {
            return Err(bad("Decode context capacity exceeded"));
        }
        head.reset(model.position)?;
        return model.consume(prompt, Some(head), false);
    }
    // Not a plain prompt: paired sessions choose their kernels by this flag.
    let first = model.consume(prompt, None, false)?;
    head.follow(model, first)?;
    Ok(first)
}

/// [`stream_mtp`] collecting its tokens: `first`, then every verified token
/// until `max` tokens (`first` included) or `eos`.
#[cfg(feature = "speculative")]
pub fn generate_mtp(
    model: &mut NativeModel,
    head: &mut MtpHead,
    prompt: &[u32],
    first: u32,
    max: usize,
    eos: u32,
    catch_up: CatchUp,
) -> io::Result<(Vec<u32>, LoopStats)> {
    let mut generated = Vec::with_capacity(max);
    generated.push(first);
    if crate::qwen35::ends_generation(first, eos) {
        return Ok((generated, LoopStats::default()));
    }
    let stats = stream_mtp(
        model,
        head,
        prompt,
        first,
        max.saturating_sub(1),
        catch_up,
        |token| {
            generated.push(token);
            Ok(!crate::qwen35::ends_generation(token, eos))
        },
    )?;
    Ok((generated, stats))
}

/// Continue generation from `first`, the model's token after the prompt,
/// with the suffix lookup and the MTP head as proposers. `emit` receives each
/// verified token in order, `first` excluded, at most `remaining` times, and
/// returns false to end the generation. The model has consumed the prompt and
/// the head is ready to draft after it (`prefill_with_head`).
///
/// Each cycle: the lookup's proposal when the policy would carry it (it is
/// free); otherwise the head's drafts made at the end of the previous cycle;
/// the pass and its verdict; then one more command buffer with the rollback,
/// the head's catch-up of the kept positions and, unless the lookup will
/// propose next, a draft whose length the policy weighs against its cost.
/// Each proposer has its own acceptance estimate. Every token comes from a
/// verified pass under the model's own selection (greedy, or the sampler's
/// draw at that position), so the output is that of plain steps.
#[cfg(feature = "speculative")]
pub fn stream_mtp(
    model: &mut NativeModel,
    head: &mut MtpHead,
    prompt: &[u32],
    first: u32,
    remaining: usize,
    catch_up: CatchUp,
    mut emit: impl FnMut(u32) -> io::Result<bool>,
) -> io::Result<LoopStats> {
    if remaining == 0 {
        return Ok(LoopStats::default());
    }
    let lazy = catch_up == CatchUp::Lazy;
    head.clock = TailClock::default();
    head.clock_flushes = 0;
    use crate::{
        agreement::agreement,
        propose::{Proposer, SuffixConfig, SuffixLookup},
        speculate::{carry, carry_drafted, pass_rate, width_for, Acceptance, MAX_WIDTH},
    };
    let mut lookup = SuffixLookup::new(SuffixConfig::default());
    lookup.reserve(model.capacity());
    lookup.observe(prompt);
    lookup.observe(&[first]);
    head.start_vocab(model, prompt)?;
    head.observe_vocab(model, &[first])?;
    let (mut from_lookup, mut from_head) = (Acceptance::new(), Acceptance::new());
    let mut stats = LoopStats::default();
    let mut left = remaining;
    let mut id = first;
    let mut guesses = Vec::with_capacity(64);
    // Which proposer the pass after the anchor at `at` uses, and how many
    // tokens the head drafts for it: the lookup's proposal (free) when its
    // expected rate is at least the head's net of the drafts' cost; otherwise
    // the head's draft of the length the policy weighs worth its cost, priced
    // by the vocabulary that makes it now: a window over the full one costs
    // three times the subset's.
    let plan = |model: &NativeModel,
                per_draft: f64,
                guesses: &[u32],
                lookup_p: f64,
                head_p: f64,
                at: usize,
                left: usize| {
        // A pass that carries c proposals can emit c + 1 tokens.
        let room = model
            .capacity()
            .saturating_sub(at + 1)
            .min(left.saturating_sub(1));
        let k = carry_drafted(MAX_DRAFT.min(MAX_WIDTH - 1), head_p, per_draft).min(room);
        let carried = carry(guesses.len(), lookup_p);
        if carried > 0 && pass_rate(carried, lookup_p, 0.0) >= pass_rate(k, head_p, per_draft) {
            (true, 0)
        } else {
            (false, k)
        }
    };
    lookup.propose(MAX_WIDTH - 1, &mut guesses);
    let (mut use_lookup, k) = plan(
        model,
        head.draft_cost(),
        &guesses,
        from_lookup.0,
        from_head.0,
        model.position,
        left,
    );
    let mut drafts = if lazy {
        head.start_lazy(model)?;
        head.lazy_tail(model, None, id, k)?
    } else {
        head.cycle_tail(model, None, model.position, &[], Hidden::Pass, id, k)?
    };
    stats.drafted += drafts.len();
    let mut pass = Vec::with_capacity(MAX_WIDTH);
    while left > 0 {
        let room = model
            .capacity()
            .saturating_sub(model.position + 1)
            .min(left - 1);
        let (proposals, estimate) = if use_lookup {
            (&guesses, &mut from_lookup)
        } else {
            (&drafts, &mut from_head)
        };
        let carried = carry(proposals.len(), estimate.0).min(room);
        if carried == 0 && !proposals.is_empty() {
            estimate.idle();
        }
        pass.clear();
        pass.push(id);
        pass.extend_from_slice(&proposals[..carried]);
        let start = model.position;
        let (keep, next, hidden, replay) = if lazy {
            let output = head.lazy_pass(model, &pass)?;
            if pass.len() == 1 {
                (1, output[0], Hidden::Decode, None)
            } else {
                let verdict = agreement(&pass, &output)?;
                model.position += verdict.keep;
                (
                    verdict.keep,
                    verdict.next,
                    Hidden::Pass,
                    (verdict.keep < pass.len()).then_some((start, verdict.keep)),
                )
            }
        } else if pass.len() == 1 {
            (1, model.greedy(&pass)?, Hidden::Decode, None)
        } else {
            let output = model.run_pass(&pass)?;
            let verdict = agreement(&pass, &output)?;
            model.position += verdict.keep;
            (
                verdict.keep,
                verdict.next,
                Hidden::Pass,
                (verdict.keep < pass.len()).then_some((start, verdict.keep)),
            )
        };
        stats.passes[if pass.len() == 1 {
            1
        } else {
            width_for(pass.len()).map_or(1, |w| w.positions())
        }] += 1;
        if carried > 0 {
            if use_lookup {
                estimate.judge(carried, keep - 1);
            } else {
                estimate.judge_steady(carried, keep - 1);
            }
            let source = if use_lookup {
                &mut stats.lookup
            } else {
                &mut stats.head
            };
            source.0 += 1;
            source.1 += carried;
            source.2 += keep - 1;
            if use_lookup {
                lookup.feedback(carried, keep - 1);
            }
        }
        if carried > 0 && !use_lookup {
            head.judge_vocab(carried, keep, next);
        }
        let mut emitted = pass[1..keep].to_vec();
        emitted.push(next);
        head.observe_vocab(model, &emitted)?;
        // The lookup's guesses that were not carried cost nothing to judge:
        // compare them with what the pass emitted, as far as it reached, so
        // that its estimate follows the text while the head proposes.
        if !use_lookup && !guesses.is_empty() {
            let seen = guesses.len().min(emitted.len());
            let hits = guesses
                .iter()
                .zip(&emitted)
                .take_while(|(g, e)| g == e)
                .count();
            from_lookup.judge(seen, hits);
        }
        lookup.observe(&emitted);
        for token in emitted {
            if left == 0 {
                break;
            }
            id = token;
            left = if emit(token)? { left - 1 } else { 0 };
        }
        let done = left == 0;
        guesses.clear();
        if !done {
            lookup.propose(MAX_WIDTH - 1, &mut guesses);
        }
        let k = if done {
            0
        } else {
            let (lookup_next, k) = plan(
                model,
                head.draft_cost(),
                &guesses,
                from_lookup.0,
                from_head.0,
                model.position,
                left,
            );
            use_lookup = lookup_next;
            k
        };
        let started = std::time::Instant::now();
        let sent = head.clock.submissions;
        drafts = if lazy {
            head.push_backlog(start, &pass[..keep])?;
            head.lazy_tail(model, replay, next, k)?
        } else {
            head.cycle_tail(model, replay, start, &pass[..keep], hidden, next, k)?
        };
        if head.clock.submissions > sent {
            stats.tail_ms += started.elapsed().as_secs_f64() * 1e3;
            stats.tails += 1;
        }
        if k > 0 {
            if keep == pass.len() {
                stats.full_then_draft += 1;
            } else {
                stats.rejected_then_draft += 1;
                stats.drafted_after_rejection += k;
            }
        }
        stats.drafted += drafts.len();
    }
    stats.clock = head.clock;
    stats.flushes = head.clock_flushes;
    Ok(stats)
}

/// The console's `LWIE_SPECULATE=mtp`: load the head named by `LWIE_MTP_GGUF`
/// with the vocabulary step of `LWIE_MTP_VOCAB` (default `context:16384` with
/// `vocab-prune`, `exact` otherwise), consume the prompt with it, generate
/// with lookup and head, and print what the plain console prints.
#[cfg(feature = "speculative")]
pub fn speculative_console(
    model: &mut NativeModel,
    ids: &[u32],
    max: usize,
    eos: u32,
) -> io::Result<()> {
    let path = std::env::var_os("LWIE_MTP_GGUF")
        .ok_or_else(|| bad("LWIE_SPECULATE=mtp needs LWIE_MTP_GGUF"))?;
    let variant: DraftVocab = std::env::var("LWIE_MTP_VOCAB")
        .unwrap_or_else(|_| DEFAULT_VOCAB.into())
        .parse()?;
    let loaded = std::time::Instant::now();
    let mut head = MtpHead::load(model, path)?;
    head.set_variants(&[variant])?;
    eprintln!(
        "mtp_load_ms={:.1} mtp_resident_bytes={} mtp_vocab={variant:?} draft_cost_steps={:.3}",
        loaded.elapsed().as_secs_f64() * 1000.0,
        head.resident_bytes(),
        head.draft_cost()
    );
    let trunk = model
        .bindings
        .buffer_lengths()
        .iter()
        .map(|&n| n as u64)
        .sum::<u64>();
    let scratch = model.speculation.as_ref().map_or(0, |s| s.scratch.len);
    eprintln!(
        "resident_bytes trunk={trunk} speculative_scratch={scratch} mtp_head={} total={}",
        head.resident_bytes(),
        trunk + scratch as u64 + head.resident_bytes()
    );
    let mode = PrefillHead::from_env()?;
    let started = std::time::Instant::now();
    let first = prefill_with_head_as(model, &mut head, ids, mode)?;
    let first_ms = started.elapsed().as_secs_f64() * 1000.0;
    eprintln!("mtp_prefill={mode:?} used={:?}", mode.for_prompt(ids.len()));
    let catch_up = CatchUp::from_env()?;
    let decode = std::time::Instant::now();
    let (generated, stats) = generate_mtp(model, &mut head, ids, first, max, eos, catch_up)?;
    let decode_ms = decode.elapsed().as_secs_f64() * 1000.0;
    println!("output_ids={generated:?}");
    eprintln!(
        "first_token_ms={first_ms:.1} decode_ms={decode_ms:.1} decode_tokens={}",
        generated.len().saturating_sub(1)
    );
    let by_width: Vec<_> = [1, 2, 4, 5, 6, 8]
        .iter()
        .map(|&w| format!("{w}:{}", stats.passes[w]))
        .collect();
    eprintln!("speculative_passes={} by_width={} lookup={:?} head={:?} drafted={} tail_ms_per_cycle={:.3} tokens_per_pass={:.3}",
        stats.total(), by_width.join(","), stats.lookup, stats.head, stats.drafted,
        stats.tail_ms / stats.tails.max(1) as f64, generated.len().saturating_sub(1) as f64 / stats.total().max(1) as f64);
    let c = stats.clock;
    let per = |ms: f64| ms / c.submissions.max(1) as f64;
    eprintln!("catch_up={catch_up:?} second_submissions={} encode_ms={:.3} wait_ms={:.3} gpu_ms={:.3} flushes={}",
        c.submissions, per(c.encode_ms), per(c.wait_ms), per(c.gpu_ms), stats.flushes);
    Ok(())
}

/// Shadow drafting over a whole generation: every token plain greedy
/// generation produces, with the drafts made right after it.
pub struct ShadowRun {
    pub output: Vec<u32>,
    /// `drafts[variant][j]`: drafted right after `output[j]`, guessing `output[j + 1..]`.
    pub drafts: Vec<Vec<Vec<u32>>>,
    pub seconds: f64,
}

/// Generate up to `max` tokens from `prompt` one step at a time, drafting `k`
/// tokens with every variant at every step, until `eos` (kept) or `max`.
/// Resets the model and the head (origin 0, or the prompt's length when
/// `empty_start`).
pub fn shadow_generate(
    model: &mut NativeModel,
    head: &mut MtpHead,
    prompt: &[u32],
    max: usize,
    k: usize,
    eos: Option<u32>,
    empty_start: bool,
) -> io::Result<ShadowRun> {
    model.reset()?;
    head.reset(if empty_start { prompt.len() } else { 0 })?;
    let started = std::time::Instant::now();
    let mut output = Vec::with_capacity(max);
    let mut drafts = vec![Vec::with_capacity(max); head.variants().len()];
    let mut step = head.shadow_greedy(model, prompt, k)?;
    loop {
        output.push(step.next);
        for (v, d) in step.drafts.into_iter().enumerate() {
            drafts[v].push(d);
        }
        if output.len() == max || eos.is_some_and(|e| crate::qwen35::ends_generation(step.next, e))
        {
            break;
        }
        step = head.shadow_greedy(model, &[step.next], k)?;
    }
    Ok(ShadowRun {
        output,
        drafts,
        seconds: started.elapsed().as_secs_f64(),
    })
}

/// The draft length the console's shadow mode asks for: `Some(k)` when
/// `LWIE_MTP_GGUF` names the head's file (`LWIE_MTP_DRAFT`, default 4).
pub fn draft_length_from_env() -> io::Result<Option<usize>> {
    if std::env::var_os("LWIE_MTP_GGUF").is_none() {
        return Ok(None);
    }
    match std::env::var("LWIE_MTP_DRAFT") {
        Err(std::env::VarError::NotPresent) => Ok(Some(4)),
        Ok(raw) => raw
            .parse()
            .ok()
            .filter(|k| (1..=MAX_DRAFT).contains(k))
            .map(Some)
            .ok_or_else(|| bad("LWIE_MTP_DRAFT must be 1 to 8")),
        Err(error) => Err(io::Error::new(io::ErrorKind::InvalidInput, error)),
    }
}

/// The console's shadow mode: load the head named by `LWIE_MTP_GGUF`,
/// generate plainly while drafting `k` tokens per step with the variants of
/// `LWIE_MTP_VOCAB` (default `exact`), with the head's cache starting at the
/// first position or, with `LWIE_MTP_START=generated`, at the first
/// generated token; then print the output IDs and, per variant, the
/// acceptance a speculative loop would have seen.
pub fn shadow_console(
    model: &mut NativeModel,
    ids: &[u32],
    max: usize,
    k: usize,
    eos: u32,
) -> io::Result<()> {
    let path = std::env::var_os("LWIE_MTP_GGUF")
        .ok_or_else(|| bad("LWIE_MTP_GGUF names the MTP head's GGUF"))?;
    let variants = DraftVocab::parse_list(
        &std::env::var("LWIE_MTP_VOCAB").unwrap_or_else(|_| "exact".into()),
    )?;
    let empty_start = match std::env::var("LWIE_MTP_START").as_deref() {
        Ok("generated") => true,
        Ok("prompt") | Err(_) => false,
        Ok(_) => return Err(bad("LWIE_MTP_START must be prompt or generated")),
    };
    let loaded = std::time::Instant::now();
    let mut head = MtpHead::load(model, path)?;
    head.set_variants(&variants)?;
    if let Ok(raw) = std::env::var("LWIE_ATTENTION") {
        head.set_attention_path(raw.parse()?)?;
    }
    if let Ok(raw) = std::env::var("LWIE_KV_SHARING") {
        head.set_kv_sharing(raw.parse()?)?;
    }
    eprintln!(
        "mtp_load_ms={:.1} mtp_resident_bytes={}",
        loaded.elapsed().as_secs_f64() * 1000.0,
        head.resident_bytes()
    );
    let run = shadow_generate(model, &mut head, ids, max, k, Some(eos), empty_start)?;
    println!("output_ids={:?}", run.output);
    println!(
        "mtp_shadow draft={k} start={} steps={} seconds={:.1}",
        if empty_start { "generated" } else { "prompt" },
        run.output.len(),
        run.seconds
    );
    for (variant, drafts) in variants.iter().zip(&run.drafts) {
        let name = format!("{variant:?}");
        for window in [run.output.len().min(301), run.output.len()] {
            let a = head::acceptance(ids, &run.output[..window], &drafts[..window], k)?;
            let raw: Vec<String> = a
                .matched
                .iter()
                .map(|&(m, n)| format!("{:.3}", m as f64 / n.max(1) as f64))
                .collect();
            println!(
                "mtp variant={name} window={window} raw_match_by_position=[{}]",
                raw.join(",")
            );
            for n in 1..=k {
                let r = &a.loops[n - 1];
                let by: Vec<String> = a
                    .accepted_by_position(n)
                    .iter()
                    .map(|x| format!("{x:.3}"))
                    .collect();
                println!("mtp variant={name} window={window} n={n} passes={} accepted={} tokens_per_pass={:.3} accepted_by_position=[{}]",
                    r.passes, r.accepted, a.tokens_per_pass(n), by.join(","));
            }
        }
        println!("mtp_drafts variant={name} {:?}", drafts);
    }
    Ok(())
}

#[cfg(all(test, feature = "sampling"))]
#[path = "sampling_check.rs"]
mod sampling_check;

#[cfg(all(test, feature = "speculative"))]
mod loop_measurement {
    use super::*;
    use std::{env, fs, io::BufReader, time::Instant};

    fn int_array(text: &str, key: &str) -> Vec<u32> {
        let start = text.find(&format!("\"{key}\"")).expect("key in dump");
        let open = start + text[start..].find('[').unwrap();
        let close = open + text[open..].find(']').unwrap();
        text[open + 1..close]
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect()
    }

    fn stats3(v: &[f64]) -> (f64, f64, f64) {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        (s[s.len() / 2], s[0], s[s.len() - 1])
    }

    /// Same session per case: the prompt is consumed once serially with the
    /// head's catch-up and the state saved (recurrent ranges and the head's
    /// pending row; no run writes a prompt K/V slot). Then plain steps, the
    /// lookup loop and the lookup-plus-head loop generate from that state,
    /// restored before each run, in an order that rotates every round. Every
    /// run's IDs are checked against the dump (or, for the deep prose case,
    /// against the plain run).
    #[test]
    #[ignore = "loads OmniCoder and the MTP head and generates thousands of tokens; requires exclusive machine access"]
    fn mtp_measure_against_plain_and_lookup() {
        let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
        let head_path = env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF");
        let rounds: usize = env::var("LWIE_MTP_ROUNDS").map_or(5, |v| v.parse().unwrap());
        let only = env::var("LWIE_MTP_CASES").ok();
        let variant: DraftVocab = env::var("LWIE_MTP_VOCAB")
            .unwrap_or_else(|_| "high:131072".into())
            .parse()
            .unwrap();
        let base_lengths: Vec<usize> = env::var("LWIE_MTP_TOKENS")
            .map_or(vec![100, 300, 512], |v| {
                v.split(',').map(|s| s.parse().unwrap()).collect()
            });
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let tokenizer = crate::bpe::ByteBpe::from_gguf(
            crate::gguf::read_tokenizer(&mut BufReader::new(file), size).unwrap(),
        )
        .unwrap();
        let mut cases: Vec<(String, Vec<u32>, Option<Vec<u32>>)> = Vec::new();
        if let Some(dir) = env::var_os("LWIE_TEST_DUMPS") {
            let mut paths: Vec<_> = fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            paths.sort();
            for path in paths {
                let text = fs::read_to_string(&path).unwrap();
                cases.push((
                    path.file_stem().unwrap().to_string_lossy().into(),
                    int_array(&text, "prompt_ids"),
                    Some(int_array(&text, "output_ids")),
                ));
            }
        }
        let deep = crate::text::encode(
            &tokenizer,
            include_str!("../tests/fixtures/quijote_deep_3000.txt"),
        )
        .unwrap();
        cases.push(("quijote-deep".into(), deep, None));
        let mut failures = Vec::new();
        for (case, prompt, expected) in cases {
            if only
                .as_ref()
                .is_some_and(|o| !o.split(',').any(|c| c == case))
            {
                continue;
            }
            let max = base_lengths.iter().copied().max().unwrap();
            let mut model = NativeModel::load(
                BufReader::new(File::open(&gguf).unwrap()),
                size,
                prompt.len() + max + 2 * crate::speculate::MAX_WIDTH,
            )
            .unwrap();
            model.enable_speculation().unwrap();
            let mut head = MtpHead::load(&model, &head_path).unwrap();
            head.set_variants(&[variant]).unwrap();
            let started = Instant::now();
            let first = prefill_with_head(&mut model, &mut head, &prompt).unwrap();
            println!("MTP_CASE {case} prompt={} first_token_ms={:.0} variant={variant:?} draft_cost={:.3}",
                prompt.len(), started.elapsed().as_secs_f64() * 1e3, head.draft_cost());
            let start = model.position;
            let ranges: Vec<_> = model.bindings.reset_ranges().collect();
            let saved: Vec<Vec<u8>> = ranges
                .iter()
                .map(|r| {
                    buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                        .unwrap()
                        .to_vec()
                })
                .collect();
            let pending = head.plan.work().pending;
            let saved_pending = buffer_bytes(&mut head.buffers, pending, WIDTH_BYTES)
                .unwrap()
                .to_vec();
            let restore = |model: &mut NativeModel, head: &mut MtpHead| {
                for (r, bytes) in ranges.iter().zip(&saved) {
                    buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                        .unwrap()
                        .copy_from_slice(bytes);
                }
                buffer_bytes(&mut head.buffers, pending, WIDTH_BYTES)
                    .unwrap()
                    .copy_from_slice(&saved_pending);
                model.position = start;
            };
            let plain = |model: &mut NativeModel, n: usize| {
                let mut got = vec![first];
                while got.len() < n {
                    let next = model.greedy(&[*got.last().unwrap()]).unwrap();
                    got.push(next);
                }
                got
            };
            let reference = match expected {
                Some(ids) => ids,
                None => {
                    restore(&mut model, &mut head);
                    let ids = plain(&mut model, max);
                    let mut bytes = Vec::new();
                    for &id in &ids {
                        bytes.extend(tokenizer.decode_bytes(id).unwrap_or_default());
                    }
                    println!("MTP_DEEP_TEXT {:?}", String::from_utf8_lossy(&bytes));
                    println!("MTP_DEEP_IDS {ids:?}");
                    ids
                }
            };
            if first != reference[0] {
                failures.push(format!(
                    "{case}: first token {first} against {}",
                    reference[0]
                ));
            }
            let mut lengths = base_lengths.clone();
            match case.as_str() {
                "quijote-13" => lengths.push(284),
                "quijote-3000" => lengths.push(87),
                _ => {}
            }
            for &tokens in &lengths {
                let want = &reference[..tokens];
                let mut rates = [Vec::new(), Vec::new(), Vec::new()];
                let (mut lookup_stats, mut mtp_stats) = (None, None);
                for round in 0..rounds {
                    for slot in 0..3 {
                        let mode = (round + slot) % 3;
                        restore(&mut model, &mut head);
                        let t = Instant::now();
                        let got = match mode {
                            0 => plain(&mut model, tokens),
                            1 => {
                                let mut proposer =
                                    crate::propose::SuffixLookup::new(Default::default());
                                proposer.reserve(model.capacity());
                                crate::propose::Proposer::observe(&mut proposer, &prompt);
                                crate::propose::Proposer::observe(&mut proposer, &[first]);
                                let (got, stats) = crate::speculate::generate(
                                    &mut model,
                                    &mut proposer,
                                    first,
                                    tokens,
                                    u32::MAX,
                                )
                                .unwrap();
                                lookup_stats = Some(stats);
                                got
                            }
                            _ => {
                                let (got, stats) = generate_mtp(
                                    &mut model,
                                    &mut head,
                                    &prompt,
                                    first,
                                    tokens,
                                    u32::MAX,
                                    CatchUp::from_env().unwrap(),
                                )
                                .unwrap();
                                mtp_stats = Some(stats);
                                got
                            }
                        };
                        let seconds = t.elapsed().as_secs_f64();
                        if got != want {
                            let at = got
                                .iter()
                                .zip(want)
                                .position(|(a, b)| a != b)
                                .unwrap_or(got.len().min(want.len()));
                            failures.push(format!(
                                "{case} {tokens} mode {mode}: first differing ID at {at}"
                            ));
                        }
                        rates[mode].push((tokens - 1) as f64 / seconds);
                    }
                }
                let gain = |m: usize| {
                    stats3(
                        &rates[m]
                            .iter()
                            .zip(&rates[0])
                            .map(|(s, p)| (s / p - 1.0) * 100.0)
                            .collect::<Vec<_>>(),
                    )
                };
                let ((p, p0, p1), (l, l0, l1), (m, m0, m1)) =
                    (stats3(&rates[0]), stats3(&rates[1]), stats3(&rates[2]));
                let ((lg, lg0, lg1), (mg, mg0, mg1)) = (gain(1), gain(2));
                let ls = lookup_stats.unwrap();
                let ms = mtp_stats.unwrap();
                println!("MTP_RATE {case} context={} tokens={tokens} plain={p:.2} [{p0:.2},{p1:.2}] lookup={l:.2} [{l0:.2},{l1:.2}] \
                    mtp={m:.2} [{m0:.2},{m1:.2}] lookup_gain={lg:.1}% [{lg0:.1},{lg1:.1}] mtp_gain={mg:.1}% [{mg0:.1},{mg1:.1}]",
                    prompt.len());
                println!("MTP_STATS {case} tokens={tokens} lookup_only: passes={} by_width=1:{},2:{},4:{},5:{},6:{},8:{} proposed={} accepted={} tpp={:.3} \
                    | mtp: passes={} by_width=1:{},2:{},4:{},5:{},6:{},8:{} lookup={:?} head={:?} drafted={} tail_ms={:.3} tpp={:.3}",
                    ls.total(), ls.passes[1], ls.passes[2], ls.passes[4], ls.passes[5], ls.passes[6], ls.passes[8], ls.proposed, ls.accepted,
                    (tokens - 1) as f64 / ls.total() as f64,
                    ms.total(), ms.passes[1], ms.passes[2], ms.passes[4], ms.passes[5], ms.passes[6], ms.passes[8], ms.lookup, ms.head, ms.drafted,
                    ms.tail_ms / ms.tails.max(1) as f64, (tokens - 1) as f64 / ms.total() as f64);
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }
}

#[cfg(all(test, feature = "speculative"))]
mod switch_measurement {
    use super::*;
    use std::{env, fs, io::BufReader, time::Instant};

    fn int_array(text: &str, key: &str) -> Vec<u32> {
        let start = text.find(&format!("\"{key}\"")).expect("key in dump");
        let open = start + text[start..].find('[').unwrap();
        let close = open + text[open..].find(']').unwrap();
        text[open + 1..close]
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect()
    }

    fn stats3(v: &[f64]) -> (f64, f64, f64) {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        (s[s.len() / 2], s[0], s[s.len() - 1])
    }

    /// One switch of the two-proposer loop, old against new, in one session
    /// per case: the prompt is consumed once serially with the head's
    /// catch-up and the state saved; then each round runs the old setting,
    /// the new one and the old one again, in an order that rotates every
    /// round, from the restored state. The paired difference is new against
    /// old; the second old run against the first gives the instrument's A/A
    /// noise. `LWIE_MTP_SWITCH` names the switch: `catch-up` (eager against
    /// lazy), or `lookup` (the lazy two-proposer loop against the lookup
    /// alone). Before the cases, it times empty command buffers: the fixed
    /// cost of a submission, from commit to completion. Every
    /// run's IDs are checked against the dump, or for the deep prose case
    /// against plain steps.
    #[test]
    #[ignore = "loads OmniCoder and the MTP head and generates thousands of tokens; requires exclusive machine access"]
    fn mtp_measure_switch() {
        let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
        let head_path = env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF");
        let rounds: usize = env::var("LWIE_MTP_ROUNDS").map_or(5, |v| v.parse().unwrap());
        let only = env::var("LWIE_MTP_CASES").ok();
        let switch = env::var("LWIE_MTP_SWITCH").expect("catch-up or tail-draft");
        // `None` is the lookup-alone loop.
        let (old, new) = match switch.as_str() {
            "catch-up" => (Some(CatchUp::Eager), Some(CatchUp::Lazy)),
            "lookup" => (Some(CatchUp::Lazy), None),
            other => panic!("unknown switch {other}"),
        };
        let variant: DraftVocab = env::var("LWIE_MTP_VOCAB")
            .unwrap_or_else(|_| "high:131072".into())
            .parse()
            .unwrap();
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let tokenizer = crate::bpe::ByteBpe::from_gguf(
            crate::gguf::read_tokenizer(&mut BufReader::new(file), size).unwrap(),
        )
        .unwrap();
        let mut cases: Vec<(String, Vec<u32>, Option<Vec<u32>>)> = Vec::new();
        if let Some(dir) = env::var_os("LWIE_TEST_DUMPS") {
            let mut paths: Vec<_> = fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            paths.sort();
            for path in paths {
                let text = fs::read_to_string(&path).unwrap();
                cases.push((
                    path.file_stem().unwrap().to_string_lossy().into(),
                    int_array(&text, "prompt_ids"),
                    Some(int_array(&text, "output_ids")),
                ));
            }
        }
        let deep = crate::text::encode(
            &tokenizer,
            include_str!("../tests/fixtures/quijote_deep_3000.txt"),
        )
        .unwrap();
        cases.push(("quijote-deep".into(), deep, None));
        let mut failures = Vec::new();
        println!("MTP_SWITCH {switch} old={old:?} new={new:?} rounds={rounds} variant={variant:?}");
        let mut empty_timed = false;
        for (case, prompt, expected) in cases {
            if only
                .as_ref()
                .is_some_and(|o| !o.split(',').any(|c| c == case))
            {
                continue;
            }
            let max = 512;
            let mut model = NativeModel::load(
                BufReader::new(File::open(&gguf).unwrap()),
                size,
                prompt.len() + max + 2 * crate::speculate::MAX_WIDTH,
            )
            .unwrap();
            model.enable_speculation().unwrap();
            let mut head = MtpHead::load(&model, &head_path).unwrap();
            head.set_variants(&[variant]).unwrap();
            if !empty_timed {
                empty_timed = true;
                let mut walls = Vec::new();
                let mut gpus = Vec::new();
                for _ in 0..400 {
                    let mut command = Pending::begin(&model.queue).unwrap();
                    command.end();
                    let t = Instant::now();
                    let mut error = [0; 1024];
                    assert_eq!(
                        unsafe {
                            lwie_metal_submit(command.buffer.0, error.as_mut_ptr(), error.len())
                        },
                        0
                    );
                    walls.push(t.elapsed().as_secs_f64() * 1e3);
                    gpus.push(unsafe { lwie_metal_gpu_seconds(command.buffer.0) } * 1e3);
                }
                let ((w, w0, w1), (g, g0, g1)) = (stats3(&walls[100..]), stats3(&gpus[100..]));
                println!("MTP_EMPTY_SUBMIT n=300 commit_to_completion_ms median={w:.4} [{w0:.4},{w1:.4}] gpu_ms median={g:.4} [{g0:.4},{g1:.4}]");
            }
            let first = prefill_with_head(&mut model, &mut head, &prompt).unwrap();
            let start = model.position;
            let ranges: Vec<_> = model.bindings.reset_ranges().collect();
            let saved: Vec<Vec<u8>> = ranges
                .iter()
                .map(|r| {
                    buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                        .unwrap()
                        .to_vec()
                })
                .collect();
            let pending = head.plan.work().pending;
            let saved_pending = buffer_bytes(&mut head.buffers, pending, WIDTH_BYTES)
                .unwrap()
                .to_vec();
            let restore = |model: &mut NativeModel, head: &mut MtpHead| {
                for (r, bytes) in ranges.iter().zip(&saved) {
                    buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                        .unwrap()
                        .copy_from_slice(bytes);
                }
                buffer_bytes(&mut head.buffers, pending, WIDTH_BYTES)
                    .unwrap()
                    .copy_from_slice(&saved_pending);
                model.position = start;
            };
            let reference = match expected {
                Some(ids) => ids,
                None => {
                    restore(&mut model, &mut head);
                    let mut ids = vec![first];
                    while ids.len() < max {
                        let next = model.greedy(&[*ids.last().unwrap()]).unwrap();
                        ids.push(next);
                    }
                    ids
                }
            };
            if first != reference[0] {
                failures.push(format!(
                    "{case}: first token {first} against {}",
                    reference[0]
                ));
            }
            let lengths: &[usize] = if case == "quijote-deep" {
                &[60, 512]
            } else {
                &[512]
            };
            for &tokens in lengths {
                let want = &reference[..tokens];
                // Runs per round: old, new, old again.
                let mut rates = [Vec::new(), Vec::new(), Vec::new()];
                let mut last = [None, None];
                for round in 0..rounds {
                    for slot in 0..3 {
                        let run = (round + slot) % 3;
                        let options = if run == 1 { new } else { old };
                        restore(&mut model, &mut head);
                        let t = Instant::now();
                        let (got, stats) = match options {
                            Some(catch_up) => generate_mtp(
                                &mut model,
                                &mut head,
                                &prompt,
                                first,
                                tokens,
                                u32::MAX,
                                catch_up,
                            )
                            .unwrap(),
                            None => {
                                let mut proposer =
                                    crate::propose::SuffixLookup::new(Default::default());
                                proposer.reserve(model.capacity());
                                crate::propose::Proposer::observe(&mut proposer, &prompt);
                                crate::propose::Proposer::observe(&mut proposer, &[first]);
                                let (got, s) = crate::speculate::generate(
                                    &mut model,
                                    &mut proposer,
                                    first,
                                    tokens,
                                    u32::MAX,
                                )
                                .unwrap();
                                (
                                    got,
                                    LoopStats {
                                        passes: s.passes,
                                        lookup: (s.total(), s.proposed, s.accepted),
                                        ..Default::default()
                                    },
                                )
                            }
                        };
                        let seconds = t.elapsed().as_secs_f64();
                        if got != want {
                            let at = got
                                .iter()
                                .zip(want)
                                .position(|(a, b)| a != b)
                                .unwrap_or(got.len().min(want.len()));
                            failures.push(format!(
                                "{case} {tokens} run {run}: first differing ID at {at}"
                            ));
                        }
                        rates[run].push((tokens - 1) as f64 / seconds);
                        last[usize::from(run == 1)] = Some(stats);
                    }
                }
                let diff = |a: &[f64], b: &[f64]| {
                    stats3(
                        &b.iter()
                            .zip(a)
                            .map(|(y, x)| (y / x - 1.0) * 100.0)
                            .collect::<Vec<_>>(),
                    )
                };
                let ((o, o0, o1), (n, n0, n1)) = (stats3(&rates[0]), stats3(&rates[1]));
                let ((d, d0, d1), (aa, aa0, aa1)) =
                    (diff(&rates[0], &rates[1]), diff(&rates[0], &rates[2]));
                let aa_abs = rates[0]
                    .iter()
                    .zip(&rates[2])
                    .map(|(x, y)| ((y / x - 1.0) * 100.0).abs())
                    .fold(0.0, f64::max);
                println!("MTP_SWITCH_RATE {case} context={} tokens={tokens} old={o:.2} [{o0:.2},{o1:.2}] new={n:.2} [{n0:.2},{n1:.2}] \
                    diff={d:+.2}% [{d0:+.2},{d1:+.2}] aa={aa:+.2}% [{aa0:+.2},{aa1:+.2}] aa_max_abs={aa_abs:.2}%", prompt.len());
                for (name, stats) in ["old", "new"].iter().zip(&last) {
                    let s = stats.as_ref().unwrap();
                    let c = s.clock;
                    let per = |ms: f64| ms / c.submissions.max(1) as f64;
                    println!("MTP_SWITCH_STATS {case} tokens={tokens} {name}: passes={} by_width=1:{},2:{},4:{},5:{},6:{},8:{} lookup={:?} head={:?} \
                        drafted={} tails={} encode_ms={:.3} wait_ms={:.3} gpu_ms={:.3} flushes={} full_then_draft={} \
                        rejected_then_draft={} drafted_after_rejection={}",
                        s.total(), s.passes[1], s.passes[2], s.passes[4], s.passes[5], s.passes[6], s.passes[8], s.lookup, s.head, s.drafted,
                        c.submissions, per(c.encode_ms), per(c.wait_ms), per(c.gpu_ms), s.flushes, s.full_then_draft,
                        s.rejected_then_draft, s.drafted_after_rejection);
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }
}

/// A blocked prefill that feeds the head leaves the trunk exactly as one that
/// does not, and the head's cache as a serial prompt leaves it, within the
/// prefill's own arithmetic.
#[cfg(all(test, feature = "prefill-fp16"))]
mod prefill_feed_check {
    use super::*;
    use crate::attention_inputs::KV_SLOT_BYTES;
    use std::{env, io::BufReader};

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Mode {
        Serial,
        Blocked,
        Hybrid,
        Fp16,
    }

    fn set(model: &mut NativeModel, mode: Mode) {
        model.set_fp16_prefill(false).unwrap();
        model.set_hybrid_prefill(false).unwrap();
        model.set_blocked_prefill(mode != Mode::Serial).unwrap();
        if mode == Mode::Hybrid {
            model.set_hybrid_prefill(true).unwrap();
        }
        if mode == Mode::Fp16 {
            model.set_fp16_prefill(true).unwrap();
        }
    }

    /// The trunk's recurrent ranges and the K/V slots of every attention layer up to `len`.
    fn trunk(model: &mut NativeModel, len: usize) -> Vec<Vec<u8>> {
        let mut ranges: Vec<(Slice, usize)> = model
            .bindings
            .reset_ranges()
            .map(|r| (r.start, r.byte_len))
            .collect();
        for layer in 0..model.bindings.layers().len() {
            if let Some(w) = model.bindings.workspace.attention(layer) {
                ranges.push((w.key_cache, len * KV_SLOT_BYTES));
                ranges.push((w.value_cache, len * KV_SLOT_BYTES));
            }
        }
        ranges
            .iter()
            .map(|&(s, n)| buffer_bytes(&mut model.buffers, s, n).unwrap().to_vec())
            .collect()
    }

    fn values(bytes: &[u8]) -> Vec<f32> {
        if !KV_FP16_ENABLED {
            return bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
        }
        bytes
            .chunks_exact(2)
            .map(|c| {
                let h = u16::from_le_bytes([c[0], c[1]]);
                let (sign, exp, man) =
                    ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
                let magnitude = match exp {
                    0 => man * 2f32.powi(-24),
                    31 => {
                        if man == 0.0 {
                            f32::INFINITY
                        } else {
                            f32::NAN
                        }
                    }
                    _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
                };
                if sign == 1 {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect()
    }

    /// The head's K and V slots `0..=len` (one past the prompt) and its pending row.
    fn head_state(head: &mut MtpHead, len: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let work = *head.plan.work();
        let mut read = |s: Slice, n: usize| buffer_bytes(&mut head.buffers, s, n).unwrap().to_vec();
        (
            read(work.key_cache, (len + 1) * KV_SLOT_BYTES),
            read(work.value_cache, (len + 1) * KV_SLOT_BYTES),
            read(work.pending, WIDTH_BYTES),
        )
    }

    /// Largest share of the biggest value by which the head may differ from its own plain steps on the same
    /// hidden rows, and the trunk from the serial one just before a row that the head reads. The
    /// M5 Pro gave 0.00043 and 0.1901 at most (PREFILL-07). The limits are about ten times and twice that.
    const OWN_LIMIT: f64 = 0.005;
    const TRUNK_LIMIT: f64 = 0.4;

    /// The head's K and V slots of `tokens` as its plain steps write them, each from the row of the position before.
    fn steps_from(
        model: &NativeModel,
        head: &mut MtpHead,
        tokens: &[u32],
        hidden: *const c_void,
    ) -> (Vec<u8>, Vec<u8>) {
        let mut handles = head.handles(model);
        let base = model.handles.len();
        let rows = Slice {
            buffer: handles.len(),
            byte_offset: 0,
        };
        handles.push(hidden);
        for start in (1..tokens.len()).step_by(256) {
            let part = &tokens[start..tokens.len().min(start + 256)];
            let command = Pending::begin(&model.queue).unwrap();
            {
                let mut e = unsafe {
                    MetalEncoder::new(command.encoder.0, &model.pipelines, &handles).unwrap()
                };
                head.encode_catch_up(
                    &mut e,
                    &model.bindings,
                    base,
                    start,
                    part,
                    MtpHead::at(rows, (start - 1) * WIDTH_BYTES),
                    WIDTH_BYTES,
                )
                .unwrap();
            }
            command.finish().unwrap();
        }
        let state = head_state(head, tokens.len());
        (state.0, state.1)
    }

    fn spoil(head: &mut MtpHead) {
        let work = *head.plan.work();
        for cache in [work.key_cache, work.value_cache] {
            buffer_bytes(&mut head.buffers, cache, head.capacity * KV_SLOT_BYTES)
                .unwrap()
                .fill(0xff);
        }
    }

    /// Largest absolute difference and largest magnitude of the reference.
    fn compare(got: &[f32], want: &[f32]) -> (f64, f64) {
        got.iter().zip(want).fold((0.0, 0.0), |(d, m), (&a, &b)| {
            (
                f64::max(d, f64::from((a - b).abs())),
                f64::max(m, f64::from(b.abs())),
            )
        })
    }

    #[test]
    #[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
    fn compact_prefill_matches_disjoint_prefill_when_feeding_the_head() {
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader = BufReader::new(file);
        let tokenizer =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
                .unwrap();
        let ids = crate::text::encode(
            &tokenizer,
            include_str!("../tests/fixtures/python_decode_3000.py"),
        )
        .unwrap()
        .repeat(2);
        let mut model = NativeModel::load(reader, size, 4123).unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(
            &model,
            env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF"),
        )
        .unwrap();
        for width in [2048, 4096] {
            let n = width + 22;
            let mut arm = |compact: bool| {
                model.set_blocked_prefill(false).unwrap();
                set(&mut model, Mode::Fp16);
                model.reset().unwrap();
                spoil(&mut head);
                if compact {
                    env::remove_var("LWIE_TEST_DISJOINT_PREFILL");
                } else {
                    env::set_var("LWIE_TEST_DISJOINT_PREFILL", "1");
                }
                model.set_prefill_width(width).unwrap();
                model.allocate_blocked_prefill(Some(width)).unwrap();
                let scratch = model.blocked_prefill.as_ref().unwrap();
                assert!(scratch.plan.has_wide_hybrid(width));
                let bytes = scratch.plan.bytes();
                let ptr = unsafe {
                    super::super::lwie_metal_buffer_range(
                        scratch._buffer.as_ref().unwrap().0,
                        0,
                        bytes,
                    )
                };
                assert!(!ptr.is_null());
                unsafe {
                    std::slice::from_raw_parts_mut(ptr, bytes).fill(0xff);
                }
                crate::prefill::FED.with(|f| f.borrow_mut().clear());
                super::super::hybrid::FIRST_RECURRENT_DICTIONARY.set((true, 0));
                let first =
                    prefill_with_head_as(&mut model, &mut head, &ids[..n], PrefillHead::Feed)
                        .unwrap();
                assert_eq!(super::super::hybrid::FIRST_RECURRENT_DICTIONARY.get().1, 0);
                assert_eq!(model.hybrid_dense.capacity(), 0);
                let fed = crate::prefill::FED.with(|f| f.borrow_mut().split_off(0));
                let trunk = trunk(&mut model, n);
                let logits = model.bindings.workspace.output().logits;
                let logits = buffer_bytes(
                    &mut model.buffers,
                    logits,
                    crate::qwen35::VOCABULARY as usize * 4,
                )
                .unwrap()
                .to_vec();
                println!("P12_MTP width={width} positions={n} compact={compact} plan_bytes={bytes} first={first}");
                (first, fed, trunk, head_state(&mut head, n), logits)
            };
            assert!(
                arm(false) == arm(true),
                "MTP or trunk state changed at width {width}"
            );
        }
        env::remove_var("LWIE_TEST_DISJOINT_PREFILL");
        assert!(model.half_skipped_host_workspace);
        model.set_fp16_prefill(false).unwrap();
        assert_eq!(
            model.hybrid_dense.len(),
            super::super::hybrid::WORKSPACE_WORDS
        );
    }

    #[test]
    #[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
    fn blocked_prefill_feeds_the_head_without_changing_the_trunk() {
        let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader = BufReader::new(file);
        let tokenizer =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
                .unwrap();
        let python = crate::text::encode(
            &tokenizer,
            include_str!("../tests/fixtures/python_decode_3000.py"),
        )
        .unwrap();
        // Serial only (13); one padded tile (20); a tile, a four-wide block
        // and serial steps (40); a tile and a padded tile (50); a hybrid
        // block, four-wide blocks and serial steps (300); a 512 block, a tile
        // and a padded tile (600); a 1,024 hybrid block (1,100); a 2,048 FP16
        // block, tiles and a padded tile (2,900).
        let lengths: Vec<usize> = env::var("LWIE_TEST_FEED_LENGTHS")
            .map_or(vec![13, 20, 40, 50, 300, 600, 1100, 2900], |v| {
                v.split(',').map(|s| s.parse().unwrap()).collect()
            });
        let generate = 100;
        let longest = *lengths.iter().max().unwrap();
        let mut model = NativeModel::load(
            reader,
            size,
            longest + generate + 2 * crate::speculate::MAX_WIDTH,
        )
        .unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(
            &model,
            env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF"),
        )
        .unwrap();
        head.set_variants(&["high:131072".parse().unwrap()])
            .unwrap();
        let mut kept_buffer = [super::super::object(
            unsafe {
                super::super::lwie_metal_shared_buffer(model.device.0, longest * WIDTH_BYTES)
            },
            "Could not allocate the hidden rows of a check",
        )
        .unwrap()];
        let mut failures = Vec::new();
        for &len in &lengths {
            let prompt = &python[..len];
            let run =
                |model: &mut NativeModel, head: &mut MtpHead, mode: Mode, feed: PrefillHead| {
                    set(model, mode);
                    model.reset().unwrap();
                    spoil(head);
                    crate::prefill::FED.with(|f| f.borrow_mut().clear());
                    let first = prefill_with_head_as(model, head, prompt, feed).unwrap();
                    let fed = crate::prefill::FED.with(|f| f.borrow_mut().split_off(0));
                    let trunk = trunk(model, len);
                    let cache = head_state(head, len);
                    let (ids, stats) = generate_mtp(
                        model,
                        head,
                        prompt,
                        first,
                        generate,
                        u32::MAX,
                        CatchUp::Lazy,
                    )
                    .unwrap();
                    (first, fed, trunk, cache, ids, stats)
                };
            let serial = run(&mut model, &mut head, Mode::Serial, PrefillHead::Feed);
            let (serial_k, serial_v) = (values(&serial.3 .0), values(&serial.3 .1));
            let serial_pending: Vec<f32> = serial
                .3
                 .2
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            println!(
                "FEED len={len} mode=Serial first={} head={:?} passes={}",
                serial.0,
                serial.5.head,
                serial.5.total()
            );
            for mode in [Mode::Blocked, Mode::Hybrid, Mode::Fp16] {
                let empty = run(&mut model, &mut head, mode, PrefillHead::Empty);
                let kept_rows = (mode == Mode::Fp16).then_some(kept_buffer[0].0);
                // A row that no block keeps must not pass with what an earlier run left there.
                let all_rows = Slice {
                    buffer: 0,
                    byte_offset: 0,
                };
                buffer_bytes(&mut kept_buffer, all_rows, longest * WIDTH_BYTES)
                    .unwrap()
                    .fill(0xff);
                super::super::hybrid::KEPT_ROWS_BUFFER.set(kept_rows);
                let fed = run(&mut model, &mut head, mode, PrefillHead::Feed);
                super::super::hybrid::KEPT_ROWS_BUFFER.set(None);
                // Short prompts take another route, which keeps none.
                let kept = crate::prefill::KEPT_ROWS.take().is_some();
                let tag = format!("len={len} mode={mode:?}");
                if empty.0 != fed.0 {
                    failures.push(format!(
                        "{tag}: first token {} fed against {}",
                        fed.0, empty.0
                    ));
                }
                if empty.2 != fed.2 {
                    failures.push(format!(
                        "{tag}: the trunk's state or K/V differs when feeding"
                    ));
                }
                if empty.4 != fed.4 {
                    failures.push(format!("{tag}: generated IDs differ when feeding"));
                }
                // Every position exactly once, in order.
                let mut next = 0;
                for &(start, n) in &fed.1 {
                    if start != next {
                        failures.push(format!("{tag}: catch-up at {start}, expected {next}"));
                    }
                    next = start + n;
                }
                if next != len {
                    failures.push(format!("{tag}: catch-ups end at {next}, expected {len}"));
                }
                let (k, v) = (values(&fed.3 .0), values(&fed.3 .1));
                let slot = KV_SLOT_BYTES / if KV_FP16_ENABLED { 2 } else { 4 };
                let written = |x: &[f32]| x[..len * slot].iter().all(|f| f.is_finite());
                if !written(&k) || !written(&v) {
                    failures.push(format!("{tag}: a prompt slot was left unwritten"));
                }
                if fed.3 .0[len * KV_SLOT_BYTES..].iter().any(|&b| b != 0xff) {
                    failures.push(format!("{tag}: the slot past the prompt was written"));
                }
                let pending: Vec<f32> = fed
                    .3
                     .2
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let (kd, km) = compare(&k[..len * slot], &serial_k[..len * slot]);
                let (vd, vm) = compare(&v[..len * slot], &serial_v[..len * slot]);
                let (pd, pm) = compare(&pending, &serial_pending);
                // Per position: the largest key difference, to see whether a
                // block boundary or a path stands out.
                let worst = (0..len)
                    .map(|p| {
                        compare(
                            &k[p * slot..(p + 1) * slot],
                            &serial_k[p * slot..(p + 1) * slot],
                        )
                        .0
                    })
                    .enumerate()
                    .fold(
                        (0, 0.0),
                        |(i, m), (j, d)| if d > m { (j, d) } else { (i, m) },
                    );
                println!("FEED {tag} catch_ups={:?} first={} key_max_diff={kd:.3e} (max {km:.3e}) value_max_diff={vd:.3e} (max {vm:.3e}) \
                    pending_max_diff={pd:.3e} (max {pm:.3e}) worst_key_position={} | head fed={:?} empty={:?} serial={:?} passes fed={} empty={} serial={}",
                    fed.1.len(), fed.0, worst.0, fed.5.head, empty.5.head, serial.5.head, fed.5.total(), empty.5.total(), serial.5.total());
                // The head's state must be the serial one's up to the prefill's arithmetic.
                if pd > 0.05 * pm {
                    failures.push(format!(
                        "{tag}: the head's pending row is far from the serial one's"
                    ));
                }
                let row = |x: &[f32], p: usize| x[p * slot..(p + 1) * slot].to_vec();
                let share = |got: &[f32], want: &[f32], p: usize, max: f64| {
                    compare(&row(got, p), &row(want, p)).0 / max
                };
                let from_serial =
                    |p: usize| [share(&k, &serial_k, p, km), share(&v, &serial_v, p, vm)];
                let far = |shares: [f64; 2], limit: f64| shares.iter().any(|&share| share > limit);
                let rows: Vec<usize> = (0..len).filter(|&p| far(from_serial(p), 0.05)).collect();
                // The blocks of the hybrid route kept the rows that they gave the head. Plain steps of the head
                // read the same rows here, so what differs is the head's own arithmetic, whatever the trunk rounds.
                let Some(kept_rows) = kept_rows.filter(|_| kept) else {
                    if !rows.is_empty() {
                        failures.push(format!(
                            "{tag}: the head's rows {rows:?} are far from the serial ones"
                        ));
                    }
                    continue;
                };
                let blocks = fed
                    .1
                    .iter()
                    .filter(|&&(_, n)| n > 1)
                    .fold(0, |end, &(start, n)| {
                        assert_eq!(start, end, "{tag}: the fed blocks leave a gap");
                        start + n
                    });
                let kept = buffer_bytes(&mut kept_buffer, all_rows, blocks * WIDTH_BYTES).unwrap();
                assert!(
                    kept.as_chunks::<4>()
                        .0
                        .iter()
                        .all(|c| f32::from_le_bytes(*c).is_finite()),
                    "{tag}: a block did not keep its rows"
                );
                // This writes over the head's cache. The next run resets and spoils the head first.
                let steps = steps_from(&model, &mut head, &prompt[..blocks], kept_rows);
                let (steps_k, steps_v) = (values(&steps.0), values(&steps.1));
                let own = |p: usize| [share(&k, &steps_k, p, km), share(&v, &steps_v, p, vm)];
                let largest = (1..blocks)
                    .map(|p| (p, own(p)))
                    .max_by(|a, b| a.1[0].max(a.1[1]).total_cmp(&b.1[0].max(b.1[1])))
                    .unwrap();
                println!("FEED {tag} head_against_its_steps_on_the_same_rows: largest={:?} at {} of {blocks}, far_from_serial={}",
                    largest.1, largest.0, rows.len());
                // Beside each far row, how far the trunk was at the position that the head reads: its last K/V.
                let [.., trunk_k, trunk_v] = &fed.2[..] else {
                    unreachable!()
                };
                let [.., plain_k, plain_v] = &serial.2[..] else {
                    unreachable!()
                };
                let [trunk_k, trunk_v, plain_k, plain_v] =
                    [trunk_k, trunk_v, plain_k, plain_v].map(|bytes| values(bytes));
                let [trunk_km, trunk_vm] = [&plain_k, &plain_v].map(|x| compare(x, x).1);
                let trunk_before = |p: usize| {
                    [
                        share(&trunk_k, &plain_k, p - 1, trunk_km),
                        share(&trunk_v, &plain_v, p - 1, trunk_vm),
                    ]
                };
                let trunk_largest = (1..blocks).flat_map(trunk_before).fold(0.0, f64::max);
                println!("FEED {tag} trunk_from_serial: largest={trunk_largest:.4}");
                if trunk_largest > TRUNK_LIMIT {
                    failures.push(format!(
                        "{tag}: the trunk's last K/V is {trunk_largest:.4} from the serial one"
                    ));
                }
                for &p in rows
                    .iter()
                    .flat_map(|p| {
                        [p.saturating_sub(1), *p, p + 1]
                            .into_iter()
                            .filter(|&p| p > 0 && p < blocks)
                            .collect::<Vec<_>>()
                    })
                    .collect::<std::collections::BTreeSet<_>>()
                    .iter()
                    .take(48)
                {
                    println!("FEED {tag} position={p} head_from_serial={:.4?} head_from_its_steps={:.4?} trunk_before_from_serial={:.4?}",
                        from_serial(p), own(p), trunk_before(p));
                }
                let wrong: Vec<usize> = (1..blocks).filter(|&p| far(own(p), OWN_LIMIT)).collect();
                if !wrong.is_empty() {
                    failures.push(format!("{tag}: the head's rows {wrong:?} are far from its own steps on the same hidden states"));
                }
                // Row 0 reads no block, and plain steps wrote the rows after the blocks.
                let alone: Vec<usize> = rows.into_iter().filter(|&p| p == 0).collect();
                if !alone.is_empty() {
                    failures.push(format!(
                        "{tag}: the head's first row is far from the serial one"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    fn stats3(v: &[f64]) -> (f64, f64, f64) {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        (s[s.len() / 2], s[0], s[s.len() - 1])
    }

    /// The time to the first token of a blocked prefill with the head fed
    /// and with it empty, in one warm session per prompt: rounds of feed,
    /// empty and empty again in an order that rotates every round, so that
    /// the second empty run against the first gives the instrument's noise.
    /// `LWIE_PREFILL` picks the mode (default `fp16`); `LWIE_TEST_DUMPS`
    /// adds the dumps' prompts to the deep prose fixture.
    #[test]
    #[ignore = "loads OmniCoder and the MTP head and times prefills; requires exclusive machine access"]
    fn measure_prefill_feed_cost() {
        let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let tokenizer = crate::bpe::ByteBpe::from_gguf(
            crate::gguf::read_tokenizer(&mut BufReader::new(file), size).unwrap(),
        )
        .unwrap();
        let rounds: usize = env::var("LWIE_TEST_ROUNDS").map_or(7, |v| v.parse().unwrap());
        let mode = match env::var("LWIE_PREFILL").as_deref() {
            Ok("blocked") => Mode::Blocked,
            Ok("hybrid") => Mode::Hybrid,
            _ => Mode::Fp16,
        };
        let mut cases = vec![(
            "quijote-deep".to_string(),
            crate::text::encode(
                &tokenizer,
                include_str!("../tests/fixtures/quijote_deep_3000.txt"),
            )
            .unwrap(),
        )];
        if let Some(dir) = env::var_os("LWIE_TEST_DUMPS") {
            let mut paths: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            paths.sort();
            for path in paths {
                let text = std::fs::read_to_string(&path).unwrap();
                let start = text.find("\"prompt_ids\"").unwrap();
                let open = start + text[start..].find('[').unwrap();
                let close = open + text[open..].find(']').unwrap();
                cases.push((
                    path.file_stem().unwrap().to_string_lossy().into(),
                    text[open + 1..close]
                        .split(',')
                        .map(|s| s.trim().parse().unwrap())
                        .collect(),
                ));
            }
        }
        let only = env::var("LWIE_MTP_CASES").ok();
        for (case, prompt) in cases {
            if only
                .as_ref()
                .is_some_and(|o| !o.split(',').any(|c| c == case))
            {
                continue;
            }
            let mut model = NativeModel::load(
                BufReader::new(File::open(&gguf).unwrap()),
                size,
                prompt.len() + 16,
            )
            .unwrap();
            model.enable_speculation().unwrap();
            let mut head = MtpHead::load(
                &model,
                env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF"),
            )
            .unwrap();
            head.set_variants(&["high:131072".parse().unwrap()])
                .unwrap();
            set(&mut model, mode);
            let time = |model: &mut NativeModel, head: &mut MtpHead, feed: PrefillHead| {
                model.reset().unwrap();
                let started = std::time::Instant::now();
                let first = prefill_with_head_as(model, head, &prompt, feed).unwrap();
                (started.elapsed().as_secs_f64() * 1e3, first)
            };
            for feed in [PrefillHead::Feed, PrefillHead::Empty] {
                time(&mut model, &mut head, feed);
            }
            let arms = [PrefillHead::Feed, PrefillHead::Empty, PrefillHead::Empty];
            let mut ms = [Vec::new(), Vec::new(), Vec::new()];
            let mut firsts = Vec::new();
            for round in 0..rounds {
                for slot in 0..3 {
                    let arm = (round + slot) % 3;
                    let (t, first) = time(&mut model, &mut head, arms[arm]);
                    ms[arm].push(t);
                    firsts.push(first);
                }
            }
            assert!(
                firsts.windows(2).all(|w| w[0] == w[1]),
                "{case}: the first token changed"
            );
            let diff = |a: usize, b: usize| {
                stats3(
                    &ms[a]
                        .iter()
                        .zip(&ms[b])
                        .map(|(x, y)| x - y)
                        .collect::<Vec<_>>(),
                )
            };
            let ((f, f0, f1), (e, e0, e1)) = (stats3(&ms[0]), stats3(&ms[1]));
            let ((d, d0, d1), (aa, aa0, aa1)) = (diff(0, 1), diff(2, 1));
            println!("FEED_COST {case} context={} mode={mode:?} rounds={rounds} feed_ms={f:.1} [{f0:.1},{f1:.1}] empty_ms={e:.1} [{e0:.1},{e1:.1}] \
                feed_minus_empty_ms={d:+.1} [{d0:+.1},{d1:+.1}] aa_ms={aa:+.1} [{aa0:+.1},{aa1:+.1}]", prompt.len());
        }
    }

    /// Generation after a fed and after an empty blocked prefill, in one
    /// session per case: each prefill runs once and the state it leaves (the
    /// trunk's recurrent ranges, which are the same for both, and the head's
    /// whole cache, pending row and origin) is restored before every run.
    /// Rounds of feed, empty and empty again rotate their order; the second
    /// empty run against the first is the A/A noise. Every run's IDs are
    /// checked against the dump, or for the deep prose case against the first run.
    #[test]
    #[ignore = "loads OmniCoder and the MTP head and generates thousands of tokens; requires exclusive machine access"]
    fn measure_prefill_feed_rate() {
        let gguf = env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
        let file = File::open(&gguf).unwrap();
        let size = file.metadata().unwrap().len();
        let tokenizer = crate::bpe::ByteBpe::from_gguf(
            crate::gguf::read_tokenizer(&mut BufReader::new(file), size).unwrap(),
        )
        .unwrap();
        let rounds: usize = env::var("LWIE_TEST_ROUNDS").map_or(5, |v| v.parse().unwrap());
        let lengths: Vec<usize> = env::var("LWIE_MTP_TOKENS").map_or(vec![100, 512], |v| {
            v.split(',').map(|s| s.parse().unwrap()).collect()
        });
        let only = env::var("LWIE_MTP_CASES").ok();
        let array = |text: &str, key: &str| -> Vec<u32> {
            let start = text.find(&format!("\"{key}\"")).unwrap();
            let open = start + text[start..].find('[').unwrap();
            let close = open + text[open..].find(']').unwrap();
            text[open + 1..close]
                .split(',')
                .map(|s| s.trim().parse().unwrap())
                .collect()
        };
        let mut cases: Vec<(String, Vec<u32>, Option<Vec<u32>>)> = Vec::new();
        if let Some(dir) = env::var_os("LWIE_TEST_DUMPS") {
            let mut paths: Vec<_> = std::fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().path())
                .collect();
            paths.sort();
            for path in paths {
                let text = std::fs::read_to_string(&path).unwrap();
                cases.push((
                    path.file_stem().unwrap().to_string_lossy().into(),
                    array(&text, "prompt_ids"),
                    Some(array(&text, "output_ids")),
                ));
            }
        }
        cases.push((
            "quijote-deep".into(),
            crate::text::encode(
                &tokenizer,
                include_str!("../tests/fixtures/quijote_deep_3000.txt"),
            )
            .unwrap(),
            None,
        ));
        let mut failures = Vec::new();
        for (case, prompt, expected) in cases {
            if only
                .as_ref()
                .is_some_and(|o| !o.split(',').any(|c| c == case))
            {
                continue;
            }
            let max = *lengths.iter().max().unwrap();
            let mut model = NativeModel::load(
                BufReader::new(File::open(&gguf).unwrap()),
                size,
                prompt.len() + max + 2 * crate::speculate::MAX_WIDTH,
            )
            .unwrap();
            model.enable_speculation().unwrap();
            let mut head = MtpHead::load(
                &model,
                env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF"),
            )
            .unwrap();
            head.set_variants(&["high:131072".parse().unwrap()])
                .unwrap();
            set(&mut model, Mode::Fp16);
            let ranges: Vec<_> = model.bindings.reset_ranges().collect();
            let work = *head.plan.work();
            let cache_bytes = head.capacity * KV_SLOT_BYTES;
            // (trunk ranges, head key cache, value cache, pending, origin, first token) per prefill setting.
            let mut saved = Vec::new();
            for feed in [PrefillHead::Feed, PrefillHead::Empty] {
                model.reset().unwrap();
                let first = prefill_with_head_as(&mut model, &mut head, &prompt, feed).unwrap();
                let trunk: Vec<Vec<u8>> = ranges
                    .iter()
                    .map(|r| {
                        buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                            .unwrap()
                            .to_vec()
                    })
                    .collect();
                let mut read =
                    |s: Slice, n: usize| buffer_bytes(&mut head.buffers, s, n).unwrap().to_vec();
                saved.push((
                    trunk,
                    read(work.key_cache, cache_bytes),
                    read(work.value_cache, cache_bytes),
                    read(work.pending, WIDTH_BYTES),
                    head.origin,
                    first,
                ));
            }
            assert!(
                saved[0].0 == saved[1].0 && saved[0].5 == saved[1].5,
                "{case}: the trunk differs when feeding"
            );
            let first = saved[0].5;
            let start = model.position;
            let restore =
                |model: &mut NativeModel,
                 head: &mut MtpHead,
                 s: &(Vec<Vec<u8>>, Vec<u8>, Vec<u8>, Vec<u8>, usize, u32)| {
                    for (r, bytes) in ranges.iter().zip(&s.0) {
                        buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                            .unwrap()
                            .copy_from_slice(bytes);
                    }
                    for (slice, bytes) in [
                        (work.key_cache, &s.1),
                        (work.value_cache, &s.2),
                        (work.pending, &s.3),
                    ] {
                        buffer_bytes(&mut head.buffers, slice, bytes.len())
                            .unwrap()
                            .copy_from_slice(bytes);
                    }
                    head.origin = s.4;
                    model.position = start;
                };
            let mut reference = expected;
            for &tokens in &lengths {
                // Runs per round: feed, empty, empty again.
                let mut rates = [Vec::new(), Vec::new(), Vec::new()];
                let mut last = [None, None];
                for round in 0..rounds {
                    for slot in 0..3 {
                        let run = (round + slot) % 3;
                        restore(&mut model, &mut head, &saved[usize::from(run != 0)]);
                        let t = std::time::Instant::now();
                        let (got, stats) = generate_mtp(
                            &mut model,
                            &mut head,
                            &prompt,
                            first,
                            tokens,
                            u32::MAX,
                            CatchUp::Lazy,
                        )
                        .unwrap();
                        let seconds = t.elapsed().as_secs_f64();
                        let want = reference.get_or_insert_with(|| got.clone());
                        let common = got.len().min(want.len());
                        if got[..common] != want[..common] {
                            failures.push(format!(
                                "{case} {tokens} run {run}: IDs differ from the reference"
                            ));
                        }
                        if got.len() > want.len() {
                            *want = got.clone();
                        }
                        rates[run].push((tokens - 1) as f64 / seconds);
                        last[usize::from(run != 0)] = Some(stats);
                    }
                }
                let diff = |a: &[f64], b: &[f64]| {
                    stats3(
                        &b.iter()
                            .zip(a)
                            .map(|(y, x)| (y / x - 1.0) * 100.0)
                            .collect::<Vec<_>>(),
                    )
                };
                let ((n, n0, n1), (o, o0, o1)) = (stats3(&rates[0]), stats3(&rates[1]));
                let ((d, d0, d1), (aa, aa0, aa1)) =
                    (diff(&rates[1], &rates[0]), diff(&rates[1], &rates[2]));
                let (fs, es) = (last[0].as_ref().unwrap(), last[1].as_ref().unwrap());
                println!("FEED_RATE {case} context={} tokens={tokens} feed={n:.2} [{n0:.2},{n1:.2}] empty={o:.2} [{o0:.2},{o1:.2}] \
                    diff={d:+.2}% [{d0:+.2},{d1:+.2}] aa={aa:+.2}% [{aa0:+.2},{aa1:+.2}] | passes feed={} empty={} head feed={:?} empty={:?} \
                    lookup feed={:?} empty={:?}", prompt.len(), fs.total(), es.total(), fs.head, es.head, fs.lookup, es.lookup);
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }
}

/// The lazy catch-up leaves the head's cache as the eager one does.
#[cfg(all(test, feature = "speculative"))]
mod lazy_check {
    use super::*;
    use crate::attention_inputs::KV_SLOT_BYTES;
    use std::{env, io::BufReader};

    /// From the same state after a serial prompt, generate with eager
    /// catch-up and with lazy catch-up on a ring of 12 rows, so that its
    /// bound forces catch-ups into passes; then catch the lazy backlog up and
    /// compare. The IDs, every pass's source and verdict, the drafted count,
    /// and the head's K/V slots of every consumed position are the same.
    #[test]
    #[ignore = "loads OmniCoder and the MTP head; requires exclusive machine access"]
    fn lazy_catch_up_leaves_the_eager_cache() {
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let size = file.metadata().unwrap().len();
        let prompt = [
            1642, 632, 32779, 401, 1147, 855, 6245, 11, 401, 185523, 12371, 874, 220,
        ];
        let tokens = 400;
        let mut model =
            NativeModel::load(BufReader::new(file), size, prompt.len() + tokens + 32).unwrap();
        model.enable_speculation().unwrap();
        let mut head = MtpHead::load(
            &model,
            env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF"),
        )
        .unwrap();
        head.set_variants(&["high:131072".parse().unwrap()])
            .unwrap();
        let first = prefill_with_head(&mut model, &mut head, &prompt).unwrap();
        let start = model.position;
        let ranges: Vec<_> = model.bindings.reset_ranges().collect();
        let saved: Vec<Vec<u8>> = ranges
            .iter()
            .map(|r| {
                buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                    .unwrap()
                    .to_vec()
            })
            .collect();
        let work = *head.plan.work();
        let saved_pending = buffer_bytes(&mut head.buffers, work.pending, WIDTH_BYTES)
            .unwrap()
            .to_vec();
        let mut runs = Vec::new();
        for lazy in [false, true] {
            for (r, bytes) in ranges.iter().zip(&saved) {
                buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                    .unwrap()
                    .copy_from_slice(bytes);
            }
            buffer_bytes(&mut head.buffers, work.pending, WIDTH_BYTES)
                .unwrap()
                .copy_from_slice(&saved_pending);
            // Garbage in every slot past the prompt, so that a slot the
            // catch-up should have written and did not cannot pass.
            let fill = if lazy { 0x7f } else { 0x3c };
            for cache in [work.key_cache, work.value_cache] {
                let past = Slice {
                    byte_offset: cache.byte_offset + start * KV_SLOT_BYTES,
                    ..cache
                };
                buffer_bytes(&mut head.buffers, past, (tokens + 16) * KV_SLOT_BYTES)
                    .unwrap()
                    .fill(fill);
            }
            model.position = start;
            head.ring = if lazy { 12 } else { BACKLOG_ROWS };
            let catch_up = if lazy { CatchUp::Lazy } else { CatchUp::Eager };
            let (ids, stats) = generate_mtp(
                &mut model,
                &mut head,
                &prompt,
                first,
                tokens,
                u32::MAX,
                catch_up,
            )
            .unwrap();
            if lazy {
                assert!(
                    stats.flushes > 0,
                    "the ring's bound never forced a catch-up"
                );
                let end = model.position;
                let handles = head.handles(&model);
                let base = model.handles.len();
                let command = Pending::begin(&model.queue).unwrap();
                {
                    let mut e = unsafe {
                        MetalEncoder::new(command.encoder.0, &model.pipelines, &handles).unwrap()
                    };
                    head.encode_backlog(&mut e, &model.bindings, base, end)
                        .unwrap();
                }
                command.finish().unwrap();
                head.drop_backlog(end);
            }
            let end = model.position;
            let cache: Vec<Vec<u8>> = [work.key_cache, work.value_cache]
                .iter()
                .map(|&c| {
                    buffer_bytes(&mut head.buffers, c, end * KV_SLOT_BYTES)
                        .unwrap()
                        .to_vec()
                })
                .collect();
            println!("LAZY_CHECK lazy={lazy} end={end} passes={} lookup={:?} head={:?} drafted={} flushes={} tails={}",
                stats.total(), stats.lookup, stats.head, stats.drafted, stats.flushes, stats.clock.submissions);
            runs.push((
                ids,
                end,
                (stats.passes, stats.lookup, stats.head, stats.drafted),
                cache,
            ));
        }
        head.ring = BACKLOG_ROWS;
        let (eager, lazy) = (&runs[0], &runs[1]);
        assert_eq!(eager.0, lazy.0, "generated IDs");
        assert_eq!(eager.1, lazy.1, "final position");
        assert_eq!(eager.2, lazy.2, "passes, sources, verdicts and drafts");
        assert!(eager.3 == lazy.3, "the head's K/V slots differ");
    }
}

#[cfg(test)]
mod measurement {
    use super::*;
    use std::{env, io::BufReader};

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    }

    /// GPU time of the head's pieces, each in a command buffer of its own,
    /// at 13 tokens of context (Don Quixote) and at 3,000 (the Python
    /// fixture). Rounds alternate the order of the pieces; an A/A pair of the
    /// one-token chain gives the instrument's noise.
    #[test]
    #[ignore = "loads OmniCoder and the MTP head and times Metal work; requires exclusive inference access"]
    fn measure_draft_cost() {
        let file =
            File::open(env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0")).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader = BufReader::new(file);
        let tokenizer =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
                .unwrap();
        let python = crate::text::encode(
            &tokenizer,
            include_str!("../tests/fixtures/python_decode_3000.py"),
        )
        .unwrap();
        assert_eq!(python.len(), 3000);
        let quijote = [
            1642, 632, 32779, 401, 1147, 855, 6245, 11, 401, 185523, 12371, 874, 220,
        ];
        let rounds: usize = env::var("LWIE_TEST_ROUNDS").map_or(21, |v| v.parse().unwrap());
        let mut model = NativeModel::load(reader, size, 3100).unwrap();
        let mut head = MtpHead::load(
            &model,
            env::var_os("LWIE_MTP_GGUF").expect("point at the MTP GGUF"),
        )
        .unwrap();
        let variants =
            DraftVocab::parse_list(&env::var("LWIE_MTP_VOCAB").unwrap_or_else(|_| "exact".into()))
                .unwrap();
        head.set_variants(&variants).unwrap();
        println!(
            "MTP_COST kv_fp16={KV_FP16_ENABLED} resident_bytes={} variants={variants:?}",
            head.resident_bytes()
        );
        for (name, prompt) in [("quijote", &quijote[..]), ("python", &python[..])] {
            model.reset().unwrap();
            head.reset(0).unwrap();
            let shadow = head.shadow_greedy(&mut model, prompt, 4).unwrap();
            let mut parts = vec![
                Part::Layer,
                Part::CatchUp { rows: 1 },
                Part::CatchUp { rows: 4 },
            ];
            for v in 0..variants.len() {
                parts.push(Part::Vocab { variant: v });
                for k in 1..=4 {
                    parts.push(Part::Chain { variant: v, k });
                }
            }
            let mut times = vec![Vec::new(); parts.len()];
            let mut noise = Vec::new();
            for _ in 0..2 {
                for &part in &parts {
                    head.time(&mut model, part).unwrap();
                }
            }
            for round in 0..rounds {
                let order: Vec<usize> = if round % 2 == 0 {
                    (0..parts.len()).collect()
                } else {
                    (0..parts.len()).rev().collect()
                };
                for i in order {
                    times[i].push(head.time(&mut model, parts[i]).unwrap());
                }
                let a = head
                    .time(&mut model, Part::Chain { variant: 0, k: 1 })
                    .unwrap();
                let b = head
                    .time(&mut model, Part::Chain { variant: 0, k: 1 })
                    .unwrap();
                noise.push((a - b).abs());
            }
            // The timed chains drafted what the shadow step drafted.
            assert_eq!(
                head.read_drafts(4).unwrap(),
                shadow.drafts,
                "{name}: timing changed the drafts"
            );
            for (part, t) in parts.iter().zip(&mut times) {
                let (low, high) = (
                    t.iter().copied().fold(f64::MAX, f64::min),
                    t.iter().copied().fold(f64::MIN, f64::max),
                );
                println!("MTP_COST text={name} context={} part={part:?} gpu_ms median={:.4} min={low:.4} max={high:.4} n={}",
                    prompt.len(), median(t), t.len());
            }
            let worst = noise.iter().copied().fold(0.0, f64::max);
            println!(
                "MTP_COST text={name} context={} aa_chain1_abs_diff_ms median={:.4} max={worst:.4}",
                prompt.len(),
                median(&mut noise)
            );
        }
    }
}

#[cfg(feature = "sequences")]
#[derive(Clone, Copy)]
pub(crate) struct DraftLane {
    pub sequence: usize,
    pub position: usize,
    pub anchor: u32,
    pub length: usize,
}

#[cfg(feature = "sequences")]
impl MtpHead {
    /// The two draft columns share projections. Attention and vocabulary
    /// retain their own sequence's cache, origin, policy and token slots.
    /// Both catch-ups must have consumed the trunk's final rows first.
    pub(crate) fn encode_paired_drafts(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        lanes: [DraftLane; 2],
        prepared: bool,
    ) -> io::Result<()> {
        if !KV_FP16_ENABLED
            || lanes[0].sequence == lanes[1].sequence
            || lanes
                .iter()
                .any(|lane| !(1..=MAX_DRAFT).contains(&lane.length))
        {
            return Err(bad("Invalid paired MTP draft"));
        }
        for lane in lanes {
            self.select(lane.sequence)?;
            self.slot(
                lane.position
                    .checked_add(lane.length - 1)
                    .ok_or_else(|| bad("Draft position overflow"))?,
            )?;
        }
        let prepared = prepared
            && b.vocab_prune.is_some()
            && lanes.iter().all(|lane| {
                let subset = if lane.sequence == self.selected() {
                    &self.subset
                } else {
                    &self.parked[lane.sequence].subset
                };
                self.prepared_subset(subset)
            });
        let shared = lanes[0].length.min(lanes[1].length);
        let work = spec.mtp_draft_work();
        let weights = *self.plan.weights();
        for index in 0..shared {
            for (column, lane) in lanes.iter().enumerate() {
                self.select(lane.sequence)?;
                let (token, hidden) = if index == 0 {
                    (Token::Host(lane.anchor), self.pending(base))
                } else {
                    (
                        Token::Drafted(self.token_slot(base, 0, index - 1)),
                        self.slice(self.plan.work().hidden_out, base),
                    )
                };
                self.encode_concat(e, b, base, token, hidden, work.query.at(column))?;
            }
            self.encode_joint_layer(
                e,
                b,
                base,
                &weights,
                work,
                DraftProducts::PAIR,
                &lanes,
                index,
            )?;
            if prepared {
                self.encode_prepared_pair_vocab(e, b, base, spec, work, lanes, index)?;
                continue;
            }
            for (column, lane) in lanes.iter().enumerate() {
                self.select(lane.sequence)?;
                let hidden = self.slice(self.plan.work().hidden_out, base);
                residual_rms::encode(
                    e,
                    work.residual.at(column),
                    Some(work.projected.at(column)),
                    self.slice(weights.shared_head_norm, base),
                    hidden,
                    EPSILON,
                )?;
                e.buffer_barrier()?;
                self.encode_draft_row(e, b, base, index, lane.length)?;
                self.encode_vocab(e, b, base, 0, self.token_slot(base, 0, index), false)?;
            }
        }
        for lane in lanes {
            if lane.length == shared {
                continue;
            }
            self.select(lane.sequence)?;
            let previous = Token::Drafted(self.token_slot(base, 0, shared - 1));
            let hidden = self.slice(self.plan.work().hidden_out, base);
            self.encode_draft_from(
                e,
                b,
                base,
                previous,
                hidden,
                lane.position,
                shared,
                lane.length,
                0,
                prepared,
            )?;
        }
        Ok(())
    }

    /// The head's block for one draft of each lane, a column each, up to its last normalization.
    #[allow(clippy::too_many_arguments)] // One layer and where it runs.
    fn encode_joint_layer(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        w: &head::HeadWeights,
        work: crate::speculate::MtpDraftWork,
        products: DraftProducts,
        lanes: &[DraftLane],
        index: usize,
    ) -> io::Result<()> {
        use crate::{
            metal::SpecLayout::{DownTile, GateUp, RowBlocks},
            qwen35::{FFN, KV_WIDTH},
        };
        let width = WIDTH as u32;
        let ffn = FFN as u32;
        let kv = KV_WIDTH as u32;
        let at = |s| rebase(s, base);
        products.project(
            e,
            RowBlocks,
            [width, 2 * width],
            &[at(w.eh_proj)],
            work.query,
            work.residual,
        )?;
        e.buffer_barrier()?;
        for column in 0..lanes.len() {
            residual_rms::encode(
                e,
                work.residual.at(column),
                None,
                at(w.attn_norm),
                work.normalized.at(column),
                EPSILON,
            )?;
        }
        e.buffer_barrier()?;
        products.project(
            e,
            RowBlocks,
            [2 * width, width],
            &[at(w.q)],
            work.normalized,
            work.query,
        )?;
        products.project(
            e,
            RowBlocks,
            [kv, width],
            &[at(w.k)],
            work.normalized,
            work.projected,
        )?;
        products.project(
            e,
            RowBlocks,
            [kv, width],
            &[at(w.v)],
            work.normalized,
            work.mixed,
        )?;
        e.buffer_barrier()?;

        let attention_weights = attention::Weights {
            query_gate: at(w.q),
            key: at(w.k),
            value: at(w.v),
            query_norm: at(w.q_norm),
            key_norm: at(w.k_norm),
            output: at(w.output),
        };
        for (column, lane) in lanes.iter().enumerate() {
            self.select(lane.sequence)?;
            let cache = self.plan.work();
            let shared = b
                .workspace
                .attention(3)
                .ok_or_else(|| bad("Layer 3 is not an attention layer"))?;
            let lane_work = attention::Workspace {
                input: work.normalized.at(column),
                query_gate: work.query.at(column),
                key_cache: at(cache.key_cache),
                value_cache: at(cache.value_cache),
                rotation_table: Self::at(shared.rotation_table, self.origin * ROTATION_ROW_BYTES),
                mixed: work.mixed.at(column),
                output: work.projected.at(column),
                ..shared
            };
            self.attention.mix_projected(
                e,
                &attention_weights,
                &lane_work,
                lane.position + index - self.origin,
            )?;
        }
        products.project(
            e,
            RowBlocks,
            [width, width],
            &[at(w.output)],
            work.mixed,
            work.projected,
        )?;
        e.buffer_barrier()?;
        for column in 0..lanes.len() {
            residual_rms::encode(
                e,
                work.residual.at(column),
                Some(work.projected.at(column)),
                at(w.post_attention_norm),
                work.normalized.at(column),
                EPSILON,
            )?;
        }
        e.buffer_barrier()?;
        products.project(
            e,
            GateUp,
            [ffn, width],
            &[at(w.ffn_gate), at(w.ffn_up)],
            work.normalized,
            work.activated,
        )?;
        e.buffer_barrier()?;
        products.project(
            e,
            DownTile,
            [width, ffn],
            &[at(w.ffn_down)],
            work.activated,
            work.projected,
        )?;
        e.buffer_barrier()
    }
}

#[cfg(all(feature = "sequences", feature = "kv-fp16"))]
#[derive(Clone, Copy)]
pub(crate) struct CatchUpLane<const N: usize> {
    pub sequence: usize,
    pub position: usize,
    pub tokens: [u32; N],
    pub preceding: [Slice; N],
    pub next_pending: Slice,
}

#[cfg(all(feature = "sequences", feature = "kv-fp16"))]
impl MtpHead {
    /// Share the three Q8 projections for an equal committed span on both lanes.
    pub(crate) fn encode_paired_catch_up<const N: usize>(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        lanes: [CatchUpLane<N>; 2],
    ) -> io::Result<()> {
        use crate::{
            metal::{SpecLayout::RowBlocks, SpecWidth},
            qwen35::KV_WIDTH,
            speculate::Plane,
        };

        if !KV_FP16_ENABLED || lanes[0].sequence == lanes[1].sequence {
            return Err(bad("Paired MTP catch-up requires two FP16 caches"));
        }
        let columns = match N {
            1 => SpecWidth::Two,
            2 => SpecWidth::Four,
            _ => {
                return Err(bad(
                    "Paired MTP catch-up requires one or two committed rows per lane",
                ))
            }
        };
        let project = |e: &mut _,
                       [rows, columns_in]: [u32; 2],
                       weights: Slice,
                       input: Plane,
                       output: Plane| {
            crate::spec_q8::Projection {
                layout: RowBlocks,
                width: columns,
                rows,
                columns: columns_in,
                x_stride: input.stride as u32,
                y_stride: output.stride as u32,
            }
            .encode(e, &[weights], input.at(0), output.at(0))
        };
        let work = spec.mtp_draft_work();
        let w = *self.plan.weights();
        let at = |s| rebase(s, base);
        // Read both lanes' predecessors and seed both pending rows before
        // normalizing either residual into the aliased final-row plane.
        for (i, lane) in lanes.iter().enumerate() {
            self.select(lane.sequence)?;
            let last = lane
                .position
                .checked_add(N - 1)
                .ok_or_else(|| bad("Catch-up position overflow"))?;
            self.slot(last)?;
            for (j, token) in lane.tokens.into_iter().enumerate() {
                self.encode_concat(
                    e,
                    b,
                    base,
                    Token::Host(token),
                    lane.preceding[j],
                    work.query.at(i * N + j),
                )?;
            }
            self.encode_keep(e, base, lane.next_pending)?;
        }
        let width = WIDTH as u32;
        let kv = KV_WIDTH as u32;
        project(
            e,
            [width, 2 * width],
            at(w.eh_proj),
            work.query,
            work.residual,
        )?;
        e.buffer_barrier()?;
        for i in 0..2 * N {
            residual_rms::encode(
                e,
                work.residual.at(i),
                None,
                at(w.attn_norm),
                work.normalized.at(i),
                EPSILON,
            )?;
        }
        e.buffer_barrier()?;
        project(e, [kv, width], at(w.k), work.normalized, work.projected)?;
        project(e, [kv, width], at(w.v), work.normalized, work.mixed)?;
        e.buffer_barrier()?;
        for (i, lane) in lanes.iter().enumerate() {
            self.select(lane.sequence)?;
            let cache = self.plan.work();
            for j in 0..N {
                let position = lane.position + j;
                let slot = self.slot(position)?;
                let key = Self::at(at(cache.key_cache), slot.byte_offset);
                let value = Self::at(at(cache.value_cache), slot.byte_offset);
                let column = i * N + j;
                let rotation =
                    Self::at(b.workspace.rotation().start, position * ROTATION_ROW_BYTES);
                e.dispatch(
                    Kernel::PrepareHeads,
                    ATTENTION_INPUTS_THREADGROUPS,
                    ATTENTION_INPUTS_THREADS_PER_GROUP,
                    &[
                        work.query.at(column),
                        work.projected.at(column),
                        at(w.q_norm),
                        at(w.k_norm),
                        rotation,
                    ],
                    Some((5, &self.epsilon)),
                )?;
                e.buffer_barrier()?;
                e.dispatch(
                    Kernel::PackKvF16,
                    2,
                    128,
                    &[work.projected.at(column), work.mixed.at(column), key, value],
                    None,
                )?;
                e.buffer_barrier()?;
            }
        }
        Ok(())
    }
}

/// The kernels behind the shared projections of several drafts.
#[cfg(feature = "sequences")]
#[derive(Clone, Copy)]
struct DraftProducts {
    width: crate::metal::SpecWidth,
    /// The matrix units round, which a draft may: the trunk's pass verifies it.
    matrix: bool,
}

#[cfg(feature = "sequences")]
impl DraftProducts {
    const PAIR: Self = Self {
        width: crate::metal::SpecWidth::Two,
        matrix: false,
    };

    #[cfg(feature = "kv-fp16")]
    fn for_columns(n: usize, matrix: bool) -> io::Result<Self> {
        let width = crate::speculate::width_within(n, usize::MAX, matrix)
            .ok_or_else(|| bad("More MTP columns than a pass holds"))?;
        Ok(Self {
            width,
            matrix: matrix && crate::spec_matrix::kernels(width).is_some(),
        })
    }

    fn project(
        self,
        e: &mut impl Encoder,
        layout: crate::metal::SpecLayout,
        [rows, columns]: [u32; 2],
        weights: &[Slice],
        input: crate::speculate::Plane,
        output: crate::speculate::Plane,
    ) -> io::Result<()> {
        let projection = crate::spec_q8::Projection {
            layout,
            width: self.width,
            rows,
            columns,
            x_stride: input.stride as u32,
            y_stride: output.stride as u32,
        };
        if self.matrix {
            return projection.encode_matrix(e, weights, input.at(0), output.at(0));
        }
        projection.encode(e, weights, input.at(0), output.at(0))
    }
}

/// One sequence's share of the head's work after a joint pass, as
/// [`MtpHead::encode_lane_tail`] takes it.
#[cfg(all(feature = "sequences", feature = "kv-fp16"))]
#[derive(Clone, Copy)]
pub(crate) struct GroupTail<'a> {
    pub sequence: usize,
    pub start: usize,
    pub column: usize,
    pub kept: &'a [u32],
    pub anchor: u32,
    pub depth: usize,
    pub reuse_anchor: bool,
}

#[cfg(all(feature = "sequences", feature = "kv-fp16"))]
impl MtpHead {
    /// `encode_lane_tail` for several sequences at once: one read of the
    /// head's weights catches all of them up, and one makes a draft for each.
    /// `matrix` lets products of more than four columns round.
    #[allow(clippy::too_many_arguments)] // One group and where it runs.
    pub(crate) fn encode_group_tails(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        tails: &[GroupTail<'_>],
        matrix: bool,
        prepared: bool,
    ) -> io::Result<()> {
        if tails
            .iter()
            .enumerate()
            .any(|(i, t)| tails[..i].iter().any(|o| o.sequence == t.sequence))
        {
            return Err(bad("A sequence appears twice in a group of drafts"));
        }
        self.encode_group_catch_up(e, b, base, spec, tails, matrix)?;
        // Longer drafts first, so the lanes that still draft are always the first columns.
        let mut lanes: Vec<DraftLane> = tails
            .iter()
            .filter(|t| t.depth > 0)
            .map(|t| DraftLane {
                sequence: t.sequence,
                position: t.start + t.kept.len(),
                anchor: t.anchor,
                length: t.depth,
            })
            .collect();
        lanes.sort_by_key(|lane| std::cmp::Reverse(lane.length));
        // Two lanes also share the read of the vocabulary.
        if let [a, b_lane] = lanes[..] {
            return self.encode_paired_drafts(e, b, base, spec, [a, b_lane], prepared);
        }
        self.encode_group_drafts(e, b, base, spec, &lanes, matrix, prepared)
    }

    fn encode_group_catch_up(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        tails: &[GroupTail<'_>],
        matrix: bool,
    ) -> io::Result<()> {
        use crate::{metal::SpecLayout::RowBlocks, qwen35::KV_WIDTH};
        // Sequence, position, token and the hidden state before it: a column each.
        let mut rows = Vec::new();
        for tail in tails {
            self.select(tail.sequence)?;
            for (r, &token) in tail
                .kept
                .iter()
                .enumerate()
                .skip(usize::from(tail.reuse_anchor))
            {
                let position = tail.start + r;
                if position < self.origin {
                    continue;
                }
                self.slot(position)?;
                let hidden = if r == 0 {
                    self.pending(base)
                } else {
                    spec.final_row(tail.column + r - 1)
                };
                rows.push((tail.sequence, position, token, hidden));
            }
        }
        if rows.len() > spec.columns() {
            return Err(bad("More MTP columns than a pass holds"));
        }
        let work = spec.mtp_draft_work();
        let w = *self.plan.weights();
        let at = |s| rebase(s, base);
        // Every predecessor is read before a normalization writes over the final rows.
        for (column, &(sequence, _, token, hidden)) in rows.iter().enumerate() {
            self.select(sequence)?;
            self.encode_concat(
                e,
                b,
                base,
                Token::Host(token),
                hidden,
                work.query.at(column),
            )?;
        }
        for tail in tails.iter().filter(|t| !t.kept.is_empty()) {
            self.select(tail.sequence)?;
            self.encode_keep(e, base, spec.final_row(tail.column + tail.kept.len() - 1))?;
        }
        if rows.is_empty() {
            return Ok(());
        }
        let products = DraftProducts::for_columns(rows.len(), matrix)?;
        let (width, kv) = (WIDTH as u32, KV_WIDTH as u32);
        products.project(
            e,
            RowBlocks,
            [width, 2 * width],
            &[at(w.eh_proj)],
            work.query,
            work.residual,
        )?;
        e.buffer_barrier()?;
        for column in 0..rows.len() {
            residual_rms::encode(
                e,
                work.residual.at(column),
                None,
                at(w.attn_norm),
                work.normalized.at(column),
                EPSILON,
            )?;
        }
        e.buffer_barrier()?;
        products.project(
            e,
            RowBlocks,
            [kv, width],
            &[at(w.k)],
            work.normalized,
            work.projected,
        )?;
        products.project(
            e,
            RowBlocks,
            [kv, width],
            &[at(w.v)],
            work.normalized,
            work.mixed,
        )?;
        e.buffer_barrier()?;
        for (column, &(_, position, ..)) in rows.iter().enumerate() {
            let rotation = Self::at(b.workspace.rotation().start, position * ROTATION_ROW_BYTES);
            e.dispatch(
                Kernel::PrepareHeads,
                ATTENTION_INPUTS_THREADGROUPS,
                ATTENTION_INPUTS_THREADS_PER_GROUP,
                &[
                    work.query.at(column),
                    work.projected.at(column),
                    at(w.q_norm),
                    at(w.k_norm),
                    rotation,
                ],
                Some((5, &self.epsilon)),
            )?;
        }
        e.buffer_barrier()?;
        for (column, &(sequence, position, ..)) in rows.iter().enumerate() {
            self.select(sequence)?;
            let (cache, slot) = (*self.plan.work(), self.slot(position)?);
            e.dispatch(
                Kernel::PackKvF16,
                2,
                128,
                &[
                    work.projected.at(column),
                    work.mixed.at(column),
                    Self::at(at(cache.key_cache), slot.byte_offset),
                    Self::at(at(cache.value_cache), slot.byte_offset),
                ],
                None,
            )?;
        }
        e.buffer_barrier()
    }

    /// `lanes` come with the longest draft first.
    #[allow(clippy::too_many_arguments)] // One group and where it runs.
    fn encode_group_drafts(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        lanes: &[DraftLane],
        matrix: bool,
        prepared: bool,
    ) -> io::Result<()> {
        if lanes.len() > spec.columns()
            || lanes
                .iter()
                .any(|lane| !(1..=MAX_DRAFT).contains(&lane.length))
        {
            return Err(bad("Invalid group of MTP drafts"));
        }
        for lane in lanes {
            self.select(lane.sequence)?;
            self.slot(lane.position + lane.length - 1)?;
        }
        let work = spec.mtp_draft_work();
        let weights = *self.plan.weights();
        for index in 0..lanes.first().map_or(0, |lane| lane.length) {
            let live = &lanes[..lanes.iter().take_while(|lane| lane.length > index).count()];
            for (column, lane) in live.iter().enumerate() {
                self.select(lane.sequence)?;
                let (token, hidden) = if index == 0 {
                    (Token::Host(lane.anchor), self.pending(base))
                } else {
                    (
                        Token::Drafted(self.token_slot(base, 0, index - 1)),
                        self.slice(self.plan.work().hidden_out, base),
                    )
                };
                self.encode_concat(e, b, base, token, hidden, work.query.at(column))?;
            }
            self.encode_joint_layer(
                e,
                b,
                base,
                &weights,
                work,
                DraftProducts::for_columns(live.len(), matrix)?,
                live,
                index,
            )?;
            for (column, lane) in live.iter().enumerate() {
                self.select(lane.sequence)?;
                residual_rms::encode(
                    e,
                    work.residual.at(column),
                    Some(work.projected.at(column)),
                    self.slice(weights.shared_head_norm, base),
                    self.slice(self.plan.work().hidden_out, base),
                    EPSILON,
                )?;
            }
            e.buffer_barrier()?;
            for lane in live {
                self.select(lane.sequence)?;
                self.encode_draft_row(e, b, base, index, lane.length)?;
                self.encode_vocab(e, b, base, 0, self.token_slot(base, 0, index), prepared)?;
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "sequences", feature = "kv-fp16"))]
#[path = "mtp_paired_check.rs"]
mod mtp_paired_check;

#[cfg(all(test, feature = "sequences"))]
#[path = "head_anchor_audit.rs"]
pub(crate) mod anchor_audit;

#[cfg(all(test, feature = "sequences"))]
#[path = "mtp_prepared_vocab_check.rs"]
mod mtp_prepared_vocab_check;

#[cfg(feature = "sequences")]
#[derive(Clone, Copy)]
struct PreparedVocabColumn {
    normalized: Slice,
    high: Slice,
    scores: Slice,
    length: Slice,
    mapping: Slice,
    token: Slice,
    rows: u32,
}

#[cfg(feature = "sequences")]
impl MtpHead {
    fn prepared_subset(&self, subset: &DraftSubset) -> bool {
        !subset.full
            && self.variants == [DraftVocab::Context(PREPARED_VOCAB_PREFIX)]
            && subset
                .canonical_vocab
                .as_ref()
                .zip(self.prepared_vocab.as_ref())
                .is_some_and(|(subset, head)| std::rc::Rc::ptr_eq(subset, head))
    }

    fn encode_prepared_pair_vocab(
        &mut self,
        e: &mut impl Encoder,
        b: &Bindings,
        base: usize,
        spec: &crate::speculate::Scratch,
        work: crate::speculate::MtpDraftWork,
        lanes: [DraftLane; 2],
        index: usize,
    ) -> io::Result<()> {
        let arena = b
            .vocab_prune
            .ok_or_else(|| bad("Prepared MTP scoring requires packed vocabulary"))?;
        let tiles = b.workspace.output().tiles;
        let weights = self.plan.weights().shared_head_norm;
        let mut columns = [None; 2];
        for (i, lane) in lanes.iter().enumerate() {
            self.select(lane.sequence)?;
            let k = self.plan.work();
            let normalized = self.slice(k.hidden_out, base);
            residual_rms::encode(
                e,
                work.residual.at(i),
                Some(work.projected.at(i)),
                self.slice(weights, base),
                normalized,
                EPSILON,
            )?;
            columns[i] = Some(PreparedVocabColumn {
                normalized,
                high: self.slice(k.vocab_rows, base),
                rows: self.subset.ids.len() as u32,
                scores: spec.logits(i),
                length: Self::at(arena, prune::NORM + i * 4),
                mapping: self.slice(k.vocab_ids, base),
                token: self.token_slot(base, 0, index),
            });
        }
        let [Some(a), Some(b_column)] = columns else {
            return Err(bad("Invalid prepared MTP pair"));
        };
        e.buffer_barrier()?;
        for lane in lanes {
            self.select(lane.sequence)?;
            self.encode_draft_row(e, b, base, index, lane.length)?;
        }
        for c in [a, b_column] {
            e.dispatch(Kernel::VocabNorm, 1, 128, &[c.normalized, c.length], None)?;
        }
        e.buffer_barrier()?;
        // Both shortlists start with the identical immutable packed rows.
        // Verification and catch-up have consumed both speculative logits.
        e.dispatch(
            Kernel::MtpHighPair,
            PREPARED_VOCAB_PREFIX / 16,
            256,
            &[
                b.output,
                a.normalized,
                b_column.normalized,
                a.scores,
                b_column.scores,
                a.length,
                b_column.length,
            ],
            Some((7, &PREPARED_VOCAB_PREFIX.to_le_bytes())),
        )?;
        e.buffer_barrier()?;
        let edge = PREPARED_VOCAB_PREFIX as usize;
        for c in [a, b_column] {
            if c.rows > PREPARED_VOCAB_PREFIX {
                e.dispatch(
                    Kernel::VocabHigh,
                    (c.rows - PREPARED_VOCAB_PREFIX).div_ceil(4),
                    128,
                    &[
                        Self::at(c.high, edge * head::HIGH_ROW_BYTES),
                        c.normalized,
                        Self::at(arena, edge * 8),
                        Self::at(c.scores, edge * 4),
                        Self::at(arena, prune::BOUNDS + edge * 4),
                        c.length,
                    ],
                    None,
                )?;
                e.buffer_barrier()?;
            }
            encode_argmax(e, c.scores, tiles, c.token, c.rows)?;
            e.dispatch(
                Kernel::MtpMap,
                1,
                32,
                &[c.token, c.mapping],
                Some((2, &c.rows.to_le_bytes())),
            )?;
            e.buffer_barrier()?;
        }
        Ok(())
    }
}

#[cfg(feature = "bench-mtp")]
#[path = "fixed_mtp.rs"]
pub mod fixed;
