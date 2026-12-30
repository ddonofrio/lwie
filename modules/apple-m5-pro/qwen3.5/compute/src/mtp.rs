//! The model's own multi-token-prediction (MTP) head as a draft proposer:
//! the pure half. It names and checks the head's 15 tensors in a second GGUF,
//! plans where they and the head's own work ranges live, sizes the draft
//! vocabulary variants, and turns recorded drafts into the acceptance a
//! speculative loop would have seen. The GPU half is
//! `native_model::mtp`; nothing here opens a device or reads tensor payload.
//!
//! Qwen3.5-9B ships one extra decoder layer, `blk.32`, that takes the trunk's
//! final normalized hidden state `h` at position p - 1 and the embedding of
//! the token at position p, and predicts the token at p + 1:
//! `x = eh_proj · [RMSNorm(embedding)·enorm, RMSNorm(h)·hnorm]`, one
//! full-attention block shaped like the trunk's attention layers over the
//! head's own K/V cache, then `RMSNorm(x)·shared_head_norm`, the model's own
//! output matrix and the arg-max. The normalized output is the next `h` of a
//! chained draft.
use std::{io::{self, Read, Seek}, mem::size_of};

use crate::{
    attention_inputs::KV_SLOT_BYTES,
    gguf::{self, Directory, Tensor, TensorType},
    metal::Slice,
    propose::Proposer,
    qwen35::{FFN, HEAD, KV_WIDTH, VOCABULARY, WIDTH},
    simulate::{replay, Replay},
    weights::WeightPlan,
};

/// The head is stored as the layer after the trunk's 32.
pub const HEAD_LAYER: usize = 32;
/// Bytes of the 15 head tensors at Q8_0 and F32, as the GGUF stores them.
pub const HEAD_BYTES: u64 = 258_557_952;
/// Longest chain one draft call produces.
pub const MAX_DRAFT: usize = 8;
/// Vocabulary variants one shadow run can draft with side by side.
pub const MAX_VARIANTS: usize = 4;
/// Rows of the backlog ring that a lazy catch-up keeps the trunk's final
/// hidden states in until the head needs them: 16 MiB.
pub const BACKLOG_ROWS: usize = 1024;
/// Most rows a per-request draft vocabulary (`DraftVocab::Context`) holds.
pub const CONTEXT_ROWS: usize = 32_768;
/// Bytes of one output row's high planes in the `vocab-prune` layout.
pub const HIGH_ROW_BYTES: usize = WIDTH as usize / 32 * 18;

fn invalid(message: String) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, message) }

/// The head's tensors, borrowed from the second file's directory.
pub struct HeadLayout<'a> {
    pub eh_proj: &'a Tensor,
    pub enorm: &'a Tensor,
    pub hnorm: &'a Tensor,
    pub shared_head_norm: &'a Tensor,
    pub attn_norm: &'a Tensor,
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub q_norm: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub output: &'a Tensor,
    pub post_attention_norm: &'a Tensor,
    pub ffn_gate: &'a Tensor,
    pub ffn_up: &'a Tensor,
    pub ffn_down: &'a Tensor,
}

impl<'a> HeadLayout<'a> {
    /// In the order the head uses them, which is also their resident order.
    pub fn tensors(&self) -> [&'a Tensor; 15] {
        [self.enorm, self.hnorm, self.eh_proj, self.attn_norm, self.q, self.k, self.v, self.q_norm,
         self.k_norm, self.output, self.post_attention_norm, self.ffn_gate, self.ffn_up, self.ffn_down,
         self.shared_head_norm]
    }
}

/// Find the 15 `blk.32.*` head tensors by name and check each shape and type.
/// Every other tensor of the file, the trunk's included, is ignored: the
/// head uses the trunk's embedding and output matrix already resident.
pub fn bind_head(directory: &Directory) -> io::Result<HeadLayout<'_>> {
    use TensorType::{F32, Q8_0};
    let get = |suffix: &str, dimensions: &[u64], kind: TensorType| -> io::Result<&Tensor> {
        let name = format!("blk.{HEAD_LAYER}.{suffix}");
        let mut found = directory.tensors.iter().filter(|t| t.name == name);
        let tensor = found.next().ok_or_else(|| invalid(format!("MTP head tensor {name} is missing")))?;
        if found.next().is_some() {
            return Err(invalid(format!("MTP head tensor {name} appears twice")));
        }
        if tensor.dimensions != dimensions || tensor.kind != kind {
            return Err(invalid(format!("MTP head tensor {name} has {:?} {:?}; expected {dimensions:?} {kind:?}",
                tensor.dimensions, tensor.kind)));
        }
        Ok(tensor)
    };
    Ok(HeadLayout {
        eh_proj: get("nextn.eh_proj.weight", &[2 * WIDTH, WIDTH], Q8_0)?,
        enorm: get("nextn.enorm.weight", &[WIDTH], F32)?,
        hnorm: get("nextn.hnorm.weight", &[WIDTH], F32)?,
        shared_head_norm: get("nextn.shared_head_norm.weight", &[WIDTH], F32)?,
        attn_norm: get("attn_norm.weight", &[WIDTH], F32)?,
        q: get("attn_q.weight", &[WIDTH, 2 * WIDTH], Q8_0)?,
        k: get("attn_k.weight", &[WIDTH, KV_WIDTH], Q8_0)?,
        v: get("attn_v.weight", &[WIDTH, KV_WIDTH], Q8_0)?,
        q_norm: get("attn_q_norm.weight", &[HEAD], F32)?,
        k_norm: get("attn_k_norm.weight", &[HEAD], F32)?,
        output: get("attn_output.weight", &[WIDTH, WIDTH], Q8_0)?,
        post_attention_norm: get("post_attention_norm.weight", &[WIDTH], F32)?,
        ffn_gate: get("ffn_gate.weight", &[WIDTH, FFN], Q8_0)?,
        ffn_up: get("ffn_up.weight", &[WIDTH, FFN], Q8_0)?,
        ffn_down: get("ffn_down.weight", &[FFN, WIDTH], Q8_0)?,
    })
}

/// Read the second file's directory with the engine's bounded GGUF reader
/// (Qwen3.5, Q8_0 file type, F32 and Q8_0 tensors only, every span inside
/// the file) and check that it holds the head. Reads no tensor payload.
pub fn read_head<R: Read + Seek>(reader: R, file_len: u64) -> io::Result<Directory> {
    let directory = gguf::inspect(reader, file_len)?;
    bind_head(&directory)?;
    Ok(directory)
}

/// One head tensor to copy from the second file into resident memory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Upload {
    /// Local to the head's buffer table: buffer 0 is the work buffer.
    pub destination: Slice,
    pub source_offset: u64,
    pub byte_len: usize,
    /// Gate and up are stored as the `split-ffn` planes the FFN kernel reads.
    pub split_ffn: bool,
    /// Down is stored as the `ffn-down-tile` tiles the FFN kernel reads.
    pub tile_down: bool,
}

/// Resident head weights, local to the head's buffer table.
#[derive(Clone, Copy, Debug)]
pub struct HeadWeights {
    pub eh_proj: Slice,
    pub enorm: Slice,
    pub hnorm: Slice,
    pub shared_head_norm: Slice,
    pub attn_norm: Slice,
    pub q: Slice,
    pub k: Slice,
    pub v: Slice,
    pub q_norm: Slice,
    pub k_norm: Slice,
    pub output: Slice,
    pub post_attention_norm: Slice,
    pub ffn_gate: Slice,
    pub ffn_up: Slice,
    pub ffn_down: Slice,
}

/// The head's own ranges in work buffer 0. Everything else it computes in
/// lives in the trunk's decode scratch, which is free between trunk steps.
#[derive(Clone, Copy, Debug)]
pub struct HeadWork {
    /// The head's K/V cache: one slot per position of the context capacity,
    /// in the trunk's cache precision and slot layout.
    pub key_cache: Slice,
    pub value_cache: Slice,
    /// The token's embedding, 4,096 FP32.
    pub embedding: Slice,
    /// `[RMSNorm(embedding)·enorm, RMSNorm(h)·hnorm]`, 8,192 FP32.
    pub concat: Slice,
    /// The head layer's residual stream, 4,096 FP32.
    pub residual: Slice,
    /// `RMSNorm(residual)·shared_head_norm`, 4,096 FP32: the input of the
    /// vocabulary step and the `h` of the next drafted token.
    pub hidden_out: Slice,
    /// `hidden_out` of each draft that feeds another one, kept while a draft
    /// may choose a token without a resident embedding row.
    pub draft_rows: Slice,
    /// The trunk's final normalized hidden state of the last position it
    /// processed, 4,096 FP32; zero before the first position.
    pub pending: Slice,
    /// Drafted IDs: `MAX_VARIANTS` chains of `MAX_DRAFT` u32.
    pub tokens: Slice,
    /// Four NaN floats: a cutoff that prunes no vocabulary row.
    pub no_cutoff: Slice,
    /// `BACKLOG_ROWS` rows of 4,096 FP32: the trunk's final normalized hidden
    /// state at position q in row `q % BACKLOG_ROWS`, kept for a lazy catch-up.
    pub backlog: Slice,
    /// The per-request draft vocabulary: the high planes of up to
    /// `CONTEXT_ROWS` output rows, gathered, and the token ID of each.
    pub vocab_rows: Slice,
    pub vocab_ids: Slice,
}

pub struct HeadPlan {
    weights: HeadWeights,
    /// One set of work ranges per sequence, one after the other in buffer 0.
    works: Vec<HeadWork>,
    /// The sequence `work` answers for.
    selected: usize,
    uploads: Vec<Upload>,
    lengths: Vec<usize>,
}

const ALIGNMENT: usize = 256;
const WIDTH_BYTES: usize = WIDTH as usize * size_of::<f32>();

impl HeadPlan {
    /// Place the work ranges in buffer 0 and the weights after it, packed by
    /// the trunk's placement rule. `capacity` is the trunk's context capacity.
    pub fn new(head: &HeadLayout<'_>, capacity: usize, device_limit: usize) -> io::Result<Self> {
        Self::with_sequences(head, capacity, device_limit, 1)
    }

    /// The same plan with one set of work ranges (K/V cache, residual,
    /// pending row, drafted IDs, backlog ring) per sequence, sequence 0
    /// selected; the weights are shared. One sequence gives `new`'s plan.
    pub fn with_sequences(head: &HeadLayout<'_>, capacity: usize, device_limit: usize, sequences: usize)
        -> io::Result<Self>
    {
        let bad = || io::Error::new(io::ErrorKind::InvalidInput, "MTP head plan exceeds device limits");
        if capacity == 0 || sequences == 0 { return Err(bad()); }
        let cache = capacity.checked_mul(KV_SLOT_BYTES).ok_or_else(bad)?;
        let mut used = 0_usize;
        let mut place = |len: usize| -> io::Result<Slice> {
            let start = used.checked_add(ALIGNMENT - 1).ok_or_else(bad)? & !(ALIGNMENT - 1);
            used = start.checked_add(len).ok_or_else(bad)?;
            Ok(Slice { buffer: 0, byte_offset: start })
        };
        let mut works = Vec::with_capacity(sequences);
        for _ in 0..sequences {
            works.push(HeadWork {
                key_cache: place(cache)?,
                value_cache: place(cache)?,
                embedding: place(WIDTH_BYTES)?,
                concat: place(2 * WIDTH_BYTES)?,
                residual: place(WIDTH_BYTES)?,
                hidden_out: place(WIDTH_BYTES)?,
                draft_rows: place((MAX_DRAFT - 1) * WIDTH_BYTES)?,
                pending: place(WIDTH_BYTES)?,
                tokens: place(MAX_VARIANTS * MAX_DRAFT * size_of::<u32>())?,
                no_cutoff: place(4 * size_of::<f32>())?,
                backlog: place(BACKLOG_ROWS * WIDTH_BYTES)?,
                vocab_rows: place(CONTEXT_ROWS * HIGH_ROW_BYTES)?,
                vocab_ids: place(CONTEXT_ROWS * size_of::<u32>())?,
            });
        }
        if used > device_limit { return Err(bad()); }
        let mut lengths = vec![used];

        let tensors = head.tensors();
        let plan = WeightPlan::new(tensors.iter().copied(), u64::try_from(device_limit).map_err(|_| bad())?)?;
        for &len in plan.buffer_lengths() { lengths.push(usize::try_from(len).map_err(|_| bad())?); }
        let resolve = |tensor: &Tensor| -> io::Result<Upload> {
            let item = plan.placement(&tensor.name).ok_or_else(bad)?;
            Ok(Upload {
                destination: Slice { buffer: 1 + item.buffer, byte_offset: usize::try_from(item.offset).map_err(|_| bad())? },
                source_offset: item.source,
                byte_len: usize::try_from(item.len).map_err(|_| bad())?,
                split_ffn: cfg!(feature = "split-ffn")
                    && (std::ptr::eq(tensor, head.ffn_gate) || std::ptr::eq(tensor, head.ffn_up)),
                tile_down: tile_down() && std::ptr::eq(tensor, head.ffn_down),
            })
        };
        let uploads = tensors.iter().map(|&t| resolve(t)).collect::<io::Result<Vec<_>>>()?;
        let at = |tensor: &Tensor| resolve(tensor).map(|u| u.destination);
        let weights = HeadWeights {
            eh_proj: at(head.eh_proj)?, enorm: at(head.enorm)?, hnorm: at(head.hnorm)?,
            shared_head_norm: at(head.shared_head_norm)?, attn_norm: at(head.attn_norm)?,
            q: at(head.q)?, k: at(head.k)?, v: at(head.v)?, q_norm: at(head.q_norm)?, k_norm: at(head.k_norm)?,
            output: at(head.output)?, post_attention_norm: at(head.post_attention_norm)?,
            ffn_gate: at(head.ffn_gate)?, ffn_up: at(head.ffn_up)?, ffn_down: at(head.ffn_down)?,
        };
        Ok(Self { weights, works, selected: 0, uploads, lengths })
    }

    pub fn weights(&self) -> &HeadWeights { &self.weights }
    /// The selected sequence's work ranges.
    pub fn work(&self) -> &HeadWork { &self.works[self.selected] }
    /// Sequence `s`'s work ranges.
    pub fn work_of(&self, s: usize) -> Option<&HeadWork> { self.works.get(s) }
    pub fn sequences(&self) -> usize { self.works.len() }
    /// The sequence `work` answers for.
    pub fn selected(&self) -> usize { self.selected }
    /// Make `s` the sequence `work` answers for.
    pub fn select(&mut self, s: usize) -> io::Result<()> {
        if s >= self.works.len() { return Err(io::Error::new(io::ErrorKind::InvalidInput, "No such sequence")); }
        self.selected = s;
        Ok(())
    }
    pub fn uploads(&self) -> &[Upload] { &self.uploads }
    pub fn buffer_lengths(&self) -> &[usize] { &self.lengths }
    /// Extra resident bytes the head adds to the loaded engine.
    pub fn resident_bytes(&self) -> u64 { self.lengths.iter().map(|&n| n as u64).sum() }
}

#[cfg(feature = "ffn-down-tile")]
fn tile_down() -> bool { crate::ffn::TILE_DOWN }
#[cfg(not(feature = "ffn-down-tile"))]
fn tile_down() -> bool { false }

/// Map a slice of the head's buffer table into the encoder's table, where
/// the head's buffers follow the trunk's `base` buffers.
pub fn rebase(slice: Slice, base: usize) -> Slice {
    Slice { buffer: base + slice.buffer, ..slice }
}

/// How a drafted token is chosen from the head's output. The draft is only a
/// proposal, so anything but `Exact` may trade a little acceptance for bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DraftVocab {
    /// The arg-max over the whole vocabulary, as the trunk selects (through
    /// the pruned selection in a `vocab-prune` build, which is exact).
    Exact,
    /// The exact arg-max over the first N rows only. Byte-BPE token IDs follow
    /// the tokenizer's merge order, so low IDs are the most frequent pieces.
    Rows(u32),
    /// The arg-max of the high-nibble scores of the first N rows of the
    /// `vocab-prune` layout (reads 18 of every 34 bytes). Needs `vocab-prune`.
    High(u32),
    /// The high-nibble arg-max over a vocabulary per request: the first N
    /// rows plus every distinct token of the sequence's prompt and output,
    /// at most `CONTEXT_ROWS`, gathered per sequence. Needs `vocab-prune`.
    Context(u32),
}

impl DraftVocab {
    /// Rows scored per drafted token.
    pub fn rows(self) -> u32 {
        match self {
            Self::Exact => VOCABULARY as u32,
            Self::Rows(n) | Self::High(n) => n,
            Self::Context(_) => CONTEXT_ROWS as u32,
        }
    }

    /// Bytes of the vocabulary matrix the variant reads at most per drafted
    /// token. `Exact` through the pruned selection reads fewer: the high
    /// planes of every row plus the low planes of the rows it cannot prune.
    pub fn weight_bytes(self) -> u64 {
        let blocks = WIDTH / 32;
        match self {
            Self::Exact | Self::Rows(_) => u64::from(self.rows()) * blocks * 34,
            Self::High(n) => u64::from(n) * blocks * 18,
            Self::Context(_) => CONTEXT_ROWS as u64 * blocks * 18,
        }
    }

    /// Threadgroups of the first arg-max reduction, 512 scores each.
    pub fn argmax_tiles(self) -> u32 { self.rows().div_ceil(512) }

    /// A comma-separated list of 1 to `MAX_VARIANTS` variants.
    pub fn parse_list(text: &str) -> io::Result<Vec<Self>> {
        let list = text.split(',').map(str::parse).collect::<io::Result<Vec<_>>>()?;
        if list.len() > MAX_VARIANTS {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "At most four MTP vocabulary variants"));
        }
        Ok(list)
    }
}

impl std::str::FromStr for DraftVocab {
    type Err = io::Error;

    fn from_str(value: &str) -> io::Result<Self> {
        let rows = |n: &str| n.parse::<u32>().ok()
            .filter(|&n| n > 0 && n % 4 == 0 && u64::from(n) <= VOCABULARY);
        let all = VOCABULARY as u32;
        match value {
            "exact" => Some(Self::Exact),
            "high" => Some(Self::High(all)),
            _ => value.strip_prefix("rows:").and_then(rows).map(Self::Rows)
                .or_else(|| value.strip_prefix("high:").and_then(rows).map(Self::High))
                .or_else(|| value.strip_prefix("context:").and_then(rows)
                    .filter(|&n| n as usize <= CONTEXT_ROWS / 2).map(Self::Context)),
        }.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput,
            "An MTP vocabulary variant is exact, rows:N, high, high:N or context:N, N a positive multiple of 4 up to 248,320 (16,384 for context)"))
    }
}

/// Drafts of the head carried by the passes that [`LateTrigger`] decides on.
pub const LATE_WINDOW: usize = 32;
/// The share of them accepted below which the head is fed. Measured with the
/// head's cache empty, it is 0.28 to 0.42 in replies of prose and conversation
/// and 0.99 in code (MTP-04), so the value may move far without harm.
pub const LATE_ACCEPTED: f64 = 0.70;
/// Positions of the prompt for each token still to come, at most. Feeding cost
/// about 0.05 ms a position and returned 0.2 to 2.5 ms a token, 1 ms in the
/// middle: from here on a typical reply repays it.
pub const LATE_POSITIONS: usize = 16;

/// Whether to feed the head the prompt during the reply. The head starts
/// without it, as most code never needs it: nearly every draft is accepted
/// there. The first full window of drafts with few accepted decides, and the
/// decision stands until the prompt is in.
#[derive(Clone, Debug)]
pub struct LateTrigger { prompt: usize, carried: usize, accepted: usize, fired: bool }

impl LateTrigger {
    pub fn new(prompt: usize) -> Self { Self { prompt, carried: 0, accepted: 0, fired: false } }

    /// After a pass that carried `carried` drafts of the head and kept `accepted`.
    pub fn judge(&mut self, carried: usize, accepted: usize) {
        if self.carried >= LATE_WINDOW { (self.carried, self.accepted) = (0, 0); }
        self.carried += carried;
        self.accepted += accepted;
    }

    /// Whether to feed now, with at most `left` tokens still to come.
    pub fn due(&mut self, left: usize) -> bool {
        self.fired |= self.carried >= LATE_WINDOW
            && (self.accepted as f64) < LATE_ACCEPTED * self.carried as f64
            && self.prompt <= LATE_POSITIONS * left;
        self.fired
    }
}

/// Drafts recorded by shadow drafting, offered back as a [`Proposer`] so the
/// speculative loop can be replayed exactly. `drafts[j]` was drafted right
/// after output token j was produced and guesses output tokens j + 1, ...
struct Recorded<'a> { drafts: &'a [Vec<u32>], prompt: usize, observed: usize }

impl Proposer for Recorded<'_> {
    fn observe(&mut self, ids: &[u32]) { self.observed += ids.len(); }
    fn propose(&mut self, max: usize, out: &mut Vec<u32>) {
        out.clear();
        let anchor = self.observed - self.prompt - 1;
        let draft = &self.drafts[anchor];
        out.extend_from_slice(&draft[..max.min(draft.len())]);
    }
}

/// What shadow drafting would have given a speculative loop.
#[derive(Clone, Debug)]
pub struct Acceptance {
    /// `matched[i]`: (drafts whose position i + 1 equalled the token plain
    /// generation produced there, drafts compared), over every step,
    /// whatever came before position i + 1 in the same draft.
    pub matched: Vec<(usize, usize)>,
    /// `loops[n - 1]`: the replayed loop with up to n drafted tokens per pass.
    pub loops: Vec<Replay>,
}

impl Acceptance {
    /// Mean tokens one pass emits with draft length n, its own token included.
    pub fn tokens_per_pass(&self, n: usize) -> f64 { self.loops[n - 1].mean_per_pass() }

    /// For draft length n, the share of passes whose i-th drafted token was
    /// accepted, i = 1..=n.
    pub fn accepted_by_position(&self, n: usize) -> Vec<f64> {
        let r = &self.loops[n - 1];
        (1..=n).map(|i| r.per_pass.iter().enumerate().skip(i + 1).map(|(_, &c)| c).sum::<usize>() as f64
            / r.passes.max(1) as f64).collect()
    }
}

/// Replay greedy generation of `output` with the recorded `drafts`, one draft
/// per output token, for draft lengths 1 to `max_n`.
pub fn acceptance(prompt: &[u32], output: &[u32], drafts: &[Vec<u32>], max_n: usize) -> io::Result<Acceptance> {
    if drafts.len() != output.len() || max_n == 0 || drafts.iter().any(|d| d.len() < max_n.min(output.len())) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "One draft of at least max_n IDs per output token"));
    }
    let mut matched = vec![(0, 0); max_n];
    for (j, draft) in drafts.iter().enumerate() {
        for (i, &id) in draft.iter().take(max_n).enumerate() {
            let Some(&actual) = output.get(j + 1 + i) else { break };
            matched[i].1 += 1;
            matched[i].0 += usize::from(id == actual);
        }
    }
    let loops = (1..=max_n).map(|n| {
        let mut recorded = Recorded { drafts, prompt: prompt.len(), observed: 0 };
        replay(prompt, output, &mut recorded, n + 1)
    }).collect::<io::Result<Vec<_>>>()?;
    Ok(Acceptance { matched, loops })
}

#[cfg(test)]
mod late_tests {
    use super::*;

    /// Passes of `accepted` out of `carried` drafts, until the trigger fires.
    fn passes(trigger: &mut LateTrigger, left: usize, carried: usize, accepted: &[usize]) -> Option<usize> {
        (0..200).find(|&i| {
            trigger.judge(carried, accepted[i % accepted.len()]);
            trigger.due(left)
        }).map(|i| i + 1)
    }

    #[test]
    fn refused_drafts_feed_the_head_after_one_window() {
        // The prose of the series: 544 of 1,382 drafts, about three a pass.
        assert_eq!(passes(&mut LateTrigger::new(10_000), 1000, 3, &[1, 0, 3, 1, 1]), Some(LATE_WINDOW.div_ceil(3)));
        assert!(!LateTrigger::new(10_000).due(1000), "nothing is judged yet");
    }

    #[test]
    fn accepted_drafts_never_do() {
        // Its code: 886 of 895, seven a pass.
        assert_eq!(passes(&mut LateTrigger::new(10_000), 1000, 7, &[7, 7, 7, 6, 7, 7, 7, 7]), None);
    }

    #[test]
    fn a_reply_that_turns_from_code_to_prose_fires_by_its_latest_window() {
        let mut trigger = LateTrigger::new(10_000);
        assert_eq!(passes(&mut trigger, 1000, 7, &[7]), None);
        assert!(passes(&mut trigger, 1000, 3, &[1]).unwrap() <= 2 * LATE_WINDOW.div_ceil(3));
    }

    #[test]
    fn too_few_tokens_to_come_leave_the_head_as_it_is() {
        let prompt = 10_000;
        let enough = prompt / LATE_POSITIONS;
        assert_eq!(passes(&mut LateTrigger::new(prompt), enough - 1, 3, &[1]), None);
        assert!(passes(&mut LateTrigger::new(prompt), enough, 3, &[1]).is_some());
    }

    #[test]
    fn a_decision_stands_until_the_prompt_is_in() {
        let mut trigger = LateTrigger::new(10_000);
        assert!(passes(&mut trigger, 1000, 3, &[1]).is_some());
        for _ in 0..20 { trigger.judge(7, 7); }
        assert!(trigger.due(1));
    }
}
