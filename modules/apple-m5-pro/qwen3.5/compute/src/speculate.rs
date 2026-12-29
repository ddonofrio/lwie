//! The exact speculative pass: one pass over the weights computes the model's
//! greedy token at each of up to eight known positions, and a partial
//! acceptance rolls the recurrent state back to the kept prefix.
//!
//! The pass runs the blocked prefill's layer loop with the exact
//! multi-position projections of `spec_q8` and the prefill's per-position
//! kernels, then the output norm, the vocabulary for every position and one
//! selection per position. Its arithmetic per position is the single-position
//! step's, so the state it leaves equals what plain steps over the same IDs
//! leave, bit for bit (checked on the real model in `speculate_check.rs`).
//!
//! Rollback: before the pass every recurrent layer's state and convolution
//! history is copied to a snapshot, and during it each recurrent layer's raw
//! QKV, alpha and beta are archived before the convolution changes them. To
//! keep `k` of the `n` positions, the snapshot is copied back and the
//! convolution, delta inputs and delta step replay the first `k` archived
//! positions: the same kernels on the same inputs. K/V slots past the kept
//! prefix need nothing: a later step overwrites a slot before any causal read.
use std::io;

use crate::{
    attention_dispatch::{self, AttentionDispatch},
    attention_inputs::{KV_FP16_ENABLED, ROTARY_PAIRS},
    decode_workspace::Persistent,
    embedding,
    embedding_table::EmbeddingTable,
    first_projection,
    metal::{Encoder, Kernel, Slice, SpecLayout, SpecWidth},
    model_bindings::{Bindings, BoundMixer},
    output,
    qwen35::{FFN, KV_WIDTH, LAYERS, RECURRENT_QKV, RECURRENT_RANK, VOCABULARY, WIDTH},
    residual_rms,
    spec_q8::Projection,
};

const HIDDEN: usize = WIDTH as usize;
const INTERMEDIATE: usize = FFN as usize;
const KEY_VALUE: usize = KV_WIDTH as usize;
const QKV: usize = RECURRENT_QKV as usize;
const RANK: usize = RECURRENT_RANK as usize;
const VOCAB: usize = VOCABULARY as usize;
/// The widest speculative pass; narrower passes use the first columns of each plane.
pub const MAX_WIDTH: usize = 8;
/// Pass widths the engine runs, narrowest first.
pub const WIDTHS: [SpecWidth; 5] = [
    SpecWidth::Two,
    SpecWidth::Four,
    SpecWidth::Five,
    SpecWidth::Six,
    SpecWidth::Eight,
];
/// The widest pass over known prompt positions, which selects no token.
pub(crate) const PROMPT_WIDTH: usize = 16;
const RECURRENT_LAYERS: usize = LAYERS / 4 * 3;
const STATE_BYTES: usize = RANK * 128 * 128 * 4;
const HISTORY_BYTES: usize = 3 * QKV * 4;
const HIGH_BYTES: usize = VOCAB * (HIDDEN / 32) * 18;
const EPSILON: f32 = 1e-6;

/// Cost of a pass of each width, in plain steps: the pass plus a rollback
/// (about 0.95 ms), measured in place on the M5 Pro with the chunked reader at
/// 13 to 4,252 tokens of context. Width 1 is the plain step. The one
/// place the pass size policy reads. `measure_whole_passes_by_rows` gave
/// widths 5 and 6 at 64 to 10,000 tokens (SPEC-06).
pub const PASS_COST: [(usize, f64); 6] = [
    (1, 1.0),
    (2, 1.09),
    (4, 1.13),
    (5, 1.18),
    (6, 1.27),
    (8, 1.60),
];

/// The widest joint pass, in the matrix units only (`Scratch::matrix`). Each
/// request takes at most `MAX_WIDTH` of its columns, so two requests fill sixteen.
#[cfg(feature = "sequences")]
pub(crate) const JOINT_WIDTH: usize = 32;

/// The most columns of a joint pass in a session of `sequences`, about 2 MB
/// each. It counts the session's sequences and not the live requests: with
/// seven of eight live and no wide passes, a run fell from 235.6 to 143.1
/// tokens/s (SPEC-04).
#[cfg(feature = "sequences")]
const fn session_columns(sequences: usize) -> usize {
    match sequences {
        0 | 1 => MAX_WIDTH,
        2 => 2 * MAX_WIDTH,
        _ => JOINT_WIDTH,
    }
}

/// Cost of a joint pass of each width in plain steps, beside `MATRIX_LANE_COST`
/// for each lane and `lane_cost` for its context: whole steps of 2 to 8
/// requests at 10,000 tokens (SPEC-05).
#[cfg(feature = "sequences")]
pub(crate) const MATRIX_PASS_COST: [(usize, f64); 6] = [
    (1, 1.0),
    (2, 0.97),
    (4, 1.07),
    (8, 1.10),
    (16, 1.13),
    (JOINT_WIDTH, 1.55),
];
/// Two live requests run wide passes only while the drafts of one of them are
/// accepted at least this often. Prose accepts about half, and there the exact
/// passes were 4% faster. Code accepts nearly all (SPEC-05).
#[cfg(feature = "sequences")]
pub(crate) const PAIR_WIDE_FROM: f64 = 0.7;
/// What the recurrent layers of one more request add to a joint pass.
#[cfg(feature = "sequences")]
const MATRIX_LANE_COST: f64 = 0.016;

/// Expected tokens a pass emits when it carries `carried` proposals, each
/// accepted with probability `p` once the ones before it were: the model's
/// token plus the run of accepted proposals.
fn expected_tokens(carried: usize, p: f64) -> f64 {
    (0..=carried).map(|i| p.powi(i as i32)).sum()
}

/// How many of `available` proposals to carry: those of the pass with the
/// most expected tokens per unit of cost under acceptance estimate `p`, and
/// none (a plain step) unless that beats a plain step. A pass whose extra
/// cost its proposals are not expected to repay is never chosen.
pub fn carry(available: usize, p: f64) -> usize {
    let mut best = (0, 1.0 / PASS_COST[0].1);
    for &(width, cost) in &PASS_COST[1..] {
        let carried = available.min(width - 1);
        if carried == 0 {
            continue;
        }
        let rate = expected_tokens(carried, p) / cost;
        if rate > best.1 {
            best = (carried, rate);
        }
    }
    best.0
}

/// Milliseconds a lane of `rows` rows adds to a pass per position of its
/// context, over the eight attention layers, beyond a short context, for
/// the reader that serves the lane: `[rows - 1]`. A plain step's own
/// attention is inside `PASS_COST`'s 1.0, measured at short context. These
/// tables are the data to change when a reader changes; `lane_cost` picks one.
///
/// The chunked reader's split kernels (the default, `LWIE_CHUNKED_READER`),
/// measured per layer at 50,000 positions: 0.819, 1.07, 1.82 and 3.11 ms for
/// 1, 2, 4 and 8 rows (rows 3, 5, 6 and 7 interpolated).
pub const SPLIT_LANE_MS: [f64; MAX_WIDTH] = [
    1.310e-4, 1.712e-4, 2.312e-4, 2.912e-4, 3.428e-4, 3.944e-4, 4.460e-4, 4.976e-4,
];
/// Its serial kernels (`LWIE_CHUNKED_READER=serial`), which read the whole
/// cache once per row: 2.02e-4 ms per position for the first row and 0.9e-4
/// for each further one.
pub const SERIAL_LANE_MS: [f64; MAX_WIDTH] = [
    2.02e-4, 2.92e-4, 3.82e-4, 4.72e-4, 5.62e-4, 6.52e-4, 7.42e-4, 8.32e-4,
];
/// The tensor-operation reader (`attention-matrix`) reads the cache once
/// for all rows of a lane: 1.30e-4 for the first row and 0.05e-4 for each
/// further one (its coder's fit at 50,000 tokens; 1.72e-4 for the first row
/// at 3,000, where fixed costs show). Under its default rule it serves lanes
/// of two rows or more from 2,048 positions.
pub const MATRIX_LANE_MS: [f64; MAX_WIDTH] = [
    1.30e-4, 1.35e-4, 1.40e-4, 1.45e-4, 1.50e-4, 1.55e-4, 1.60e-4, 1.65e-4,
];
/// A short-context plain step, the unit of `PASS_COST`.
const PLAIN_MS: f64 = 31.0;

/// The table of the reader that serves a lane of `rows` rows over `context`
/// positions: the matrix reader where its rule (`LWIE_ATTENTION_MATRIX`,
/// `MatrixReader::default()` when unset) sends the lane's rows, otherwise
/// the chunked reader's split or serial kernels (`LWIE_CHUNKED_READER`).
pub fn lane_table(context: usize, rows: usize) -> &'static [f64; MAX_WIDTH] {
    use std::sync::OnceLock;
    static MATRIX: OnceLock<attention_dispatch::MatrixReader> = OnceLock::new();
    static SERIAL: OnceLock<bool> = OnceLock::new();
    let matrix = *MATRIX.get_or_init(|| {
        std::env::var("LWIE_ATTENTION_MATRIX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_default()
    });
    if matrix.chunked_rows(context, rows.max(1)) < rows.max(1) {
        return &MATRIX_LANE_MS;
    }
    if *SERIAL.get_or_init(|| std::env::var("LWIE_CHUNKED_READER").as_deref() == Ok("serial")) {
        &SERIAL_LANE_MS
    } else {
        &SPLIT_LANE_MS
    }
}

/// What a lane of `rows` rows over `context` positions adds to a pass, in
/// plain steps: its reader's table scaled by the context.
pub fn lane_cost(context: usize, rows: usize) -> f64 {
    let per_position = lane_table(context, rows)
        .get(rows.max(1) - 1)
        .copied()
        .unwrap_or(f64::INFINITY);
    context as f64 * per_position / PLAIN_MS
}

/// One sequence's share of a pass the policy plans: the positions it has
/// consumed, the proposals it has, the estimate that each is accepted once
/// those before it were, and what each proposal costs to make (plain steps).
#[derive(Clone, Copy, Debug)]
pub struct LaneDraft {
    pub context: usize,
    pub available: usize,
    pub p: f64,
    pub per_proposal: f64,
}

/// Predicted cost of a pass in plain steps: `PASS_COST` of its width (a
/// lone row is a plain step), plus each lane's `lane_cost`. `lanes` holds
/// (context, rows) per lane.
pub fn pass_cost(lanes: &[(usize, usize)]) -> f64 {
    pass_cost_by(&PASS_COST, lanes)
}

fn pass_cost_by(table: &[(usize, f64)], lanes: &[(usize, usize)]) -> f64 {
    let rows: usize = lanes.iter().map(|l| l.1).sum();
    let width = if rows <= 1 {
        1.0
    } else {
        table
            .iter()
            .find(|&&(w, _)| w >= rows)
            .map_or(f64::INFINITY, |&(_, c)| c)
    };
    width
        + lanes
            .iter()
            .map(|&(context, rows)| lane_cost(context, rows))
            .sum::<f64>()
}

/// How many tokens the head should draft for a sequence at `context`
/// positions: `carry_drafted` with the pass priced by `pass_cost` of that
/// sequence's lane, so that the extra rows' attention over a long context
/// counts. At short context it is `carry_drafted`.
pub fn draft_length(available: usize, p: f64, per_draft: f64, context: usize) -> usize {
    let mut best = (0, 1.0 / pass_cost(&[(context, 1)]));
    for carried in 1..=available.min(MAX_WIDTH - 1) {
        let rate = expected_tokens(carried, p)
            / (pass_cost(&[(context, carried + 1)]) + carried as f64 * per_draft);
        if rate > best.1 {
            best = (carried, rate);
        }
    }
    best.0
}

/// How many proposals each lane carries in the next pass: the counts with
/// the most expected tokens per unit of predicted cost (`pass_cost`, plus
/// what the carried proposals cost to make), every lane keeping its anchor
/// and the pass at most `MAX_WIDTH` columns. With one lane at short context
/// and free proposals this is `carry`.
pub fn plan_lanes(lanes: &[LaneDraft]) -> Vec<usize> {
    fn search(
        lanes: &[LaneDraft],
        at: usize,
        room: usize,
        carried: &mut Vec<usize>,
        best: &mut (Vec<usize>, f64),
    ) {
        if at == lanes.len() {
            let shape: Vec<(usize, usize)> = lanes
                .iter()
                .zip(carried.iter())
                .map(|(l, &c)| (l.context, c + 1))
                .collect();
            let made: f64 = lanes
                .iter()
                .zip(carried.iter())
                .map(|(l, &c)| c as f64 * l.per_proposal)
                .sum();
            let tokens: f64 = lanes
                .iter()
                .zip(carried.iter())
                .map(|(l, &c)| expected_tokens(c, l.p))
                .sum();
            let rate = tokens / (pass_cost(&shape) + made);
            if rate > best.1 {
                *best = (carried.clone(), rate);
            }
            return;
        }
        for c in 0..=lanes[at].available.min(room) {
            carried.push(c);
            search(lanes, at + 1, room - c, carried, best);
            carried.pop();
        }
    }
    if lanes.is_empty() || lanes.len() > MAX_WIDTH {
        return vec![0; lanes.len()];
    }
    let mut best = (vec![0; lanes.len()], f64::NEG_INFINITY);
    search(
        lanes,
        0,
        MAX_WIDTH - lanes.len(),
        &mut Vec::with_capacity(lanes.len()),
        &mut best,
    );
    best.0
}

/// Predicted cost of a joint pass in the matrix units with `carried` proposals
/// for each lane, and of making them. The head drafts one token for every lane
/// at a time, so the longest chain of a lane that pays for its proposals says
/// how many `round`s the pass waits for.
#[cfg(feature = "sequences")]
fn wide_cost(lanes: &[LaneDraft], carried: &[usize], round: f64) -> f64 {
    let shape: Vec<(usize, usize)> = lanes
        .iter()
        .zip(carried)
        .map(|(l, &c)| (l.context, c + 1))
        .collect();
    let made: f64 = lanes
        .iter()
        .zip(carried)
        .map(|(l, &c)| c as f64 * l.per_proposal)
        .sum();
    let rounds = lanes
        .iter()
        .zip(carried)
        .filter(|(l, _)| l.per_proposal > 0.0)
        .map(|(_, &c)| c)
        .max()
        .unwrap_or(0);
    pass_cost_by(&MATRIX_PASS_COST, &shape)
        + lanes.len() as f64 * MATRIX_LANE_COST
        + made
        + rounds as f64 * round
}

/// `plan_lanes` for joint passes of up to `most` columns in the matrix units,
/// where `round` is the cost that the drafts of one round share. These passes
/// have too many plans to weigh each. For every number of rounds, this one adds
/// the proposal worth most again and again and keeps the best plan on the way.
#[cfg(feature = "sequences")]
pub(crate) fn plan_wide(lanes: &[LaneDraft], most: usize, round: f64) -> Vec<usize> {
    let none = vec![0; lanes.len()];
    if lanes.is_empty() || lanes.len() > most.min(MAX_WIDTH) {
        return none;
    }
    let rate = |carried: &[usize]| {
        lanes
            .iter()
            .zip(carried)
            .map(|(l, &c)| expected_tokens(c, l.p))
            .sum::<f64>()
            / wide_cost(lanes, carried, round)
    };
    let mut best = (rate(&none), none.clone());
    for rounds in 1..MAX_WIDTH {
        let mut carried = none.clone();
        for _ in lanes.len()..most {
            // What a further proposal of a lane brings, less what its row and
            // its making cost at the best rate so far.
            let gain = |s: usize| {
                let (lane, c) = (&lanes[s], carried[s]);
                lane.p.powi(c as i32 + 1)
                    - best.0
                        * (lane_cost(lane.context, c + 2) - lane_cost(lane.context, c + 1)
                            + lane.per_proposal)
            };
            let limit = |lane: &LaneDraft| {
                lane.available.min(if lane.per_proposal > 0.0 {
                    rounds
                } else {
                    MAX_WIDTH - 1
                })
            };
            // The first of equal lanes, so that the plan does not depend on the search.
            let Some(next) = (0..lanes.len())
                .rev()
                .filter(|&s| carried[s] < limit(&lanes[s]))
                .max_by(|&a, &b| gain(a).total_cmp(&gain(b)))
            else {
                break;
            };
            carried[next] += 1;
            let found = rate(&carried);
            if found > best.0 {
                best = (found, carried.clone());
            }
        }
    }
    best.1
}

/// How many tokens the MTP head should draft, and the loop carry, when each
/// drafted token costs `per_draft` plain steps to make: the count with the
/// most expected tokens per unit of cost (the pass and its drafts) under
/// acceptance estimate `p`, and none unless that beats a plain step. Unlike
/// `carry`, every count up to `available` is weighed, because every drafted
/// token is paid for whether a wider pass would hold more or not.
pub fn carry_drafted(available: usize, p: f64, per_draft: f64) -> usize {
    let mut best = (0, 1.0 / PASS_COST[0].1);
    for carried in 1..=available.min(MAX_WIDTH - 1) {
        let Some(&(_, pass)) = PASS_COST.iter().find(|&&(w, _)| w > carried) else {
            break;
        };
        let rate = expected_tokens(carried, p) / (pass + carried as f64 * per_draft);
        if rate > best.1 {
            best = (carried, rate);
        }
    }
    best.0
}

/// Expected tokens per plain step's worth of cost of a pass carrying
/// `carried` proposals under estimate `p`, each proposal also costing
/// `per_proposal` plain steps to make; a plain step (none carried) rates 1.
pub fn pass_rate(carried: usize, p: f64, per_proposal: f64) -> f64 {
    if carried == 0 {
        return 1.0 / PASS_COST[0].1;
    }
    let cost = PASS_COST
        .iter()
        .find(|&&(w, _)| w > carried)
        .map_or(f64::INFINITY, |&(_, c)| c);
    expected_tokens(carried, p) / (cost + carried as f64 * per_proposal)
}

/// Running estimate of the chance that a proposal is accepted once those
/// before it were. Each judged proposal moves it by `WEIGHT`; a round that
/// had proposals but carried none drifts it back towards `PRIOR`, so a
/// proposer that went quiet is tried again after a few rounds.
#[derive(Clone, Copy, Debug)]
pub struct Acceptance(pub f64, u32);

impl Acceptance {
    const PRIOR: f64 = 0.5;
    const WEIGHT: f64 = 0.15;
    /// Where the weight of `judge_steady` settles: from 0.03 to 0.06 the
    /// replayed replies of SPEC-06 take the same time within 0.3%.
    const STEADY: f64 = 0.05;
    const DRIFT: f64 = 0.05;

    pub fn new() -> Self {
        Self(Self::PRIOR, 0)
    }

    /// After a pass that carried `carried` proposals and kept `accepted`.
    pub fn judge(&mut self, carried: usize, accepted: usize) {
        for i in 0..carried.min(accepted + 1) {
            self.follow(Self::WEIGHT, i < accepted);
        }
    }

    /// `judge` for the head's drafts of a lone sequence. The head always has
    /// a draft to offer and its acceptance changes slowly. Counts of three to
    /// five drafts rate within a few percent of each other, so an estimate
    /// that keeps moving by `WEIGHT` asks for the longer ones on chance hits.
    /// This one starts at `WEIGHT` and moves by the inverse of the drafts it
    /// has seen, as a mean does, until it settles at `STEADY`. A short reply
    /// so reaches long drafts as soon as with `judge`.
    pub fn judge_steady(&mut self, carried: usize, accepted: usize) {
        for i in 0..carried.min(accepted + 1) {
            let weight = (1.0 / (1.0 / Self::WEIGHT + f64::from(self.1))).max(Self::STEADY);
            self.1 = self.1.saturating_add(1);
            self.follow(weight, i < accepted);
        }
    }

    fn follow(&mut self, weight: f64, hit: bool) {
        self.0 += weight * (if hit { 1.0 } else { 0.0 } - self.0);
    }

    /// After a round whose proposals were not carried.
    pub fn idle(&mut self) {
        self.0 += Self::DRIFT * (Self::PRIOR - self.0);
    }
}

impl Default for Acceptance {
    fn default() -> Self {
        Self::new()
    }
}

/// What a speculative generation did, by pass.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Passes by width; index 1 counts plain steps.
    pub passes: [usize; MAX_WIDTH + 1],
    pub proposed: usize,
    pub accepted: usize,
}

impl Stats {
    pub fn total(&self) -> usize {
        self.passes.iter().sum()
    }
}

/// Continue greedy generation from `first`, the model's token after the
/// consumed prompt, until `max` tokens (`first` included) or `eos`. The
/// proposer has observed the prompt and `first`. Each round asks it for
/// guesses, carries as many as `carry` allows under the running acceptance
/// estimate, runs the pass and feeds back what was kept. Returns exactly what
/// plain greedy steps return.
pub fn generate(
    model: &mut crate::native_model::NativeModel,
    proposer: &mut dyn crate::propose::Proposer,
    first: u32,
    max: usize,
    eos: u32,
) -> io::Result<(Vec<u32>, Stats)> {
    let mut generated = Vec::with_capacity(max + MAX_WIDTH);
    let mut stats = Stats::default();
    let mut acceptance = Acceptance::new();
    let (mut guesses, mut pass) = (Vec::with_capacity(64), Vec::with_capacity(MAX_WIDTH));
    let mut id = first;
    generated.push(id);
    while generated.len() < max && !crate::qwen35::ends_generation(id, eos) {
        proposer.propose(MAX_WIDTH - 1, &mut guesses);
        // Never carry proposals past the context the session holds.
        let room = model.capacity().saturating_sub(model.position() + 1);
        let carried = carry(guesses.len(), acceptance.0).min(room);
        if carried == 0 && !guesses.is_empty() {
            acceptance.idle();
        }
        pass.clear();
        pass.push(id);
        pass.extend_from_slice(&guesses[..carried]);
        let verdict = model.speculate(&pass)?;
        stats.passes[if carried == 0 {
            1
        } else {
            width_for(pass.len()).map_or(1, |w| w.positions())
        }] += 1;
        stats.proposed += carried;
        stats.accepted += verdict.keep - 1;
        proposer.feedback(carried, verdict.keep - 1);
        acceptance.judge(carried, verdict.keep - 1);
        let mut emitted = pass[1..verdict.keep].to_vec();
        emitted.push(verdict.next);
        proposer.observe(&emitted);
        for token in emitted {
            if generated.len() == max || crate::qwen35::ends_generation(id, eos) {
                break;
            }
            generated.push(token);
            id = token;
        }
    }
    Ok((generated, stats))
}

/// The narrowest pass that holds `n` positions.
pub fn width_for(n: usize) -> Option<SpecWidth> {
    WIDTHS.into_iter().find(|w| w.positions() >= n)
}

/// The narrowest width of at least `n` and at most `most` positions. The
/// matrix units have no form of five or six rows, so a pass that they run takes eight.
#[cfg(feature = "sequences")]
pub(crate) fn width_within(n: usize, most: usize, matrix: bool) -> Option<SpecWidth> {
    SpecWidth::JOINT.into_iter().find(|&w| {
        w.positions() >= n
            && w.positions() <= most
            && !(matrix && matches!(w, SpecWidth::Five | SpecWidth::Six))
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Plane {
    slice: Slice,
    /// Floats from one position's column to the next.
    pub(crate) stride: usize,
}

impl Plane {
    pub(crate) fn at(self, position: usize) -> Slice {
        Slice {
            byte_offset: self.slice.byte_offset + position * self.stride * 4,
            ..self.slice
        }
    }
}

fn at(slice: Slice, bytes: usize) -> Slice {
    Slice {
        byte_offset: slice.byte_offset + bytes,
        ..slice
    }
}

/// What a caller will read or replay after the pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
    /// Known prompt positions: end at the final normalized rows.
    Trunk,
    /// Only the selected IDs or sampler candidates will be consumed.
    Tokens,
    /// Tokens for an ordinary pair with the prepared fifth-bit screen.
    #[cfg(all(feature = "sequences", feature = "sampling"))]
    PairedSample(Slice),
    /// Preserve all logits, including scores that cannot win.
    Full,
    /// Preserve all logits and the recurrent inputs for rollback.
    Archive,
    /// Only agreement and rollback consume the results of a grouped pass.
    #[cfg(feature = "sequences")]
    Verdict,
}

/// One sequence's share of a pass: `ids` at that sequence's positions
/// `start..start + ids.len()`, in consecutive columns. Every stateless
/// operation runs once over all lanes' columns; the convolution, the delta
/// step, the rotary preparation, the K/V write and attention run once per
/// lane on that sequence's own state and cache.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lane<'a> {
    pub sequence: usize,
    pub start: usize,
    pub ids: &'a [u32],
}

/// The kernels behind a pass's projections.
#[derive(Clone, Copy)]
struct Products {
    width: SpecWidth,
    /// The matrix units, which round (`spec_matrix`), in place of the exact kernels.
    #[cfg(feature = "sequences")]
    matrix: bool,
}

/// One lane's recurrent layer: its first column, its ring and state.
#[derive(Clone, Copy)]
struct RecurrentLane {
    column: usize,
    start: usize,
    n: usize,
    history: Slice,
    state: Slice,
}

#[cfg(all(feature = "mtp", feature = "sequences"))]
#[derive(Clone, Copy)]
pub(crate) struct MtpDraftWork {
    pub residual: Plane,
    pub normalized: Plane,
    pub query: Plane,
    pub mixed: Plane,
    pub projected: Plane,
    pub activated: Plane,
}

/// A kept speculative prefix whose state is represented by recorded factors.
#[cfg(feature = "sequences")]
pub(crate) struct JournalLane {
    pub(crate) sequence: usize,
    pub(crate) column: usize,
    pub(crate) start: usize,
    pub(crate) keep: usize,
}

#[cfg(feature = "sequences")]
pub(crate) struct Journal {
    pub(crate) bank: usize,
    pub(crate) lanes: Vec<JournalLane>,
}

#[cfg(feature = "sequences")]
const FACTOR_BYTES: usize = (4_096 + 2_048 + 32) * 4;
#[cfg(feature = "sequences")]
const JOURNAL_LAYER_BYTES: usize = MAX_WIDTH * (FACTOR_BYTES + QKV * 4);
#[cfg(feature = "sequences")]
const JOURNAL_BANK_BYTES: usize = RECURRENT_LAYERS * JOURNAL_LAYER_BYTES;
#[cfg(feature = "sequences")]
const _: () = assert!(2 * JOURNAL_BANK_BYTES <= RECURRENT_LAYERS * (STATE_BYTES + HISTORY_BYTES));

/// Scratch of the pass in one buffer: per-position planes, logits, the
/// snapshot and the archive.
pub(crate) struct Scratch {
    hidden: Plane,
    norm: Plane,
    // qkv, alpha and beta are adjacent: one copy archives all three.
    qkv: Plane,
    alpha: Plane,
    beta: Plane,
    z: Plane,
    gates: Plane,
    mixed: Plane,
    projected: Plane,
    activated: Plane,
    key: Plane,
    value: Plane,
    logits: Plane,
    tiles: Plane,
    /// With `sampling`: each position's tile candidates and top area.
    #[cfg(feature = "sampling")]
    top_plane: Plane,
    /// With `sampling`: the number of exact top candidates each position
    /// selects instead of one ID.
    #[cfg(feature = "sampling")]
    pub(crate) top: Option<usize>,
    tokens: Slice,
    archive: Slice,
    archive_bytes: usize,
    /// One snapshot of every recurrent state and ring per sequence.
    snapshot: Slice,
    /// Columns of each plane.
    rows: usize,
    /// Run the projections of joint passes of five to thirty-two columns in
    /// the matrix units. The caller has compiled those kernels.
    #[cfg(feature = "sequences")]
    pub(crate) matrix: bool,
    /// The most columns that a joint pass may use of those it has.
    #[cfg(feature = "sequences")]
    pub(crate) widest: usize,
    /// The FP16 positions that `round` writes for the matrix products.
    #[cfg(feature = "sequences")]
    stored: Slice,
    /// Without it the matrix products round the positions in registers.
    #[cfg(all(test, feature = "sequences"))]
    pub(crate) stores_positions: bool,
    /// Run the dispatches of joint passes one by one.
    #[cfg(all(test, feature = "sequences"))]
    pub(crate) one_by_one: bool,
    /// With `record_peaks`, joint passes keep here the largest input of each layout.
    #[cfg(all(test, feature = "sequences"))]
    peaks: Slice,
    #[cfg(all(test, feature = "sequences"))]
    pub(crate) record_peaks: bool,
    pub(crate) len: usize,
}

impl Scratch {
    /// Scratch for a workspace of `sequences` sequences: the planes are
    /// shared, the snapshot is kept once per sequence.
    pub(crate) fn new(buffer: usize, sequences: usize) -> Self {
        #[cfg(feature = "sequences")]
        let rows = session_columns(sequences);
        #[cfg(not(feature = "sequences"))]
        let rows = MAX_WIDTH;
        Self::layout(buffer, rows, Some(sequences.max(1)))
    }

    /// Scratch of `encode_prompt`: the trunk's planes for `PROMPT_WIDTH`
    /// positions, without room for scores, an archive or a snapshot.
    pub(crate) fn prompt(buffer: usize) -> Self {
        Self::layout(buffer, PROMPT_WIDTH, None)
    }

    fn layout(buffer: usize, positions: usize, sequences: Option<usize>) -> Self {
        let mut len = 0;
        let mut place = |bytes: usize| {
            let slice = Slice {
                buffer,
                byte_offset: len,
            };
            len += bytes.div_ceil(256) * 256;
            slice
        };
        let mut plane = |width: usize| {
            let stride = width.div_ceil(64) * 64;
            Plane {
                slice: place(stride * 4 * positions),
                stride,
            }
        };
        let qkv = plane(QKV);
        let alpha = plane(RANK);
        let beta = plane(RANK);
        let hidden = plane(HIDDEN);
        let norm = plane(HIDDEN);
        let z = plane(HIDDEN);
        let gates = plane(2 * RANK);
        let mixed = plane(HIDDEN);
        let projected = plane(HIDDEN);
        let activated = plane(INTERMEDIATE);
        let key = plane(KEY_VALUE);
        let value = plane(KEY_VALUE);
        // Only a pass that selects tokens or rolls back uses the rest.
        let full = usize::from(sequences.is_some());
        let logits = plane(full * VOCAB);
        let tiles = plane(full * output::TILES * 2);
        #[cfg(feature = "sampling")]
        let top_plane = plane(
            full * (crate::vocab_prune::TILE_CANDIDATE_BYTES + crate::vocab_prune::TOP_BYTES) / 4,
        );
        let tokens = place(full * positions * 4);
        let archive_bytes = hidden.slice.byte_offset - qkv.slice.byte_offset;
        let archive = place(full * archive_bytes * RECURRENT_LAYERS);
        let snapshot =
            place((STATE_BYTES + HISTORY_BYTES) * RECURRENT_LAYERS * sequences.unwrap_or(0));
        // The FP16 positions of one group of matrix products, as wide as the widest input.
        #[cfg(feature = "sequences")]
        let stored = place(if sequences.is_some_and(|n| n > 1) {
            INTERMEDIATE * 2 * positions
        } else {
            0
        });
        #[cfg(all(test, feature = "sequences"))]
        let peaks = place(full * 16);
        Self {
            hidden,
            norm,
            qkv,
            alpha,
            beta,
            z,
            gates,
            mixed,
            projected,
            activated,
            key,
            value,
            logits,
            tiles,
            #[cfg(feature = "sampling")]
            top_plane,
            #[cfg(feature = "sampling")]
            top: None,
            tokens,
            archive,
            archive_bytes,
            snapshot,
            rows: positions,
            #[cfg(feature = "sequences")]
            matrix: false,
            #[cfg(feature = "sequences")]
            widest: JOINT_WIDTH,
            #[cfg(feature = "sequences")]
            stored,
            #[cfg(all(test, feature = "sequences"))]
            stores_positions: true,
            #[cfg(all(test, feature = "sequences"))]
            one_by_one: false,
            #[cfg(all(test, feature = "sequences"))]
            peaks,
            #[cfg(all(test, feature = "sequences"))]
            record_peaks: false,
            len,
        }
    }

    /// Columns of each plane.
    #[cfg(all(feature = "mtp", feature = "sequences"))]
    pub(crate) fn columns(&self) -> usize {
        self.rows
    }

    /// The most columns of a joint pass that keeps no journal.
    #[cfg(feature = "sequences")]
    pub(crate) fn joint_width(&self) -> usize {
        if self.matrix {
            self.rows.min(self.widest)
        } else {
            MAX_WIDTH
        }
    }

    /// Whether a pass over lanes of these rows may run in the matrix units:
    /// a joint pass, and one that verifies drafts only where passes hold more than eight.
    #[cfg(feature = "sequences")]
    pub(crate) fn rounds(&self, mut rows: impl ExactSizeIterator<Item = usize>) -> bool {
        self.matrix && rows.len() > 1 && (self.joint_width() > MAX_WIDTH || rows.all(|n| n == 1))
    }

    /// Reuse these lanes only after both MTP catch-ups have consumed the trunk's final rows.
    #[cfg(all(feature = "mtp", feature = "sequences"))]
    pub(crate) fn mtp_draft_work(&self) -> MtpDraftWork {
        MtpDraftWork {
            residual: self.hidden,
            normalized: self.norm,
            query: self.qkv,
            mixed: self.mixed,
            projected: self.projected,
            activated: self.activated,
        }
    }

    /// Position `i`'s final normalized hidden state (after `output_norm`),
    /// the row the vocabulary read; valid until the next pass.
    pub(crate) fn final_row(&self, i: usize) -> Slice {
        self.norm.at(i)
    }

    #[cfg(all(test, feature = "sequences"))]
    pub(crate) fn peak_area(&self) -> Slice {
        self.peaks
    }

    /// The query plane and the attention output plane, column 0.
    #[cfg(test)]
    pub(crate) fn queries(&self) -> Slice {
        self.qkv.slice
    }
    #[cfg(test)]
    pub(crate) fn outputs(&self) -> Slice {
        self.mixed.slice
    }

    /// Bytes from one position's final row to the next.
    pub(crate) fn final_stride(&self) -> usize {
        self.norm.stride * 4
    }

    /// Byte range of position `i`'s selected token.
    pub(crate) fn token(&self, i: usize) -> Slice {
        at(self.tokens, i * 4)
    }
    /// Position `i`'s top area, valid after a pass that selected top candidates.
    #[cfg(feature = "sampling")]
    pub(crate) fn top_area(&self, i: usize) -> Slice {
        at(
            self.top_plane.at(i),
            crate::vocab_prune::TILE_CANDIDATE_BYTES,
        )
    }

    /// Byte range of position `i`'s full logits.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn logits(&self, i: usize) -> Slice {
        self.logits.at(i)
    }

    /// Sequence `sequence`'s snapshot of recurrent layer `r`.
    fn snapshot_of(&self, sequence: usize, r: usize) -> (Slice, Slice) {
        let base = at(
            self.snapshot,
            (sequence * RECURRENT_LAYERS + r) * (STATE_BYTES + HISTORY_BYTES),
        );
        (base, at(base, STATE_BYTES))
    }

    fn archive_of(&self, r: usize) -> Slice {
        at(self.archive, r * self.archive_bytes)
    }

    /// Copy every recurrent layer's state and history of the selected
    /// sequence to that sequence's snapshot.
    pub(crate) fn encode_snapshot(&self, e: &mut impl Encoder, b: &Bindings) -> io::Result<()> {
        self.encode_snapshot_of(e, b, b.workspace.selected())
    }

    /// Copy every recurrent layer's state and history of `sequence` to that
    /// sequence's snapshot.
    pub(crate) fn encode_snapshot_of(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        sequence: usize,
    ) -> io::Result<()> {
        let layers = b
            .workspace
            .persistent_of(sequence)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "No such sequence"))?;
        let recurrent = layers.iter().filter_map(|p| match *p {
            Persistent::Recurrent { history, state } => Some((state.start, history.start)),
            Persistent::Attention { .. } => None,
        });
        for (r, (state, history)) in recurrent.enumerate() {
            let (s, h) = self.snapshot_of(sequence, r);
            copy(e, state, s, STATE_BYTES)?;
            copy(e, history, h, HISTORY_BYTES)?;
        }
        e.buffer_barrier()
    }

    /// Restore the snapshot and replay the first `keep` positions of the last
    /// pass, which started at `start`, through each recurrent layer's chain.
    pub(crate) fn encode_replay(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        start: usize,
        keep: usize,
    ) -> io::Result<()> {
        self.encode_replay_lane(e, b, b.workspace.selected(), 0, start, keep)
    }

    /// Restore `sequence`'s snapshot and replay the first `keep` positions of
    /// its lane in the last pass (first column `column`, positions from
    /// `start`) through each recurrent layer's chain, from the archive. No
    /// other sequence's state is touched.
    pub(crate) fn encode_replay_lane(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        sequence: usize,
        column: usize,
        start: usize,
        keep: usize,
    ) -> io::Result<()> {
        if keep == 0 || column + keep > self.rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid replay",
            ));
        }
        let mut r = 0;
        for (index, layer) in b.layers().iter().enumerate() {
            let BoundMixer::Recurrent { weights: w, .. } = &layer.mixer else {
                continue;
            };
            let Persistent::Recurrent { history, state } = sequence_layer(b, sequence, index)?
            else {
                return Err(io::Error::other("Layer kinds differ"));
            };
            let (s, h) = self.snapshot_of(sequence, r);
            copy(e, s, state.start, STATE_BYTES)?;
            copy(e, h, history.start, HISTORY_BYTES)?;
            copy(e, self.archive_of(r), self.qkv.slice, self.archive_bytes)?;
            e.buffer_barrier()?;
            let lane = RecurrentLane {
                column,
                start,
                n: keep,
                history: history.start,
                state: state.start,
            };
            self.recurrent_chain(e, w, &[lane], (column, keep))?;
            r += 1;
        }
        Ok(())
    }

    /// The recurrent chain of one layer: the convolution of each lane on its
    /// ring, the delta inputs of the columns `inputs` (first, count) at
    /// once, the delta step of each lane on its state.
    fn recurrent_chain(
        &self,
        e: &mut impl Encoder,
        w: &crate::recurrent_dispatch::Weights,
        lanes: &[RecurrentLane],
        inputs: (usize, usize),
    ) -> io::Result<()> {
        for lane in lanes {
            let p = params([lane.n as u32, (lane.start % 3) as u32]);
            e.dispatch(
                Kernel::PrefillConv,
                64,
                128,
                &[self.qkv.at(lane.column), lane.history, w.convolution],
                Some((3, &p[..8])),
            )?;
        }
        e.buffer_barrier()?;
        let eps = EPSILON.to_le_bytes();
        let (first, n) = inputs;
        e.dispatch(
            Kernel::PrefillDeltaInputs,
            (n * 32) as u32,
            32,
            &[
                self.qkv.at(first),
                self.alpha.at(first),
                self.beta.at(first),
                w.dt_bias,
                w.a,
                self.gates.at(first),
            ],
            Some((6, &eps)),
        )?;
        e.buffer_barrier()?;
        for lane in lanes {
            let p = params([lane.n as u32]);
            e.dispatch(
                Kernel::PrefillDeltaStep,
                1024,
                128,
                &[
                    self.qkv.at(lane.column),
                    self.gates.at(lane.column),
                    lane.state,
                    self.mixed.at(lane.column),
                ],
                Some((4, &p[..4])),
            )?;
        }
        e.buffer_barrier()
    }

    /// The two factor banks reuse the snapshot allocation. The eager route
    /// and the transaction route never have live data here at the same time.
    #[cfg(feature = "sequences")]
    fn journal_factors(&self, bank: usize, layer: usize, column: usize) -> Slice {
        at(
            self.snapshot,
            bank * JOURNAL_BANK_BYTES + layer * JOURNAL_LAYER_BYTES + column * FACTOR_BYTES,
        )
    }

    #[cfg(feature = "sequences")]
    fn journal_raw(&self, bank: usize, layer: usize, column: usize) -> Slice {
        at(
            self.snapshot,
            bank * JOURNAL_BANK_BYTES
                + layer * JOURNAL_LAYER_BYTES
                + MAX_WIDTH * FACTOR_BYTES
                + column * QKV * 4,
        )
    }

    #[cfg(feature = "sequences")]
    fn commit_ring(
        &self,
        e: &mut impl Encoder,
        bank: usize,
        r: usize,
        lane: &JournalLane,
        history: Slice,
    ) -> io::Result<()> {
        let p = params([lane.keep as u32, (lane.start % 3) as u32]);
        e.dispatch(
            Kernel::SpecRingCommit,
            64,
            128,
            &[self.journal_raw(bank, r, lane.column), history],
            Some((2, &p[..8])),
        )
    }

    #[cfg(feature = "sequences")]
    fn commit_state(
        &self,
        e: &mut impl Encoder,
        bank: usize,
        r: usize,
        lane: &JournalLane,
        state: Slice,
    ) -> io::Result<()> {
        let p = (lane.keep as u32).to_le_bytes();
        e.dispatch(
            Kernel::SpecDeltaCommit,
            1024,
            128,
            &[self.journal_factors(bank, r, lane.column), state],
            Some((2, &p)),
        )
    }

    #[cfg(feature = "sequences")]
    pub(crate) fn encode_journal_commit(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        journal: &Journal,
    ) -> io::Result<()> {
        let mut r = 0;
        for (index, layer) in b.layers().iter().enumerate() {
            if !matches!(layer.mixer, BoundMixer::Recurrent { .. }) {
                continue;
            }
            for lane in &journal.lanes {
                let Persistent::Recurrent { history, state } =
                    sequence_layer(b, lane.sequence, index)?
                else {
                    return Err(io::Error::other("Layer kinds differ"));
                };
                self.commit_ring(e, journal.bank, r, lane, history.start)?;
                self.commit_state(e, journal.bank, r, lane, state.start)?;
            }
            r += 1;
        }
        e.buffer_barrier()
    }

    /// The ring publishes its kept slots before the next convolution.
    /// If this lane proposes again, its next verify kernel commits the previous
    /// dense state during its initial load. An ordinary or absent lane drains
    /// both parts with dedicated kernels.
    #[cfg(feature = "sequences")]
    fn transactional_chain(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        w: &crate::recurrent_dispatch::Weights,
        layer: (usize, usize),
        current: &[Lane<'_>],
        own: &[RecurrentLane],
        n: usize,
        bank: usize,
        previous: Option<&Journal>,
    ) -> io::Result<()> {
        let (index, r) = layer;
        if let Some(previous) = previous {
            for lane in &previous.lanes {
                let Persistent::Recurrent { history, state } =
                    sequence_layer(b, lane.sequence, index)?
                else {
                    return Err(io::Error::other("Layer kinds differ"));
                };
                self.commit_ring(e, previous.bank, r, lane, history.start)?;
                if !current
                    .iter()
                    .any(|next| next.sequence == lane.sequence && next.ids.len() > 1)
                {
                    self.commit_state(e, previous.bank, r, lane, state.start)?;
                }
            }
            e.buffer_barrier()?;
        }
        for lane in own {
            let p = params([lane.n as u32, (lane.start % 3) as u32]);
            let buffers = [self.qkv.at(lane.column), lane.history, w.convolution];
            if lane.n > 1 {
                let raw = self.journal_raw(bank, r, lane.column);
                e.dispatch(
                    Kernel::SpecConvVerify,
                    64,
                    128,
                    &[buffers[0], buffers[1], buffers[2], raw],
                    Some((4, &p[..8])),
                )?;
            } else {
                e.dispatch(Kernel::PrefillConv, 64, 128, &buffers, Some((3, &p[..8])))?;
            }
        }
        e.buffer_barrier()?;
        let eps = EPSILON.to_le_bytes();
        e.dispatch(
            Kernel::PrefillDeltaInputs,
            (n * 32) as u32,
            32,
            &[
                self.qkv.slice,
                self.alpha.slice,
                self.beta.slice,
                w.dt_bias,
                w.a,
                self.gates.slice,
            ],
            Some((6, &eps)),
        )?;
        e.buffer_barrier()?;
        for (lane, binding) in own.iter().zip(current) {
            let buffers = [
                self.qkv.at(lane.column),
                self.gates.at(lane.column),
                lane.state,
                self.mixed.at(lane.column),
            ];
            if lane.n == 1 {
                let p = 1u32.to_le_bytes();
                e.dispatch(Kernel::PrefillDeltaStep, 1024, 128, &buffers, Some((4, &p)))?;
                continue;
            }
            let next = self.journal_factors(bank, r, lane.column);
            let prior = previous.and_then(|j| {
                j.lanes
                    .iter()
                    .find(|l| l.sequence == binding.sequence)
                    .map(|l| (j.bank, l))
            });
            let (old_factors, keep) = prior.map_or_else(
                || (self.journal_factors(1 - bank, r, lane.column), 0),
                |(old_bank, old)| (self.journal_factors(old_bank, r, old.column), old.keep),
            );
            let p = params([lane.n as u32, keep as u32]);
            e.dispatch(
                Kernel::SpecDeltaVerify,
                1024,
                128,
                &[
                    buffers[0],
                    buffers[1],
                    buffers[2],
                    buffers[3],
                    next,
                    old_factors,
                ],
                Some((6, &p[..8])),
            )?;
        }
        e.buffer_barrier()
    }

    /// Store the first `columns` values of each position of `input` in FP16, for
    /// the matrix products that follow and read them. The exact ones need nothing.
    fn round(
        &self,
        e: &mut impl Encoder,
        products: Products,
        input: Plane,
        columns: usize,
    ) -> io::Result<()> {
        #[cfg(feature = "sequences")]
        if products.matrix {
            #[cfg(test)]
            if !self.stores_positions {
                return Ok(());
            }
            // The units read whole tiles, so the padding columns are stored too.
            let positions = products.width.positions();
            let p = params([
                positions as u32,
                (columns / 32) as u32,
                input.stride as u32,
                input.stride as u32,
            ]);
            e.dispatch(
                Kernel::SpecRoundHalf,
                (positions * columns / 4).div_ceil(128) as u32,
                128,
                &[input.slice, self.stored],
                Some((2, &p[..16])),
            )?;
            e.buffer_barrier()?;
        }
        #[cfg(not(feature = "sequences"))]
        let _ = (e, products, input, columns);
        Ok(())
    }

    fn project(
        &self,
        e: &mut impl Encoder,
        products: Products,
        layout: SpecLayout,
        weights: &[Slice],
        input: Plane,
        output: Plane,
        rows: usize,
        columns: usize,
    ) -> io::Result<()> {
        let projection = Projection {
            layout,
            width: products.width,
            rows: rows as u32,
            columns: columns as u32,
            x_stride: input.stride as u32,
            y_stride: output.stride as u32,
        };
        #[cfg(all(test, feature = "sequences"))]
        if self.record_peaks {
            let positions = products.width.positions() as u32;
            let p = params([
                columns as u32,
                positions,
                input.stride as u32,
                layout.index() as u32,
            ]);
            e.dispatch(
                Kernel::SpecPeak,
                (columns as u32 * positions).div_ceil(128),
                128,
                &[input.slice, self.peaks],
                Some((2, &p[..16])),
            )?;
        }
        #[cfg(feature = "sequences")]
        if products.matrix {
            #[cfg(test)]
            if !self.stores_positions {
                return projection.encode_matrix(e, weights, input.slice, output.slice);
            }
            return projection.encode_stored(e, weights, self.stored, output.slice);
        }
        projection.encode(e, weights, input.slice, output.slice)
    }

    fn normalize(
        &self,
        e: &mut impl Encoder,
        n: usize,
        residual: Option<Plane>,
        weights: Slice,
    ) -> io::Result<()> {
        let p = params([EPSILON.to_bits(), u32::from(residual.is_some())]);
        e.dispatch(
            Kernel::PrefillRms,
            n as u32,
            residual_rms::THREADS,
            &[
                self.hidden.slice,
                residual.unwrap_or(self.hidden).slice,
                weights,
                self.norm.slice,
            ],
            Some((4, &p[..8])),
        )?;
        e.buffer_barrier()
    }

    /// The attention of `n` query rows at positions `start..start + n`, in columns
    /// `column..column + n`, in a build without the chunked reader. It ends with a barrier.
    #[cfg(not(feature = "attention-chunked"))]
    fn attention(
        &self,
        e: &mut impl Encoder,
        plan: &AttentionDispatch,
        work: &attention_dispatch::Workspace,
        column: usize,
        start: usize,
        n: usize,
    ) -> io::Result<()> {
        let _ = plan;
        let kernel = if KV_FP16_ENABLED {
            Kernel::PrefillAttentionHalf
        } else {
            Kernel::PrefillAttention
        };
        e.dispatch(
            kernel,
            (n * 4) as u32,
            128,
            &[
                self.qkv.at(column),
                work.key_cache,
                work.value_cache,
                self.mixed.at(column),
            ],
            Some((4, &(start as u32).to_le_bytes())),
        )?;
        e.buffer_barrier()
    }

    /// Encode a pass over `ids` at positions `start..start + ids.len()`, with
    /// projections `width` columns wide (columns past `ids.len()` are padding
    /// and change nothing). Leaves each position's logits and token in the
    /// scratch and the state of all `ids.len()` positions in the model.
    pub(crate) fn encode_pass(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        plan: &AttentionDispatch,
        start: usize,
        ids: &[u32],
        width: SpecWidth,
    ) -> io::Result<()> {
        self.encode_lanes(
            e,
            b,
            plan,
            &[Lane {
                sequence: b.workspace.selected(),
                start,
                ids,
            }],
            width,
            Pass::Archive,
            None,
        )
    }

    /// Encode known prompt positions of the selected sequence in one pass of
    /// up to `PROMPT_WIDTH`, with the arithmetic of plain steps, and leave the
    /// last position's final normalized row in `normalized`.
    pub(crate) fn encode_prompt(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        plan: &AttentionDispatch,
        start: usize,
        ids: &[u32],
        normalized: Slice,
    ) -> io::Result<()> {
        let width = SpecWidth::ALL
            .into_iter()
            .find(|w| w.positions() >= ids.len().max(1))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Prompt pass wider than the widest instance",
                )
            })?;
        self.encode_lanes(
            e,
            b,
            plan,
            &[Lane {
                sequence: b.workspace.selected(),
                start,
                ids,
            }],
            width,
            Pass::Trunk,
            None,
        )?;
        copy(e, self.final_row(ids.len() - 1), normalized, HIDDEN * 4)?;
        e.buffer_barrier()
    }

    /// Encode one pass over several sequences' lanes, the lanes' IDs in
    /// consecutive columns, with projections `width` columns wide. Leaves
    /// the requested scores and tokens in the scratch and the state of every
    /// lane's positions in its own sequence. With `Pass::Archive`, each recurrent
    /// layer's QKV, alpha and beta are archived for a rollback.
    pub(crate) fn encode_lanes(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        plan: &AttentionDispatch,
        lanes: &[Lane],
        width: SpecWidth,
        purpose: Pass,
        cached_first: Option<first_projection::Pair>,
    ) -> io::Result<()> {
        #[cfg(feature = "sequences")]
        {
            self.encode_lanes_mode(e, b, plan, lanes, width, purpose, cached_first, None)
        }
        #[cfg(not(feature = "sequences"))]
        {
            self.encode_lanes_mode(e, b, plan, lanes, width, purpose, cached_first)
        }
    }

    #[cfg(feature = "sequences")]
    pub(crate) fn encode_transaction_lanes(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        plan: &AttentionDispatch,
        lanes: &[Lane<'_>],
        width: SpecWidth,
        bank: usize,
        previous: Option<&Journal>,
    ) -> io::Result<()> {
        self.encode_lanes_mode(
            e,
            b,
            plan,
            lanes,
            width,
            Pass::Verdict,
            None,
            Some((bank, previous)),
        )
    }

    fn embed_lanes(
        &self,
        e: &mut impl Encoder,
        table: &EmbeddingTable,
        lanes: &[Lane<'_>],
        n: usize,
        norm: Option<Slice>,
    ) -> io::Result<()> {
        if n == 1 {
            embedding::encode(e, table, self.hidden.slice, lanes[0].ids[0])?;
            e.buffer_barrier()?;
            if let Some(weights) = norm {
                self.normalize(e, n, None, weights)?;
            }
            return Ok(());
        }
        #[cfg(feature = "sequences")]
        let mut ids = [0; JOINT_WIDTH];
        #[cfg(not(feature = "sequences"))]
        let mut ids = [0; PROMPT_WIDTH];
        for (dst, id) in ids[..n]
            .iter_mut()
            .zip(lanes.iter().flat_map(|lane| lane.ids))
        {
            *dst = *id;
        }
        debug_assert_eq!((self.hidden.stride, self.norm.stride), (HIDDEN, HIDDEN));
        embedding::encode_rows::<PROMPT_WIDTH>(
            e,
            table,
            self.hidden.slice,
            &ids[..n],
            norm.map(|weights| (weights, self.norm.slice)),
        )
    }

    fn encode_lanes_mode(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        plan: &AttentionDispatch,
        lanes: &[Lane<'_>],
        width: SpecWidth,
        purpose: Pass,
        cached_first: Option<first_projection::Pair>,
        #[cfg(feature = "sequences")] transaction: Option<(usize, Option<&Journal>)>,
    ) -> io::Result<()> {
        #[cfg(all(feature = "sequences", feature = "sampling"))]
        let (purpose, paired_sample) = match purpose {
            Pass::PairedSample(side) => (Pass::Tokens, Some(side)),
            other => (other, None),
        };
        let archive = purpose == Pass::Archive;
        #[cfg(feature = "sequences")]
        let archive = archive || (purpose == Pass::Verdict && transaction.is_none());
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "Invalid speculative pass");
        if plan.path() != crate::native_model::SPECULATIVE_PATH {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "A pass reads attention with its own arithmetic",
            ));
        }
        let n: usize = lanes.iter().map(|l| l.ids.len()).sum();
        if n == 0 || n > width.positions() {
            return Err(invalid());
        }
        for (i, lane) in lanes.iter().enumerate() {
            if lane.ids.is_empty()
                || lane.start + lane.ids.len() > b.workspace.capacity()
                || b.workspace.persistent_of(lane.sequence).is_none()
                || lanes[..i]
                    .iter()
                    .any(|other| other.sequence == lane.sequence)
            {
                return Err(invalid());
            }
        }
        #[cfg(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        ))]
        let short_pair = match lanes {
            [first, second]
                if purpose == Pass::Tokens
                    && transaction.is_none()
                    && first.ids.len() == 1
                    && second.ids.len() == 1 =>
            {
                plan.short_pair_lengths([first.start, second.start])
            }
            _ => None,
        };
        #[cfg(not(all(
            feature = "sequences",
            feature = "attention-chunked",
            feature = "kv-fp16"
        )))]
        let short_pair: Option<[u32; 2]> = None;
        // One sequence's pass keeps the bits of its plain steps, and so does a
        // pass that verifies drafts, except where wide passes run.
        let products = Products {
            width,
            #[cfg(feature = "sequences")]
            matrix: width.positions() >= MAX_WIDTH
                && self.rounds(lanes.iter().map(|l| l.ids.len())),
        };
        // Each lane's first column.
        let columns: Vec<usize> = lanes
            .iter()
            .scan(0, |next, l| {
                let c = *next;
                *next += l.ids.len();
                Some(c)
            })
            .collect();
        let first = b
            .layers()
            .first()
            .ok_or_else(|| io::Error::other("Empty model"))?;
        let restores = cached_first.is_some_and(first_projection::Pair::restores);
        self.embed_lanes(e, &b.embedding, lanes, n, (!restores).then_some(first.norm))?;
        let mut r = 0;
        for (index, layer) in b.layers().iter().enumerate() {
            match &layer.mixer {
                BoundMixer::Recurrent { weights: w, .. } => {
                    let cached = cached_first.filter(|_| index == 0);
                    if !cached.is_some_and(first_projection::Pair::restores) {
                        self.round(e, products, self.norm, HIDDEN)?;
                        for (tensor, plane, rows) in [(w.qkv, self.qkv, QKV), (w.z, self.z, HIDDEN)]
                        {
                            self.project(
                                e,
                                products,
                                SpecLayout::RowBlocks,
                                &[tensor],
                                self.norm,
                                plane,
                                rows,
                                HIDDEN,
                            )?;
                        }
                        if width == SpecWidth::Two && lanes.len() == 2 && !archive {
                            let p = params([
                                RANK as u32,
                                HIDDEN as u32 / 32,
                                self.norm.stride as u32,
                                self.alpha.stride as u32,
                            ]);
                            e.dispatch(
                                Kernel::SpecRankPair,
                                (2 * RANK) as u32,
                                32,
                                &[
                                    w.alpha,
                                    w.beta,
                                    self.norm.slice,
                                    self.alpha.slice,
                                    self.beta.slice,
                                ],
                                Some((5, &p[..16])),
                            )?;
                        } else {
                            for (tensor, plane) in [(w.alpha, self.alpha), (w.beta, self.beta)] {
                                self.project(
                                    e,
                                    products,
                                    SpecLayout::RowBlocks,
                                    &[tensor],
                                    self.norm,
                                    plane,
                                    RANK,
                                    HIDDEN,
                                )?;
                            }
                        }
                        e.buffer_barrier()?;
                    }
                    if let Some(pass) = cached {
                        pass.encode(
                            e,
                            [
                                self.qkv.slice,
                                self.z.slice,
                                self.alpha.slice,
                                self.beta.slice,
                            ],
                        )?;
                    }
                    if archive {
                        copy(e, self.qkv.slice, self.archive_of(r), self.archive_bytes)?;
                        e.buffer_barrier()?;
                    }
                    let mut own = Vec::with_capacity(lanes.len());
                    for (lane, &column) in lanes.iter().zip(&columns) {
                        let Persistent::Recurrent { history, state } =
                            sequence_layer(b, lane.sequence, index)?
                        else {
                            return Err(invalid());
                        };
                        own.push(RecurrentLane {
                            column,
                            start: lane.start,
                            n: lane.ids.len(),
                            history: history.start,
                            state: state.start,
                        });
                    }
                    #[cfg(feature = "sequences")]
                    if let Some((bank, previous)) = transaction {
                        self.transactional_chain(
                            e,
                            b,
                            w,
                            (index, r),
                            lanes,
                            &own,
                            n,
                            bank,
                            previous,
                        )?;
                    } else {
                        self.recurrent_chain(e, w, &own, (0, n))?;
                    }
                    #[cfg(not(feature = "sequences"))]
                    self.recurrent_chain(e, w, &own, (0, n))?;
                    let eps = EPSILON.to_le_bytes();
                    e.dispatch(
                        Kernel::PrefillDeltaOutput,
                        (n * 32) as u32,
                        32,
                        &[self.mixed.slice, self.z.slice, w.norm],
                        Some((3, &eps)),
                    )?;
                    e.buffer_barrier()?;
                    self.round(e, products, self.mixed, HIDDEN)?;
                    self.project(
                        e,
                        products,
                        SpecLayout::RowBlocks,
                        &[w.output],
                        self.mixed,
                        self.projected,
                        HIDDEN,
                        HIDDEN,
                    )?;
                    r += 1;
                }
                BoundMixer::Attention { weights: w, work } => {
                    self.round(e, products, self.norm, HIDDEN)?;
                    self.project(
                        e,
                        products,
                        SpecLayout::RowBlocks,
                        &[w.query_gate],
                        self.norm,
                        self.qkv,
                        2 * HIDDEN,
                        HIDDEN,
                    )?;
                    self.project(
                        e,
                        products,
                        SpecLayout::RowBlocks,
                        &[w.key],
                        self.norm,
                        self.key,
                        KEY_VALUE,
                        HIDDEN,
                    )?;
                    self.project(
                        e,
                        products,
                        SpecLayout::RowBlocks,
                        &[w.value],
                        self.norm,
                        self.value,
                        KEY_VALUE,
                        HIDDEN,
                    )?;
                    e.buffer_barrier()?;
                    let eps = EPSILON.to_le_bytes();
                    let mut own = Vec::with_capacity(lanes.len());
                    for (lane, &column) in lanes.iter().zip(&columns) {
                        let Persistent::Attention { key, value } =
                            sequence_layer(b, lane.sequence, index)?
                        else {
                            return Err(invalid());
                        };
                        own.push(attention_dispatch::Workspace {
                            key_cache: key.start,
                            value_cache: value.start,
                            ..*work
                        });
                        let rope = at(work.rotation_table, lane.start * ROTARY_PAIRS * 8);
                        e.dispatch(
                            Kernel::PrefillPrepare,
                            (lane.ids.len() * 20) as u32,
                            32,
                            &[
                                self.qkv.at(column),
                                self.key.at(column),
                                w.query_norm,
                                w.key_norm,
                                rope,
                            ],
                            Some((5, &eps)),
                        )?;
                    }
                    e.buffer_barrier()?;
                    let pack = if KV_FP16_ENABLED {
                        pack_f16()
                    } else {
                        Kernel::PrefillCacheLive
                    };
                    for ((lane, &column), cache) in lanes.iter().zip(&columns).zip(&own) {
                        let slot = lane.start * crate::attention_inputs::KV_SLOT_BYTES;
                        let (key, value) = (at(cache.key_cache, slot), at(cache.value_cache, slot));
                        e.dispatch(
                            pack,
                            (lane.ids.len() * 2) as u32,
                            128,
                            &[self.key.at(column), self.value.at(column), key, value],
                            None,
                        )?;
                    }
                    e.buffer_barrier()?;
                    if let Some(_lengths) = short_pair {
                        #[cfg(all(
                            feature = "sequences",
                            feature = "attention-chunked",
                            feature = "kv-fp16"
                        ))]
                        {
                            debug_assert_eq!((self.qkv.stride, self.mixed.stride), (8192, 4096));
                            AttentionDispatch::encode_short_pair(
                                e,
                                [&own[0], &own[1]],
                                self.qkv.slice,
                                self.mixed.slice,
                                _lengths,
                            )?;
                        }
                    } else {
                        #[cfg(feature = "attention-chunked")]
                        {
                            let rows: Vec<_> = lanes
                                .iter()
                                .zip(&columns)
                                .zip(&own)
                                .map(|((lane, &column), work)| attention_dispatch::LaneRows {
                                    work,
                                    queries: self.qkv.at(column),
                                    outputs: self.mixed.at(column),
                                    start: lane.start,
                                    rows: lane.ids.len(),
                                })
                                .collect();
                            plan.encode_lane_rows(e, &rows)?;
                        }
                        // Each call ends with a barrier.
                        #[cfg(not(feature = "attention-chunked"))]
                        for ((lane, &column), cache) in lanes.iter().zip(&columns).zip(&own) {
                            self.attention(e, plan, cache, column, lane.start, lane.ids.len())?;
                        }
                    }
                    self.round(e, products, self.mixed, HIDDEN)?;
                    self.project(
                        e,
                        products,
                        SpecLayout::RowBlocks,
                        &[w.output],
                        self.mixed,
                        self.projected,
                        HIDDEN,
                        HIDDEN,
                    )?;
                }
            }
            e.buffer_barrier()?;
            self.normalize(e, n, Some(self.projected), layer.post_attention_norm)?;
            self.round(e, products, self.norm, HIDDEN)?;
            self.project(
                e,
                products,
                SpecLayout::GateUp,
                &[layer.ffn_gate, layer.ffn_up],
                self.norm,
                self.activated,
                INTERMEDIATE,
                HIDDEN,
            )?;
            e.buffer_barrier()?;
            self.round(e, products, self.activated, INTERMEDIATE)?;
            self.project(
                e,
                products,
                SpecLayout::DownTile,
                &[layer.ffn_down],
                self.activated,
                self.projected,
                HIDDEN,
                INTERMEDIATE,
            )?;
            e.buffer_barrier()?;
            let next_norm = b.layers().get(index + 1).map_or(b.output_norm, |l| l.norm);
            self.normalize(e, n, Some(self.projected), next_norm)?;
        }
        if purpose == Pass::Trunk {
            return Ok(());
        }
        #[cfg(feature = "sampling")]
        let greedy = self.top.is_none();
        #[cfg(not(feature = "sampling"))]
        let greedy = true;
        #[cfg(feature = "sequences")]
        if greedy
            && purpose == Pass::Verdict
            && n >= 3
            && [false, true]
                .iter()
                .any(|&m| width_within(n, MAX_WIDTH, m) == Some(width))
        {
            if let Some(norms) = b.vocab_prune {
                debug_assert_eq!((self.norm.stride, self.logits.stride), (HIDDEN, VOCAB));
                return greedy_verdict(
                    e,
                    b.output,
                    norms,
                    self.norm.slice,
                    self.logits.slice,
                    self.tiles.slice,
                    self.tokens,
                    self.activated.slice,
                    n,
                );
            }
        }
        if greedy && purpose == Pass::Tokens && width == SpecWidth::Two && lanes.len() == 2 {
            if let Some(norms) = b.vocab_prune {
                debug_assert_eq!((self.norm.stride, self.logits.stride), (HIDDEN, VOCAB));
                return greedy_pair(
                    e,
                    b.output,
                    norms,
                    self.norm.slice,
                    self.logits.slice,
                    self.tiles.slice,
                    self.tokens,
                );
            }
        }
        #[cfg(all(feature = "sequences", feature = "sampling"))]
        if let Some(side) = paired_sample {
            debug_assert_eq!((n, lanes.len(), self.top), (2, 2, Some(20)));
            debug_assert_eq!((self.norm.stride, self.logits.stride), (HIDDEN, VOCAB));
            return crate::native_model::paired_sampling::encode(e, b, self, side);
        }
        let low = at(b.output, HIGH_BYTES);
        self.round(e, products, self.norm, HIDDEN)?;
        self.project(
            e,
            products,
            SpecLayout::Vocab,
            &[b.output, low],
            self.norm,
            self.logits,
            VOCAB,
            HIDDEN,
        )?;
        e.buffer_barrier()?;
        #[cfg(feature = "sampling")]
        if let Some(k) = self.top {
            for i in 0..n {
                crate::vocab_prune::encode_top_full(
                    e,
                    self.logits.at(i),
                    self.top_plane.at(i),
                    self.top_area(i),
                    k,
                )?;
            }
            return Ok(());
        }
        let row = |i| output::Workspace {
            normalized: self.norm.at(i),
            logits: self.logits.at(i),
            tiles: self.tiles.at(i),
            token: self.token(i),
        };
        output::OutputDispatch::select_rows(e, n, row)?;
        e.buffer_barrier()
    }
}

/// Scores for agreement only. Norms and seeds use sixteen words of
/// the last consumed activation plane. No extra logits plane is needed.
#[cfg(feature = "sequences")]
pub(crate) fn greedy_verdict<E: Encoder>(
    e: &mut E,
    weights: Slice,
    norms: Slice,
    x: Slice,
    logits: Slice,
    tiles: Slice,
    ids: Slice,
    summary: Slice,
    live: usize,
) -> io::Result<()> {
    const _: () = assert!(HIDDEN == 4096 && VOCAB == 248_320 && MAX_WIDTH == 8);
    debug_assert!((3..=8).contains(&live));
    let low = at(weights, HIGH_BYTES);
    let (high, exact, rows, exact_rows) = if live <= 4 {
        (Kernel::FourHigh, Kernel::FourExact, 16, 4)
    } else {
        (Kernel::EightHigh, Kernel::EightExact, 8, 128)
    };
    let select = |e: &mut E| -> io::Result<()> {
        output::OutputDispatch::select_rows(e, live, |i| output::Workspace {
            normalized: at(x, i * HIDDEN * 4),
            logits: at(logits, i * VOCAB * 4),
            tiles: at(tiles, i * (2 * output::TILES).next_multiple_of(64) * 4),
            token: at(ids, i * 4),
        })?;
        e.buffer_barrier()
    };
    for i in 0..live {
        e.dispatch(
            Kernel::VocabNorm,
            1,
            128,
            &[at(x, i * HIDDEN * 4), at(summary, i * 4)],
            None,
        )?;
    }
    e.dispatch(
        high,
        (VOCAB / rows) as u32,
        128,
        &[weights, x, logits],
        None,
    )?;
    e.buffer_barrier()?;
    select(e)?;
    e.dispatch(
        Kernel::VerdictSeed,
        live as u32,
        32,
        &[weights, low, x, ids, at(summary, 32)],
        None,
    )?;
    e.buffer_barrier()?;
    let count = (live as u32).to_le_bytes();
    e.dispatch(
        exact,
        (VOCAB / exact_rows) as u32,
        128,
        &[weights, low, x, norms, summary, logits],
        Some((6, &count)),
    )?;
    e.buffer_barrier()?;
    select(e)
}

/// The high sweep uses eight SIMD groups per workgroup and two rows per SIMD group.
pub(crate) const PAIR_HIGH_THREADS: u32 = 256;
const PAIR_HIGH_ROWS_PER_GROUP: usize = PAIR_HIGH_THREADS as usize / 32 * 2;

/// Only two logits planes are live for a greedy pair. Reuse two more
/// for upper bounds and a fifth for the input norms and exact cutoffs.
/// The proxy scores and IDs are overwritten by the exact selection.
pub(crate) fn greedy_pair<E: Encoder>(
    e: &mut E,
    weights: Slice,
    norms: Slice,
    x: Slice,
    logits: Slice,
    tiles: Slice,
    ids: Slice,
) -> io::Result<()> {
    const _: () = assert!(HIDDEN == 4096 && VOCAB == 248_320 && MAX_WIDTH >= 5);
    let low = at(weights, HIGH_BYTES);
    let bounds = at(logits, 2 * VOCAB * 4);
    let lengths = at(logits, 4 * VOCAB * 4);
    let cutoffs = at(lengths, 8);
    let groups = (VOCAB / 4) as u32;
    let select = |e: &mut E| -> io::Result<()> {
        for i in 0..2 {
            output::OutputDispatch::select(
                e,
                &output::Workspace {
                    normalized: at(x, i * HIDDEN * 4),
                    logits: at(logits, i * VOCAB * 4),
                    tiles,
                    token: at(ids, i * 4),
                },
            )?;
            // The next reduction reuses the same tile scratch.
            e.buffer_barrier()?;
        }
        Ok(())
    };
    for i in 0..2 {
        e.dispatch(
            Kernel::VocabNorm,
            1,
            128,
            &[at(x, i * HIDDEN * 4), at(lengths, i * 4)],
            None,
        )?;
    }
    e.buffer_barrier()?;
    const _: () = assert!(VOCAB.is_multiple_of(PAIR_HIGH_ROWS_PER_GROUP));
    let high_groups = (VOCAB / PAIR_HIGH_ROWS_PER_GROUP) as u32;
    e.dispatch(
        Kernel::PairHigh,
        high_groups,
        PAIR_HIGH_THREADS,
        &[weights, x, norms, logits, bounds, lengths],
        None,
    )?;
    e.buffer_barrier()?;
    select(e)?;
    e.dispatch(
        Kernel::PairSeed,
        1,
        64,
        &[weights, low, x, ids, cutoffs],
        None,
    )?;
    e.buffer_barrier()?;
    e.dispatch(
        Kernel::PairExact,
        groups,
        128,
        &[weights, low, x, bounds, cutoffs, logits],
        None,
    )?;
    e.buffer_barrier()?;
    select(e)
}

#[cfg(feature = "kv-fp16")]
fn pack_f16() -> Kernel {
    Kernel::PackKvF16
}
#[cfg(not(feature = "kv-fp16"))]
fn pack_f16() -> Kernel {
    unreachable!("FP16 K/V needs the kv-fp16 feature")
}

/// Sequence `s`'s persistent ranges of layer `layer`.
fn sequence_layer(b: &Bindings, s: usize, layer: usize) -> io::Result<Persistent> {
    b.workspace
        .persistent_of(s)
        .and_then(|p| p.get(layer))
        .copied()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "No such sequence"))
}

fn copy(e: &mut impl Encoder, src: Slice, dst: Slice, bytes: usize) -> io::Result<()> {
    debug_assert_eq!(bytes % 16, 0);
    let words = (bytes / 16) as u32;
    e.dispatch(
        Kernel::SpecCopy,
        words.div_ceil(256),
        256,
        &[src, dst],
        Some((2, &words.to_le_bytes())),
    )
}

fn params<const N: usize>(words: [u32; N]) -> [u8; 20] {
    let mut bytes = [0; 20];
    for (out, word) in bytes.chunks_exact_mut(4).zip(words) {
        out.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_scratch_holds_only_the_trunk_planes_of_its_width() {
        let s = Scratch::prompt(7);
        assert_eq!(
            s.hidden.slice.byte_offset,
            (QKV + 64 + 64) * 4 * PROMPT_WIDTH
        );
        assert_eq!(s.logits.slice.byte_offset, s.len);
        assert_eq!(s.snapshot.byte_offset, s.len);
        assert_eq!(
            s.final_row(PROMPT_WIDTH - 1).byte_offset,
            s.norm.slice.byte_offset + (PROMPT_WIDTH - 1) * HIDDEN * 4
        );
        assert!(s.len < 4 << 20);
        assert_eq!(
            SpecWidth::ALL.map(SpecWidth::positions).last(),
            Some(&PROMPT_WIDTH)
        );
    }

    #[test]
    fn the_policy_carries_proposals_only_into_a_pass_they_are_expected_to_repay() {
        assert_eq!(carry(0, 0.9), 0);
        // Proposals that are rarely right are not worth a wider pass.
        assert_eq!(carry(7, 0.05), 0);
        // Proposals that are always right fill the widest pass.
        assert_eq!(carry(7, 0.99), 7);
        assert_eq!(carry(100, 0.99), 7);
        assert_eq!(carry(3, 0.99), 3);
        // In between, four positions repay their cost before eight do.
        assert_eq!(carry(7, 0.35), 3);
        for p in [0.0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0] {
            for k in 0..20 {
                let c = carry(k, p);
                assert!(c <= k && c < MAX_WIDTH);
                if c > 0 {
                    let (_, cost) = PASS_COST.iter().copied().find(|&(w, _)| w > c).unwrap();
                    assert!(
                        expected_tokens(c, p) / cost > 1.0 / PASS_COST[0].1,
                        "p {p} k {k}"
                    );
                }
            }
        }
    }

    #[test]
    fn drafts_that_cost_to_make_are_drafted_only_when_they_repay_their_cost() {
        assert_eq!(carry_drafted(0, 0.99, 0.08), 0);
        // Free drafts that are always right fill the widest pass.
        assert_eq!(carry_drafted(7, 0.99, 0.0), 7);
        // Drafts right about two times in three are kept short.
        let short = carry_drafted(7, 0.67, 0.077);
        assert!((1..=3).contains(&short), "{short}");
        // Drafts right nine times in ten, at the high:131072 cost, go longer.
        assert!(carry_drafted(7, 0.9, 0.077) > short);
        // A draft dearer than a plain step is never made.
        assert_eq!(carry_drafted(7, 0.9, 1.0), 0);
        for p in [0.0, 0.3, 0.5, 0.67, 0.8, 0.95, 1.0] {
            for d in [0.0, 0.04, 0.077, 0.135, 0.3] {
                let c = carry_drafted(7, p, d);
                assert!(c < MAX_WIDTH);
                if c > 0 {
                    let (_, cost) = PASS_COST.iter().copied().find(|&(w, _)| w > c).unwrap();
                    assert!(
                        expected_tokens(c, p) / (cost + c as f64 * d) > 1.0,
                        "p {p} d {d}"
                    );
                }
                // A dearer draft is never longer.
                assert!(carry_drafted(7, p, d + 0.05) <= c, "p {p} d {d}");
            }
        }
    }

    #[test]
    fn a_steady_estimate_starts_quick_and_then_ignores_chance_hits() {
        let drafts = |p: Acceptance| carry_drafted(7, p.0, 0.038);
        // Half of the drafts accepted, long enough to settle. One whole draft
        // of three then lifts the quick estimate past three, not the steady one.
        let (mut quick, mut steady) = (Acceptance::new(), Acceptance::new());
        for _ in 0..20 {
            quick.judge(2, 1);
            steady.judge_steady(2, 1);
        }
        assert_eq!([drafts(quick), drafts(steady)], [3, 3]);
        quick.judge(3, 3);
        steady.judge_steady(3, 3);
        assert!(
            drafts(quick) > 3 && drafts(steady) == 3,
            "quick {quick:?}, steady {steady:?}"
        );
        // At the start of a reply the head knows, both ask for four drafts at once.
        let (mut quick, mut steady) = (Acceptance::new(), Acceptance::new());
        quick.judge(3, 3);
        steady.judge_steady(3, 3);
        assert_eq!([drafts(quick), drafts(steady)], [4, 4]);
    }

    #[test]
    fn the_acceptance_estimate_follows_judged_proposals_and_drifts_back_when_idle() {
        let mut a = Acceptance::new();
        for _ in 0..30 {
            a.judge(3, 3);
        }
        assert!(a.0 > 0.99);
        for _ in 0..30 {
            a.judge(3, 0);
        }
        assert!(a.0 < 0.01);
        // Only proposals reached are judged: three kept of seven judges four.
        let mut b = Acceptance::new();
        b.judge(7, 3);
        let mut c = Acceptance::new();
        for hit in [1.0, 1.0, 1.0, 0.0] {
            c.0 += Acceptance::WEIGHT * (hit - c.0);
        }
        assert_eq!(b.0, c.0);
        let low = a.0;
        for _ in 0..20 {
            a.idle();
        }
        assert!(a.0 > low && a.0 < Acceptance::PRIOR);
    }

    #[test]
    fn the_draft_length_at_short_context_is_carry_drafted() {
        for p in [0.0, 0.3, 0.5, 0.67, 0.8, 0.95, 1.0] {
            for d in [0.0, 0.04, 0.077, 0.135, 0.3] {
                assert_eq!(
                    draft_length(7, p, d, 0),
                    carry_drafted(7, p, d),
                    "p {p} d {d}"
                );
                // Proposals that are never right are never drafted, at any context.
                if p == 0.0 {
                    assert_eq!(draft_length(7, p, d, 50_000), 0);
                }
            }
        }
        assert_eq!(lane_cost(0, 8), 0.0);
        assert!(lane_cost(50_000, 2) > lane_cost(50_000, 1));
    }

    #[test]
    fn the_lane_plan_of_one_short_sequence_is_carry() {
        for p in [0.0, 0.05, 0.1, 0.3, 0.35, 0.5, 0.7, 0.9, 0.99, 1.0] {
            for k in 0..12 {
                let lane = LaneDraft {
                    context: 0,
                    available: k,
                    p,
                    per_proposal: 0.0,
                };
                assert_eq!(plan_lanes(&[lane]), vec![carry(k, p)], "p {p} k {k}");
            }
        }
    }

    #[test]
    fn the_lane_plan_shares_the_pass_and_pays_for_long_contexts() {
        let lane = |context, available, p| LaneDraft {
            context,
            available,
            p,
            per_proposal: 0.0,
        };
        // Two short lanes always fit in eight columns together.
        let plan = plan_lanes(&[lane(13, 7, 0.99), lane(13, 7, 0.99)]);
        assert_eq!(plan.iter().map(|c| c + 1).sum::<usize>(), 8);
        // A lane whose proposals are never right carries none; the other may.
        let plan = plan_lanes(&[lane(3000, 7, 0.0), lane(3000, 7, 0.9)]);
        assert_eq!(plan[0], 0);
        assert!(plan[1] > 0);
        // Extra rows over a long context cost more.
        let extra = |context, rows| pass_cost(&[(context, rows)]) - pass_cost(&[(context, 1)]);
        assert!((2..=MAX_WIDTH).all(|rows| extra(50_000, rows) > extra(13, rows)));
        // The plan weighs that against the reads of every lane, which more
        // tokens share: it is the best of all, whatever the context.
        for context in [13, 50_000] {
            for p in [0.3, 0.5, 0.7, 0.9] {
                let rate = |c: usize| {
                    (expected_tokens(c, p) + 1.0) / pass_cost(&[(context, c + 1), (context, 1)])
                };
                let plan = plan_lanes(&[lane(context, 7, p), lane(context, 0, 0.0)]);
                assert!(
                    (0..MAX_WIDTH - 1).all(|c| rate(plan[0]) >= rate(c)),
                    "context {context} p {p}: {plan:?}"
                );
            }
        }
        // The plans of these costs, so that a change of a table shows here.
        let carried = |context, p| plan_lanes(&[lane(context, 7, p), lane(context, 0, 0.0)])[0];
        assert_eq!(
            [carried(13, 0.3), carried(13, 0.5), carried(13, 0.9)],
            [2, 3, 4]
        );
        assert_eq!(
            [
                carried(50_000, 0.3),
                carried(50_000, 0.5),
                carried(50_000, 0.9)
            ],
            [2, 3, 6]
        );
        // The cost of a lone row is a plain step plus its context's attention.
        assert_eq!(pass_cost(&[(0, 1)]), 1.0);
        assert!(pass_cost(&[(50_000, 1), (50_000, 1)]) > pass_cost(&[(3000, 1), (3000, 1)]));
        assert!(plan_lanes(&[lane(10, 7, 0.9); 9]).iter().all(|&c| c == 0));
    }

    /// The dispatches since the last barrier, for the check below.
    #[cfg(all(feature = "sequences", feature = "attention-chunked"))]
    #[derive(Default)]
    struct Overlaps {
        waiting: Vec<(Kernel, Slice, bool)>,
        dispatches: usize,
        together: usize,
    }

    #[cfg(all(feature = "sequences", feature = "attention-chunked"))]
    impl Encoder for Overlaps {
        fn dispatch(
            &mut self,
            kernel: Kernel,
            _: u32,
            _: u32,
            bindings: &[Slice],
            _: Option<(usize, &[u8])>,
        ) -> io::Result<()> {
            let last = bindings.len() - 1;
            // The bindings that a kernel writes.
            let written: &[usize] = match kernel {
                Kernel::Spec(..)
                | Kernel::SpecMatrix(..)
                | Kernel::SpecStored(..)
                | Kernel::SpecRoundHalf
                | Kernel::SpecCopy
                | Kernel::PrefillRms
                | Kernel::PrefillEmbed
                | Kernel::PrefillDeltaInputs
                | Kernel::AttentionMerge
                | Kernel::AttentionMergeSplit
                | Kernel::AttentionMatrixMerge
                | Kernel::ArgmaxTiles
                | Kernel::ArgmaxFinal
                | Kernel::VocabNorm
                | Kernel::FourHigh
                | Kernel::EightHigh
                | Kernel::FourExact
                | Kernel::EightExact
                | Kernel::VerdictSeed => &[last],
                Kernel::PrefillEmbedNorm => &[1, 3],
                Kernel::PrefillConv | Kernel::PrefillPrepare => &[0, 1],
                Kernel::PrefillDeltaStep | Kernel::PackKvF16 | Kernel::PrefillCacheLive => &[2, 3],
                Kernel::PrefillDeltaOutput => &[0],
                Kernel::AttentionChunks
                | Kernel::AttentionChunksF16
                | Kernel::AttentionChunksSplit
                | Kernel::AttentionChunksSplitF16
                | Kernel::AttentionMatrix8
                | Kernel::AttentionMatrix16
                | Kernel::AttentionMatrix32 => &[3, 4],
                other => panic!("{other:?} runs in a concurrent pass: say here what it writes"),
            };
            for (i, slice) in bindings.iter().enumerate() {
                let writes = written.contains(&i);
                for (before, other, wrote) in &self.waiting {
                    assert!(
                        slice != other || !(writes || *wrote),
                        "{kernel:?} binding {i} meets {before:?} with no barrier"
                    );
                }
            }
            self.dispatches += 1;
            self.together += usize::from(!self.waiting.is_empty());
            self.waiting.extend(
                bindings
                    .iter()
                    .enumerate()
                    .map(|(i, &slice)| (kernel, slice, written.contains(&i))),
            );
            Ok(())
        }
        fn buffer_barrier(&mut self) -> io::Result<()> {
            self.waiting.clear();
            Ok(())
        }
    }

    /// `pass_lanes_mode` runs joint passes in a concurrent encoder, where only a
    /// barrier orders two dispatches.
    /// It compares where slices begin, because a `Slice` has no length: a
    /// dispatch that writes past its own rows goes unseen here.
    #[cfg(all(feature = "sequences", feature = "attention-chunked"))]
    #[test]
    fn a_barrier_divides_every_two_dispatches_of_a_joint_pass_that_share_what_one_writes() {
        let directory = crate::test_directory::directory();
        let plan = AttentionDispatch::new(8192, EPSILON).unwrap();
        for (sequences, rows, matrix) in [
            (2, 4, false),
            (2, 8, true),
            (4, 1, false),
            (4, 2, false),
            (4, 8, true),
            (8, 1, false),
            (8, 1, true),
            (8, 3, true),
        ] {
            let b = Bindings::with_sequences(&directory, 8192, 4 << 30, sequences).unwrap();
            let mut scratch = Scratch::new(9, sequences);
            scratch.matrix = matrix;
            let ids = vec![1; rows];
            // Short, long and unequal contexts reach every reader of the caches.
            let lanes: Vec<_> = (0..sequences)
                .map(|sequence| Lane {
                    sequence,
                    start: [40, 700, 3000, 8000][sequence % 4],
                    ids: &ids,
                })
                .collect();
            let width = SpecWidth::JOINT
                .into_iter()
                .find(|w| w.positions() >= rows * sequences)
                .unwrap();
            for purpose in [Pass::Tokens, Pass::Verdict, Pass::Full] {
                let mut e = Overlaps::default();
                for lane in &lanes {
                    scratch
                        .encode_snapshot_of(&mut e, &b, lane.sequence)
                        .unwrap();
                }
                scratch
                    .encode_lanes(&mut e, &b, &plan, &lanes, width, purpose, None)
                    .unwrap();
                assert!(
                    e.waiting.is_empty() && e.together * 3 > e.dispatches,
                    "{} of {}",
                    e.together,
                    e.dispatches
                );
            }
        }
    }

    #[cfg(feature = "sequences")]
    #[test]
    fn the_wide_plan_is_near_the_best_of_all_plans() {
        let rate = |lanes: &[LaneDraft], carried: &[usize]| {
            lanes
                .iter()
                .zip(carried)
                .map(|(l, &c)| expected_tokens(c, l.p))
                .sum::<f64>()
                / wide_cost(lanes, carried, 0.04)
        };
        for contexts in [[13, 13, 13], [10_000, 10_000, 10_000], [100, 3000, 50_000]] {
            for odds in [
                [0.1, 0.1, 0.1],
                [0.5, 0.7, 0.9],
                [0.95, 0.95, 0.95],
                [0.0, 1.0, 0.5],
            ] {
                for (per_proposal, most) in [(0.0, 16), (0.02, 16), (0.02, 32), (0.08, 32)] {
                    let lanes: Vec<_> = contexts
                        .iter()
                        .zip(odds)
                        .map(|(&context, p)| LaneDraft {
                            context,
                            available: 7,
                            p,
                            per_proposal,
                        })
                        .collect();
                    let mut best = 0.0_f64;
                    for code in 0..512 {
                        let plan = [code & 7, code >> 3 & 7, code >> 6];
                        if plan.iter().sum::<usize>() + 3 <= most {
                            best = best.max(rate(&lanes, &plan));
                        }
                    }
                    let plan = plan_wide(&lanes, most, 0.04);
                    assert!(plan.iter().sum::<usize>() + 3 <= most);
                    assert!(
                        rate(&lanes, &plan) >= 0.99 * best,
                        "{contexts:?} {odds:?} {per_proposal} {plan:?}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "sequences")]
    #[test]
    fn lanes_draft_in_a_wide_pass_only_where_it_repays() {
        let plan = |lanes: usize, p, available, most| {
            plan_wide(
                &vec![
                    LaneDraft {
                        context: 10_000,
                        available,
                        p,
                        per_proposal: 0.015
                    };
                    lanes
                ],
                most,
                0.04,
            )
        };
        // Equal requests draft equally deep, so that few rounds make the drafts.
        assert_eq!(plan(8, 0.99, 7, 16), [1; 8]);
        assert_eq!(plan(8, 0.99, 7, 32), [3; 8]);
        assert_eq!(plan(4, 0.99, 7, 16), [3; 4]);
        assert_eq!(plan(4, 0.99, 7, 32), [7; 4]);
        assert_eq!(plan(2, 0.99, 7, 16), [7; 2]);
        assert_eq!(plan(8, 0.99, 0, 32), [0; 8]);
        assert_eq!(plan(8, 0.99, 7, 8), [0; 8]);
        assert_eq!(plan(8, 0.05, 7, 32), [0; 8]);
        assert_eq!(plan(2, 0.05, 7, 16), [0; 2]);
        // One slightly better lane does not take the drafts of the others.
        let mut lanes = [LaneDraft {
            context: 10_000,
            available: 7,
            p: 0.95,
            per_proposal: 0.015,
        }; 8];
        lanes[3].p = 0.999;
        assert!(plan_wide(&lanes, 16, 0.04).iter().all(|&c| c <= 2));
        // Proposals from the text cost no round.
        lanes[3].per_proposal = 0.0;
        assert_eq!(plan_wide(&lanes, 32, 0.04)[3], 7);
        // More lanes than a pass serves carry nothing.
        assert_eq!(
            plan_wide(
                &[LaneDraft {
                    context: 10,
                    available: 7,
                    p: 0.9,
                    per_proposal: 0.0
                }; 9],
                16,
                0.0
            ),
            [0; 9]
        );
    }

    #[cfg(feature = "sequences")]
    #[test]
    fn a_session_gets_the_columns_that_its_requests_can_fill() {
        let rows = [1, 2, 3, 8].map(|n| Scratch::new(3, n).rows);
        assert_eq!(rows, [8, 16, 32, 32]);
        let of = |n, matrix, widest| {
            Scratch {
                matrix,
                widest,
                ..Scratch::new(3, n)
            }
            .joint_width()
        };
        assert_eq!(
            [
                of(8, false, 32),
                of(8, true, 32),
                of(8, true, 16),
                of(2, true, 32),
                of(1, true, 32)
            ],
            [8, 32, 16, 16, 8]
        );
        let snapshots = 6 * (STATE_BYTES + HISTORY_BYTES) * RECURRENT_LAYERS;
        let columns = Scratch::new(3, 8).len - Scratch::new(3, 2).len - snapshots;
        assert!(columns < 48 << 20, "{columns}");
    }

    #[test]
    fn the_narrowest_pass_that_holds_the_positions_is_chosen() {
        let n = |k| width_for(k).map(SpecWidth::positions);
        assert_eq!(
            [n(1), n(2), n(3), n(4), n(5), n(6), n(7), n(9)],
            [
                Some(2),
                Some(2),
                Some(4),
                Some(4),
                Some(5),
                Some(6),
                Some(8),
                None
            ]
        );
    }

    #[cfg(feature = "sequences")]
    #[test]
    fn five_and_six_rows_take_their_own_columns_unless_the_matrix_units_run_them() {
        let n = |rows, most, matrix| width_within(rows, most, matrix).map(SpecWidth::positions);
        assert_eq!(
            [n(5, 8, false), n(5, 8, true), n(5, 16, true)],
            [Some(5), Some(8), Some(8)]
        );
        assert_eq!(
            [n(6, 8, false), n(6, 8, true), n(7, 8, false)],
            [Some(6), Some(8), Some(8)]
        );
        assert_eq!(
            [n(4, 8, true), n(9, 16, true), n(9, 8, false)],
            [Some(4), Some(16), None]
        );
        let exact = Scratch::new(3, 2);
        assert!(!exact.rounds([1, 1].into_iter()));
        let joint = Scratch {
            matrix: true,
            ..Scratch::new(3, 5)
        };
        assert!(joint.rounds([1; 5].into_iter()));
        // One sequence keeps the exact products, and so do drafts in passes of eight.
        assert!(joint.rounds([4, 1].into_iter()) && !joint.rounds([1].into_iter()));
        assert!(!Scratch {
            widest: MAX_WIDTH,
            ..joint
        }
        .rounds([4, 1].into_iter()));
    }

    #[test]
    fn the_archive_covers_qkv_alpha_and_beta_and_nothing_else() {
        let s = Scratch::new(3, 1);
        assert_eq!(
            s.alpha.slice.byte_offset,
            s.qkv.slice.byte_offset + QKV * 4 * MAX_WIDTH
        );
        assert_eq!(s.archive_bytes, (QKV + 64 + 64) * 4 * MAX_WIDTH);
        assert_eq!(
            s.hidden.slice.byte_offset,
            s.qkv.slice.byte_offset + s.archive_bytes
        );
        assert!(s.snapshot.byte_offset + (STATE_BYTES + HISTORY_BYTES) * RECURRENT_LAYERS <= s.len);
        // Each sequence has its own snapshot, after the one before it.
        let two = Scratch::new(3, 2);
        assert_eq!(
            two.snapshot_of(1, 0).0.byte_offset - two.snapshot.byte_offset,
            (STATE_BYTES + HISTORY_BYTES) * RECURRENT_LAYERS
        );
        assert_eq!(
            two.snapshot_of(1, 0).0.byte_offset,
            two.snapshot_of(0, RECURRENT_LAYERS - 1).1.byte_offset + HISTORY_BYTES
        );
        // Strides the prefill kernels assume for each position.
        assert_eq!(
            [
                s.qkv.stride,
                s.alpha.stride,
                s.gates.stride,
                s.mixed.stride,
                s.key.stride
            ],
            [8192, 64, 64, 4096, 1024]
        );
        for slice in [
            s.qkv.slice,
            s.hidden.slice,
            s.logits.slice,
            s.archive,
            s.snapshot,
        ] {
            assert_eq!(slice.byte_offset % 256, 0);
        }
    }
    #[test]
    fn one_embedding_grid_keeps_lane_order_and_norm_ownership() {
        #[derive(Default)]
        struct Spy(Vec<(Kernel, u32, u32, Vec<Slice>, Vec<u32>)>, usize);
        impl Encoder for Spy {
            fn dispatch(
                &mut self,
                k: Kernel,
                groups: u32,
                threads: u32,
                bindings: &[Slice],
                inline: Option<(usize, &[u8])>,
            ) -> io::Result<()> {
                let (index, bytes) = inline.unwrap_or((bindings.len(), &[]));
                assert_eq!(index, bindings.len());
                let ids = bytes
                    .chunks_exact(4)
                    .map(|id| u32::from_le_bytes(id.try_into().unwrap()))
                    .collect();
                self.0.push((k, groups, threads, bindings.to_vec(), ids));
                Ok(())
            }
            fn buffer_barrier(&mut self) -> io::Result<()> {
                self.1 += 1;
                Ok(())
            }
        }
        let table = Slice {
            buffer: 1,
            byte_offset: 128,
        };
        let norm = Slice {
            buffer: 2,
            byte_offset: 64,
        };
        let s = Scratch::new(3, 2);
        let last = VOCAB as u32 - 1;
        let ids = [last, 0, last, 6, 2, 1, 0, 5];
        for n in 2..=MAX_WIDTH {
            let lanes = [
                Lane {
                    sequence: 1,
                    start: 17,
                    ids: &ids[..1],
                },
                Lane {
                    sequence: 0,
                    start: 39,
                    ids: &ids[1..n],
                },
            ];
            for weights in [Some(norm), None] {
                let mut spy = Spy::default();
                s.embed_lanes(
                    &mut spy,
                    &EmbeddingTable::resident(table),
                    &lanes,
                    n,
                    weights,
                )
                .unwrap();
                assert_eq!((spy.0.len(), spy.1), (1, 1));
                let (k, g, t, b, data) = spy.0.pop().unwrap();
                assert_eq!(data, &ids[..n]);
                if weights.is_some() {
                    assert_eq!((k, g, t), (Kernel::PrefillEmbedNorm, n as u32, 256));
                    assert_eq!(b, [table, s.hidden.slice, norm, s.norm.slice]);
                } else {
                    assert_eq!((k, g, t), (Kernel::PrefillEmbed, n as u32 * 32, 128));
                    assert_eq!(b, [table, s.hidden.slice]);
                }
            }
        }
        let invalid = [last + 1];
        let lanes = [
            Lane {
                sequence: 0,
                start: 0,
                ids: &ids[..1],
            },
            Lane {
                sequence: 1,
                start: 0,
                ids: &invalid,
            },
        ];
        let mut spy = Spy::default();
        assert_eq!(
            s.embed_lanes(
                &mut spy,
                &EmbeddingTable::resident(table),
                &lanes,
                2,
                Some(norm)
            )
            .unwrap_err()
            .kind(),
            io::ErrorKind::InvalidInput
        );
        assert!(spy.0.is_empty());
    }
}
