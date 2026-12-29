//! Several sequences in one session, advanced together by one pass.
//!
//! Each sequence owns its recurrent states, convolution rings, K/V caches
//! and position (`DecodeWorkspace::with_sequences`); the weights, the scratch
//! and the speculative pass's planes are shared. `select` binds every layer
//! to one sequence, so every single-sequence path (the plain step, the
//! blocked prefill, the speculative pass and its rollback) acts on that
//! sequence unchanged. `step_sequences` advances several sequences by one
//! token each in one pass: one column per sequence through every projection,
//! and the convolution, delta step, rotary preparation, K/V write and
//! attention of each layer once per sequence on its own state
//! (`speculate::Scratch::encode_lanes`). Each sequence's token, retained logits and
//! state are those of a plain step of that sequence alone, bit for bit
//! (checked on the real model below).
use std::{
    io,
    time::{Duration, Instant},
};

use super::{buffer_bytes, NativeModel, Pending};
use crate::{
    first_projection::CACHE_BYTES,
    metal::Slice,
    native_encoder::MetalEncoder,
    qwen35::VOCABULARY,
    speculate::{width_within, Journal, JournalLane, Lane, Pass, MAX_WIDTH},
};

/// Settings for two ordinary sequences sharing one set of model weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairOptions {
    /// Reuse exact first-layer projections across paired steps.
    pub first_projection_cache: bool,
    /// Screen vocabulary rows before exact top-20 scoring for recommended sampling.
    pub five_bit_vocabulary: bool,
}

impl Default for PairOptions {
    fn default() -> Self {
        Self {
            first_projection_cache: true,
            five_bit_vocabulary: cfg!(feature = "sampling"),
        }
    }
}

impl PairOptions {
    pub(super) fn for_session(sequences: usize) -> io::Result<Self> {
        if sequences != 2 {
            return Ok(Self {
                first_projection_cache: false,
                five_bit_vocabulary: false,
            });
        }
        let switch = |key| match std::env::var(key).as_deref() {
            Ok("0") => Ok(false),
            Ok("1") | Err(std::env::VarError::NotPresent) => Ok(true),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Set {key} to 0 or 1"),
            )),
        };
        Ok(Self {
            first_projection_cache: switch("LWIE_FIRST_PROJECTION_CACHE")?,
            five_bit_vocabulary: cfg!(feature = "sampling") && switch("LWIE_PAIRED_SAMPLING")?,
        })
    }
}

/// Keep the verifier geometry and agree only on the visible prefix.
fn bounded_verdict(
    ids: &[u32],
    tokens: &[u32],
    limit: usize,
) -> io::Result<crate::agreement::Accepted> {
    let n = ids.len().min(limit);
    crate::agreement::agreement(&ids[..n], &tokens[..n])
}

impl NativeModel {
    /// Load the model with `sequences` sequences of `capacity` positions
    /// each, every one reset, sequence 0 selected.
    pub fn load_sequences<R: super::ModelSource>(
        reader: R,
        file_len: u64,
        capacity: usize,
        sequences: usize,
    ) -> io::Result<Self> {
        let mut model = Self::open(reader, file_len, capacity, sequences)?;
        for s in 1..sequences {
            model.reset_sequence(s)?;
        }
        Ok(model)
    }

    /// Configure an ordinary pair before scratch and prompt preparation.
    pub fn set_pair_options(&mut self, options: PairOptions) -> io::Result<()> {
        if self.sequences() != 2
            || self.speculation.is_some()
            || self.blocked_prefill.is_some()
            || (options.five_bit_vocabulary && !cfg!(feature = "sampling"))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Configure the pair at load time with supported options",
            ));
        }
        self.pair_options = options;
        Ok(())
    }

    /// Run the projections of joint passes over five to thirty-two columns in the
    /// matrix units (`on`), or in the exact kernels, which end at eight. The matrix units round,
    /// so a sequence can then get other tokens than its plain steps alone
    /// give. On after `enable_speculation` in a session of two sequences or
    /// more on the M5 Pro, unless `LWIE_SPEC_MATRIX=0`. An error leaves the
    /// exact kernels in use.
    pub fn set_matrix_products(&mut self, on: bool) -> io::Result<()> {
        let spec = self
            .speculation
            .as_mut()
            .ok_or_else(|| io::Error::other("Speculation is not enabled"))?;
        spec.scratch.matrix = false;
        if on {
            unsafe {
                self.pipelines
                    .enable_spec_matrix(self.device.0, self.queue.0)?;
            }
        }
        spec.scratch.matrix = on;
        Ok(())
    }

    /// Let joint passes in the matrix units hold up to `columns`, 8, 16 or 32,
    /// and no more than the session has.
    pub(crate) fn set_joint_columns(&mut self, columns: usize) {
        if let Some(spec) = self.speculation.as_mut() {
            spec.scratch.widest = columns;
        }
    }

    /// The most columns of a joint pass with the eager rollback.
    fn joint_width(&self) -> usize {
        self.speculation
            .as_ref()
            .map_or(MAX_WIDTH, |s| s.scratch.joint_width())
    }

    /// Whether joint passes of five columns or more run in the matrix units.
    pub fn matrix_products(&self) -> bool {
        self.speculation
            .as_ref()
            .is_some_and(|spec| spec.scratch.matrix)
    }

    /// The matrix products with the positions in another form, to compare them.
    /// The next call of `set_matrix_products` keeps it.
    #[cfg(test)]
    pub(crate) fn set_matrix_hold(&mut self, hold: crate::spec_matrix::Hold) -> io::Result<()> {
        self.set_matrix_products(false)?;
        unsafe {
            self.pipelines
                .replace_spec_matrix(self.device.0, self.queue.0, hold)?;
        }
        if let Some(spec) = self.speculation.as_mut() {
            spec.scratch.stores_positions = false;
        }
        self.set_matrix_products(true)
    }

    /// Requested optimizations. Each dispatch also checks its runtime eligibility.
    pub fn pair_options(&self) -> PairOptions {
        self.pair_options
    }

    /// Successful paired passes that restored two rows, saved rows, or used
    /// the five-bit screen. Take deltas across visits on this resident model.
    pub fn pair_optimization_counts(&self) -> (usize, usize, usize) {
        self.pair_counts
    }

    /// Sequences the session holds.
    pub fn sequences(&self) -> usize {
        self.bindings.workspace.sequences()
    }

    /// The sequence `greedy`, `speculate`, `reset` and `position` act on.
    pub fn selected(&self) -> usize {
        self.bindings.workspace.selected()
    }

    /// Make `s` the sequence every single-sequence method acts on.
    pub fn select(&mut self, s: usize) -> io::Result<()> {
        let old = self.selected();
        if s == old {
            return Ok(());
        }
        self.bindings.select(s)?;
        self.parked[old] = self.position;
        self.position = self.parked[s];
        Ok(())
    }

    /// Positions sequence `s` has consumed.
    pub fn position_of(&self, s: usize) -> Option<usize> {
        if s == self.selected() {
            Some(self.position)
        } else {
            self.parked.get(s).copied()
        }
    }

    fn set_position_of(&mut self, s: usize, position: usize) {
        if s == self.selected() {
            self.position = position
        } else {
            self.parked[s] = position
        }
    }

    /// Start sequence `s` afresh; no other sequence changes.
    pub fn reset_sequence(&mut self, s: usize) -> io::Result<()> {
        let ranges: Vec<_> = self
            .bindings
            .workspace
            .reset_ranges_of(s)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "No such sequence"))?
            .collect();
        self.poisoned = true;
        self.trim_embedding();
        for range in ranges {
            buffer_bytes(&mut self.buffers, range.start, range.byte_len)?.fill(0);
        }
        self.set_position_of(s, 0);
        self.poisoned = false;
        Ok(())
    }

    /// Advance each named sequence by one token in one pass: `(sequence,
    /// token)` per lane, each sequence at most once. Returns each lane's
    /// greedy next token, which is what a plain step of that sequence alone
    /// returns. Needs `enable_speculation` (the pass's scratch, and the
    /// attention reader every plain step must share with the pass).
    pub fn step_sequences(&mut self, lanes: &[(usize, u32)]) -> io::Result<Vec<u32>> {
        let ids: Vec<(usize, [u32; 1])> = lanes.iter().map(|&(s, id)| (s, [id])).collect();
        let lanes: Vec<(usize, &[u32])> = ids.iter().map(|(s, id)| (*s, &id[..])).collect();
        self.run_lanes(&lanes, Pass::Tokens)
    }

    /// One pass over lanes of any length: each sequence consumes its IDs at
    /// its next positions and keeps them all. Returns the greedy token after
    /// each column, lanes in order.
    pub(crate) fn run_lanes(
        &mut self,
        lanes: &[(usize, &[u32])],
        purpose: Pass,
    ) -> io::Result<Vec<u32>> {
        let (starts, tokens) = self.pass_lanes(lanes, purpose)?;
        for (&(sequence, ids), start) in lanes.iter().zip(starts) {
            self.set_position_of(sequence, start + ids.len());
        }
        Ok(tokens)
    }

    /// One speculative pass over several sequences: each lane is a
    /// sequence's anchor (its last emitted token) followed by its proposals.
    /// Each lane keeps the longest prefix its sequence agrees with; a lane
    /// rejected in part is rolled back from its own snapshot, leaving every
    /// other sequence as the pass left it. Each sequence's position advances
    /// by its `keep`. The state left in each sequence is the one plain steps
    /// over its kept IDs leave.
    pub fn speculate_sequences(
        &mut self,
        lanes: &[(usize, &[u32])],
    ) -> io::Result<Vec<crate::agreement::Accepted>> {
        self.speculate_sequences_limited(lanes, &[usize::MAX; MAX_WIDTH])
    }

    fn speculate_sequences_limited(
        &mut self,
        lanes: &[(usize, &[u32])],
        limits: &[usize; MAX_WIDTH],
    ) -> io::Result<Vec<crate::agreement::Accepted>> {
        let (starts, tokens) = self.pass_lanes_mode(lanes, Pass::Verdict, None, limits)?;
        let mut verdicts = Vec::with_capacity(lanes.len());
        let mut replays = Vec::new();
        let mut column = 0;
        for (&(sequence, ids), &start) in lanes.iter().zip(&starts) {
            let verdict = bounded_verdict(
                ids,
                &tokens[column..column + ids.len()],
                limits[verdicts.len()],
            )?;
            if verdict.keep < ids.len() {
                replays.push((sequence, column, start, verdict.keep));
            }
            verdicts.push(verdict);
            column += ids.len();
        }
        if !replays.is_empty() {
            let spec = self
                .speculation
                .as_ref()
                .ok_or_else(|| io::Error::other("Speculation is not enabled"))?;
            let command = Pending::begin(&self.queue)?;
            {
                let mut encoder = unsafe {
                    MetalEncoder::new(command.encoder.0, &self.pipelines, &self.handles)?
                };
                for &(sequence, column, start, keep) in &replays {
                    spec.scratch.encode_replay_lane(
                        &mut encoder,
                        &self.bindings,
                        sequence,
                        column,
                        start,
                        keep,
                    )?;
                }
            }
            self.poisoned = true;
            command.finish()?;
            self.poisoned = false;
        }
        for ((&(sequence, _), start), verdict) in lanes.iter().zip(starts).zip(&verdicts) {
            self.set_position_of(sequence, start + verdict.keep);
        }
        Ok(verdicts)
    }

    /// A verify transaction inside the grouped generation loop. The
    /// accepted recurrent factors stay pending until the next pass or a drain.
    #[cfg(test)]
    fn speculate_with_journal(
        &mut self,
        lanes: &[(usize, &[u32])],
        journal: &mut Option<Journal>,
    ) -> io::Result<Vec<crate::agreement::Accepted>> {
        self.speculate_with_journal_limited(lanes, journal, &[usize::MAX; MAX_WIDTH])
    }

    fn speculate_with_journal_limited(
        &mut self,
        lanes: &[(usize, &[u32])],
        journal: &mut Option<Journal>,
        limits: &[usize; MAX_WIDTH],
    ) -> io::Result<Vec<crate::agreement::Accepted>> {
        let bank = journal.as_ref().map_or(0, |previous| 1 - previous.bank);
        let (starts, tokens) =
            self.pass_lanes_mode(lanes, Pass::Verdict, Some((bank, journal.as_ref())), limits)?;
        let mut verdicts = Vec::with_capacity(lanes.len());
        let mut kept = Vec::new();
        let mut column = 0;
        for (&(sequence, ids), &start) in lanes.iter().zip(&starts) {
            let verdict = bounded_verdict(
                ids,
                &tokens[column..column + ids.len()],
                limits[verdicts.len()],
            );
            let verdict = match verdict {
                Ok(verdict) => verdict,
                Err(error) => {
                    self.poisoned = true;
                    return Err(error);
                }
            };
            if ids.len() > 1 {
                kept.push(JournalLane {
                    sequence,
                    column,
                    start,
                    keep: verdict.keep,
                });
            }
            verdicts.push(verdict);
            column += ids.len();
        }
        for ((&(sequence, _), start), verdict) in lanes.iter().zip(starts).zip(&verdicts) {
            self.set_position_of(sequence, start + verdict.keep);
        }
        *journal = (!kept.is_empty()).then_some(Journal { bank, lanes: kept });
        Ok(verdicts)
    }

    fn drain_journal(&mut self, journal: &mut Option<Journal>) -> io::Result<()> {
        let Some(pending) = journal.as_ref() else {
            return Ok(());
        };
        // If a drain fails before submission, returning would still abandon
        // live factors. Require reset on any failure until the drain succeeds.
        self.poisoned = true;
        let spec = self
            .speculation
            .as_ref()
            .ok_or_else(|| io::Error::other("Speculation is not enabled"))?;
        let command = Pending::begin(&self.queue)?;
        {
            let mut encoder =
                unsafe { MetalEncoder::new(command.encoder.0, &self.pipelines, &self.handles)? };
            spec.scratch
                .encode_journal_commit(&mut encoder, &self.bindings, pending)?;
        }
        command.finish()?;
        self.poisoned = false;
        *journal = None;
        Ok(())
    }

    /// Encode and run one pass over `lanes` at each sequence's position
    /// without moving it; for an eager verdict or full archive, first snapshot every sequence whose
    /// lane carries proposals and archive the recurrent inputs for a
    /// rollback. Returns each lane's start and the token after each column.
    fn pass_lanes(
        &mut self,
        lanes: &[(usize, &[u32])],
        purpose: Pass,
    ) -> io::Result<(Vec<usize>, Vec<u32>)> {
        self.pass_lanes_mode(lanes, purpose, None, &[usize::MAX; MAX_WIDTH])
    }

    fn pass_lanes_mode(
        &mut self,
        lanes: &[(usize, &[u32])],
        purpose: Pass,
        journal: Option<(usize, Option<&Journal>)>,
        #[cfg_attr(not(feature = "sampling"), allow(unused_variables))] limits: &[usize; MAX_WIDTH],
    ) -> io::Result<(Vec<usize>, Vec<u32>)> {
        if self.poisoned {
            return Err(io::Error::other(
                "Reset the session after a failed Metal submission",
            ));
        }
        if lanes
            .iter()
            .flat_map(|l| l.1)
            .any(|&id| u64::from(id) >= VOCABULARY)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Token outside the supported vocabulary",
            ));
        }
        let n: usize = lanes.iter().map(|l| l.1.len()).sum();
        // Wider passes than one sequence's exist in the matrix units, for the
        // eager rollback.
        let most = if lanes.len() > 1 && journal.is_none() {
            self.joint_width()
        } else {
            MAX_WIDTH
        };
        let matrix = self
            .speculation
            .as_ref()
            .is_some_and(|s| s.scratch.rounds(lanes.iter().map(|l| l.1.len())));
        let width = width_within(n, most, matrix).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Pass wider than the widest instance",
            )
        })?;
        let mut passes = Vec::with_capacity(lanes.len());
        for &(sequence, ids) in lanes {
            let start = self
                .position_of(sequence)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "No such sequence"))?;
            if start + ids.len() > self.capacity() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Decode context capacity exceeded",
                ));
            }
            passes.push(Lane {
                sequence,
                start,
                ids,
            });
        }
        let verify = matches!(purpose, Pass::Archive | Pass::Verdict);
        let cached = match lanes {
            [(_, [a]), (_, [b])] if !verify && journal.is_none() => {
                self.blocked_prefill.as_ref().and_then(|p| {
                    let storage = Slice {
                        buffer: p.slot,
                        byte_offset: 0,
                    };
                    p.first_projection
                        .as_ref()
                        .filter(|_| p.plan.bytes() >= CACHE_BYTES)
                        .map(|cache| cache.plan(storage, [*a, *b]))
                })
            }
            _ => None,
        };
        let spec = self
            .speculation
            .as_ref()
            .ok_or_else(|| io::Error::other("Speculation is not enabled"))?;
        #[cfg(feature = "sampling")]
        let mut filtered = false;
        // The sequences' own work overlaps where no barrier divides it. The
        // forms for a pair, sampling and the deferred rollback were not read for that.
        let concurrent =
            lanes.len() > 1 && (lanes.len() > 2 || verify) && cached.is_none() && journal.is_none();
        #[cfg(feature = "sampling")]
        let concurrent = concurrent && self.sampling().is_none();
        #[cfg(test)]
        let concurrent = concurrent && !spec.scratch.one_by_one;
        let command = Pending::begin_as(&self.queue, concurrent)?;
        {
            let mut encoder =
                unsafe { MetalEncoder::new(command.encoder.0, &self.pipelines, &self.handles)? };
            if let Some((bank, previous)) = journal {
                spec.scratch.encode_transaction_lanes(
                    &mut encoder,
                    &self.bindings,
                    self.dispatch.attention(),
                    &passes,
                    width,
                    bank,
                    previous,
                )?;
            } else {
                let proposals = verify && passes.iter().any(|l| l.ids.len() > 1);
                for lane in passes.iter().filter(|l| proposals && l.ids.len() > 1) {
                    spec.scratch
                        .encode_snapshot_of(&mut encoder, &self.bindings, lane.sequence)?;
                }
                let output = if verify && !proposals {
                    Pass::Full
                } else {
                    purpose
                };
                #[cfg(feature = "sampling")]
                let output = match (self.paired_sampling.as_ref(), lanes, output) {
                    (Some(side), [(_, [_]), (_, [_])], Pass::Tokens)
                        if super::paired_sampling::eligible(self.sampling()) =>
                    {
                        filtered = true;
                        Pass::PairedSample(side.binding)
                    }
                    _ => output,
                };
                spec.scratch.encode_lanes(
                    &mut encoder,
                    &self.bindings,
                    self.dispatch.attention(),
                    &passes,
                    width,
                    output,
                    cached,
                )?;
            }
        }
        self.poisoned = true;
        let completed = command.finish();
        if let Some(pass) = cached {
            let cache = self
                .blocked_prefill
                .as_mut()
                .and_then(|p| p.first_projection.as_deref_mut())
                .unwrap();
            if completed.is_ok() {
                cache.complete(pass);
                if pass.restores() {
                    self.pair_counts.0 += 1;
                } else {
                    self.pair_counts.1 += 1;
                }
            } else {
                *cache = Default::default();
            }
        }
        completed?;
        #[cfg(feature = "sampling")]
        if filtered {
            self.pair_counts.2 += 1;
        }
        // With sampling, each column's token is drawn with its sequence's
        // seed and position from the column's exact top candidates.
        #[cfg(feature = "sampling")]
        if self.sampling().is_some() {
            let tokens = self.sampled_lane_tokens(&passes, limits)?;
            self.poisoned = false;
            return Ok((passes.iter().map(|l| l.start).collect(), tokens));
        }
        let tokens = (0..n)
            .map(|i| {
                let bytes =
                    self.speculation_bytes(self.speculation.as_ref().unwrap().scratch.token(i), 4)?;
                let id = u32::from_le_bytes(bytes.try_into().unwrap());
                if u64::from(id) >= VOCABULARY {
                    return Err(io::Error::other("Metal pass had no valid greedy token"));
                }
                Ok(id)
            })
            .collect::<io::Result<Vec<_>>>()?;
        self.poisoned = false;
        Ok((passes.iter().map(|l| l.start).collect(), tokens))
    }
}

/// One sequence of a joint run.
#[derive(Clone, Debug)]
pub struct Generated {
    /// The prompt's next token first, then every generated token.
    pub output: Vec<u32>,
    /// From the start of the run to this sequence's first token: the prompts
    /// before it included.
    pub first_token: Duration,
    /// From this sequence's first token to its last.
    pub decode: Duration,
    /// From the first joint step to this sequence's last token.
    pub joint: Duration,
}

/// What a joint run did.
#[derive(Clone, Debug, Default)]
pub struct Joint {
    pub sequences: Vec<Generated>,
    /// From the first joint step to the last token of any sequence.
    pub joint: Duration,
    /// Steps by the number of sequences they advanced; index 1 counts plain steps.
    pub steps_by_live: [usize; MAX_WIDTH + 1],
}

/// Greedy generation for several prompts at once, one per sequence of the
/// session (sequence i gets `prompts[i]`). Each prompt goes through the
/// same `greedy` call it would get alone, one after the other. Then every
/// live sequence advances one token per pass until it has `max[i]` tokens
/// or emits `eos`; a single live sequence takes plain steps. Each
/// sequence's output equals its own plain greedy generation alone.
pub fn generate(
    model: &mut NativeModel,
    prompts: &[&[u32]],
    max: &[usize],
    eos: u32,
) -> io::Result<Joint> {
    let count = prompts.len();
    if count == 0
        || count > model.sequences()
        || max.len() != count
        || max.contains(&0)
        || count > MAX_WIDTH
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "One prompt and one token limit per sequence",
        ));
    }
    let started = Instant::now();
    let mut outputs = Vec::with_capacity(count);
    let mut firsts = Vec::with_capacity(count);
    for (s, prompt) in prompts.iter().enumerate() {
        model.select(s)?;
        model.reset()?;
        let mut output = Vec::with_capacity(max[s]);
        output.push(model.greedy(prompt)?);
        outputs.push(output);
        firsts.push((started.elapsed(), Instant::now()));
    }
    let joint_started = Instant::now();
    let done = |s: usize, outputs: &[Vec<u32>]| {
        outputs[s].len() >= max[s]
            || outputs[s]
                .last()
                .is_some_and(|&t| crate::qwen35::ends_generation(t, eos))
    };
    let mut last = vec![None; count];
    let mut steps_by_live = [0; MAX_WIDTH + 1];
    for s in 0..count {
        if done(s, &outputs) {
            last[s] = Some(Instant::now());
        }
    }
    loop {
        let live: Vec<usize> = (0..count).filter(|&s| last[s].is_none()).collect();
        let tokens = match live.as_slice() {
            [] => break,
            &[s] => {
                model.select(s)?;
                vec![model.greedy(&[*outputs[s].last().unwrap()])?]
            }
            _ => {
                let lanes: Vec<(usize, u32)> = live
                    .iter()
                    .map(|&s| (s, *outputs[s].last().unwrap()))
                    .collect();
                model.step_sequences(&lanes)?
            }
        };
        steps_by_live[live.len()] += 1;
        let now = Instant::now();
        for (&s, token) in live.iter().zip(tokens) {
            outputs[s].push(token);
            if done(s, &outputs) {
                last[s] = Some(now);
            }
        }
    }
    let end = last
        .iter()
        .flatten()
        .max()
        .copied()
        .unwrap_or(joint_started);
    let sequences = outputs
        .into_iter()
        .zip(firsts)
        .zip(last)
        .map(|((output, (first_token, first_at)), last)| {
            let last = last.unwrap_or(first_at);
            Generated {
                output,
                first_token,
                decode: last.saturating_duration_since(first_at),
                joint: last.saturating_duration_since(joint_started),
            }
        })
        .collect();
    Ok(Joint {
        sequences,
        joint: end.saturating_duration_since(joint_started),
        steps_by_live,
    })
}

/// The longest draft the head makes.
#[cfg(feature = "mtp")]
const DRAFT_MAX: usize = crate::mtp::MAX_DRAFT;
#[cfg(not(feature = "mtp"))]
const DRAFT_MAX: usize = 0;

/// The MTP head a joint speculative run drafts with, when the build has it.
#[cfg(feature = "mtp")]
pub type Head = super::mtp::MtpHead;
/// Without the `mtp` feature there is no head to draft with.
#[cfg(not(feature = "mtp"))]
pub enum Head {}

/// What a joint speculative run did.
#[derive(Clone, Debug, Default)]
pub struct SpeculativeJoint {
    pub joint: Joint,
    /// Per sequence, (passes, proposals carried, proposals accepted) by source.
    pub lookup: Vec<(usize, usize, usize)>,
    pub head: Vec<(usize, usize, usize)>,
    /// Per sequence, its passes by the rows its lane had (index 1: the anchor alone).
    pub rows: Vec<[usize; MAX_WIDTH + 1]>,
    /// Tokens the head computed for each sequence. Each was offered to the verifier.
    pub drafted: Vec<usize>,
    /// Per sequence at the end, its draft vocabulary's rows and the windows
    /// that drafted over the full vocabulary (`DraftVocab::Context`).
    pub vocab: Vec<(usize, usize)>,
    /// Time to build every sequence's draft vocabulary from its prompt.
    pub vocab_build: Duration,
}

/// Speculative greedy generation for several prompts at once, one per
/// sequence: each prompt through the call it would get alone (with the
/// head, `prefill_with_head`), one after the other; then each pass carries
/// one lane per live sequence, its anchor followed by that sequence's
/// proposals, from its own suffix lookup or, with `head`, its own drafts,
/// chosen as the one-sequence loop chooses them. How many proposals each
/// lane carries is `plan_lanes`, from each sequence's context and
/// acceptance estimate. The planner uses logical availability before the
/// head drafts the selected prefix. Acceptance and rollback are per sequence. A single
/// live sequence with nothing to carry takes a plain step. Each sequence's
/// output equals its own plain greedy generation alone.
pub fn generate_speculative(
    model: &mut NativeModel,
    prompts: &[&[u32]],
    max: &[usize],
    eos: u32,
    mut head: Option<&mut Head>,
) -> io::Result<SpeculativeJoint> {
    let count = prompts.len();
    if count == 0
        || count > model.sequences()
        || max.len() != count
        || max.contains(&0)
        || count > MAX_WIDTH
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "One prompt and one token limit per sequence",
        ));
    }
    let started = Instant::now();
    let mut outputs: Vec<u32> = Vec::with_capacity(count);
    let mut firsts = Vec::with_capacity(count);
    for (s, prompt) in prompts.iter().enumerate() {
        model.select(s)?;
        model.reset()?;
        let first = match head.as_deref_mut() {
            #[cfg(feature = "mtp")]
            Some(h) => {
                h.select(s)?;
                super::mtp::prefill_with_head(model, h, prompt)?
            }
            #[cfg(not(feature = "mtp"))]
            Some(h) => match *h {},
            None => model.consume(prompt, None, false)?,
        };
        outputs.push(first);
        firsts.push((started.elapsed(), Instant::now()));
    }
    speculate_from(model, prompts, &outputs, &firsts, max, eos, head)
}

/// [`generate_speculative`] after the prompts: each sequence `s` has
/// consumed `prompts[s]` (and, with `head`, the head is ready to draft after
/// it), its first token is `firsts[s]`, which was known at `at[s]` (the time
/// from the start of the run, and the instant).
pub fn speculate_from(
    model: &mut NativeModel,
    prompts: &[&[u32]],
    firsts: &[u32],
    at: &[(Duration, Instant)],
    max: &[usize],
    eos: u32,
    head: Option<&mut Head>,
) -> io::Result<SpeculativeJoint> {
    let defer = std::env::var("LWIE_SPEC_RECURRENCE").as_deref() == Ok("deferred");
    let mut journal = None;
    let columns = model.joint_width();
    let result = speculate_from_inner(
        model,
        prompts,
        firsts,
        at,
        max,
        eos,
        head,
        defer,
        &mut journal,
    );
    // A run of two requests narrows it for the passes that stay exact.
    if columns > MAX_WIDTH {
        model.set_joint_columns(columns);
    }
    if !model.poisoned {
        model.drain_journal(&mut journal)?;
    }
    result
}

fn install_limit(proposed: &[u32], remaining: usize, eos: u32) -> usize {
    // An agreeing end symbol is emitted as the verifier's next token so
    // neither the end symbol nor any subsequent proposal is consumed.
    let stop = proposed
        .iter()
        .take(remaining)
        .position(|&id| crate::qwen35::ends_generation(id, eos));
    stop.map_or(remaining, |i| remaining.min(i + 1))
}

fn speculate_from_inner(
    model: &mut NativeModel,
    prompts: &[&[u32]],
    firsts: &[u32],
    at: &[(Duration, Instant)],
    max: &[usize],
    eos: u32,
    mut head: Option<&mut Head>,
    defer: bool,
    journal: &mut Option<Journal>,
) -> io::Result<SpeculativeJoint> {
    use crate::{
        propose::{Proposer, SuffixConfig, SuffixLookup},
        speculate::{
            carry, draft_length, pass_rate, plan_lanes, plan_wide, Acceptance, LaneDraft,
            PAIR_WIDE_FROM,
        },
    };
    let count = prompts.len();
    if count == 0
        || count > model.sequences()
        || max.len() != count
        || firsts.len() != count
        || at.len() != count
        || max.contains(&0)
        || count > MAX_WIDTH
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "One prompt and one token limit per sequence",
        ));
    }
    let mut outputs: Vec<Vec<u32>> = firsts.iter().map(|&first| vec![first]).collect();
    let firsts = at.to_vec();
    let joint_started = Instant::now();
    let mut result = SpeculativeJoint {
        lookup: vec![(0, 0, 0); count],
        head: vec![(0, 0, 0); count],
        rows: vec![[0; MAX_WIDTH + 1]; count],
        drafted: vec![0; count],
        ..Default::default()
    };
    let mut lookups: Vec<SuffixLookup> = prompts
        .iter()
        .zip(&outputs)
        .map(|(prompt, out)| {
            let mut lookup = SuffixLookup::new(SuffixConfig::default());
            lookup.reserve(model.capacity());
            lookup.observe(prompt);
            lookup.observe(out);
            lookup
        })
        .collect();
    let built = Instant::now();
    if let Some(h) = head.as_deref_mut() {
        for s in 0..count {
            head_vocab(model, h, s, prompts[s], None, true)?;
            head_vocab(model, h, s, &outputs[s], None, false)?;
        }
    }
    result.vocab_build = built.elapsed();
    #[cfg(feature = "mtp")]
    let per_draft = head.as_deref_mut().map_or(0.0, |h| {
        let _ = h.select(0);
        h.draft_cost()
    });
    #[cfg(not(feature = "mtp"))]
    let per_draft = 0.0;
    let has_head = head.is_some();
    let (mut from_lookup, mut from_head) = (
        vec![Acceptance::new(); count],
        vec![Acceptance::new(); count],
    );
    let mut guesses: Vec<Vec<u32>> = vec![Vec::with_capacity(64); count];
    #[cfg_attr(not(feature = "mtp"), allow(unused_mut))]
    let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); count];
    let mut use_lookup = vec![true; count];
    // Which proposer sequence `s`'s next lane uses and how many tokens the
    // head drafts for it, as the one-sequence loop decides.
    let choose = |guesses: &[u32],
                  lookup_p: f64,
                  head_p: f64,
                  room: usize,
                  context: usize|
     -> (bool, usize) {
        if !has_head {
            return (true, 0);
        }
        let k = draft_length(DRAFT_MAX.min(MAX_WIDTH - 1), head_p, per_draft, context).min(room);
        let carried = carry(guesses.len(), lookup_p);
        if carried > 0 && pass_rate(carried, lookup_p, 0.0) >= pass_rate(k, head_p, per_draft) {
            (true, 0)
        } else {
            (false, k)
        }
    };
    let done = |s: usize, outputs: &[Vec<u32>]| {
        outputs[s].len() >= max[s]
            || outputs[s]
                .last()
                .is_some_and(|&t| crate::qwen35::ends_generation(t, eos))
    };
    let mut last = vec![None; count];
    for s in 0..count {
        if done(s, &outputs) {
            last[s] = Some(Instant::now());
        }
    }
    let mut passes: Vec<Vec<u32>> = vec![Vec::with_capacity(MAX_WIDTH); count];
    // For a live lane the preceding pass still owns its final rows. Keep
    // their column and count until the head catches up, before reusing them.
    #[cfg(feature = "mtp")]
    let mut previous = [(0, 0); MAX_WIDTH];
    // A prior tag is taken before forming a tail. That same lane slot then
    // holds a completed draft only until the trunk verifier certifies it.
    #[cfg(feature = "mtp")]
    let mut head_anchors = [None::<HeadAnchor>; MAX_WIDTH];
    #[cfg(feature = "mtp")]
    let mut was_plain = false;
    let columns = model.joint_width();
    loop {
        let live: Vec<usize> = (0..count).filter(|&s| last[s].is_none()).collect();
        if live.is_empty() {
            break;
        }
        // The matrix units take a wide pass for little more than a narrow one,
        // so there each lane's offer is all it can draft and the plan weighs
        // what the drafts cost.
        if columns > MAX_WIDTH {
            let sure = |s: usize| from_head[s].0.max(from_lookup[s].0) >= PAIR_WIDE_FROM;
            let exact = live.len() == 2 && !live.iter().any(|&s| sure(s));
            model.set_joint_columns(if exact { MAX_WIDTH } else { columns });
        }
        let matrix = live.len() > 1 && model.joint_width() > MAX_WIDTH;
        #[cfg(feature = "mtp")]
        let (round, per_grouped) = head.as_deref().map_or((0.0, 0.0), Head::group_draft_costs);
        #[cfg(not(feature = "mtp"))]
        let (round, per_grouped) = (0.0, per_draft);
        // The joint policy only reads lengths and acceptance estimates.
        // Plan the full offers before generating the chosen prefix.
        let mut intended = [0; MAX_WIDTH];
        let lanes: Vec<LaneDraft> = live
            .iter()
            .map(|&s| {
                let position = model.position_of(s).unwrap();
                let space = model.capacity().saturating_sub(position + 1);
                let room = space.min(max[s] - outputs[s].len());
                guesses[s].clear();
                lookups[s].propose(MAX_WIDTH - 1, &mut guesses[s]);
                (use_lookup[s], intended[s]) = choose(
                    &guesses[s],
                    from_lookup[s].0,
                    from_head[s].0,
                    room,
                    position,
                );
                if matrix && !use_lookup[s] {
                    intended[s] = DRAFT_MAX.min(MAX_WIDTH - 1).min(room);
                }
                let (available, p) = if use_lookup[s] {
                    (guesses[s].len(), from_lookup[s].0)
                } else {
                    (intended[s], from_head[s].0)
                };
                LaneDraft {
                    context: position,
                    available: available.min(space),
                    p,
                    per_proposal: if matrix && !use_lookup[s] {
                        per_grouped
                    } else {
                        0.0
                    },
                }
            })
            .collect();
        let plan = if matrix {
            plan_wide(
                &lanes,
                if defer {
                    MAX_WIDTH
                } else {
                    model.joint_width()
                },
                round,
            )
        } else {
            plan_lanes(&lanes)
        };
        #[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
        let plan = paired_catch_up_check::plan(
            &live,
            &lanes,
            &mut use_lookup,
            &guesses,
            plan,
            &outputs,
            max,
        );
        if let Some(h) = head.as_deref_mut() {
            #[cfg(feature = "mtp")]
            {
                let mut tails = Vec::with_capacity(live.len());
                for ((&s, &carried), lane) in live.iter().zip(&plan).zip(&lanes) {
                    drafts[s].clear();
                    let (column, keep) = previous[s];
                    let depth = if use_lookup[s] { 0 } else { carried };
                    let previous_anchor = head_anchors[s].take();
                    if keep > 0 || depth > 0 {
                        let start = lane.context - keep;
                        let kept = &passes[s][..keep];
                        let reuse_anchor = previous_anchor.is_some_and(|tag| {
                            tag.matches(s, h.joint_cache_origin(s), start, kept)
                        });
                        #[cfg(test)]
                        let reuse_anchor = if !was_plain && !kept.is_empty() {
                            super::mtp::anchor_audit::record(s, start, kept.len(), reuse_anchor)
                        } else {
                            reuse_anchor
                        };
                        tails.push(HeadTail {
                            lane: s,
                            start,
                            column,
                            kept,
                            anchor: *outputs[s].last().unwrap(),
                            depth,
                            reuse_anchor,
                        });
                    }
                }
                if was_plain {
                    // A plain step's hidden row is in decode scratch, outside the pass planes.
                    debug_assert_eq!(tails.len(), 1);
                    let tail = &tails[0];
                    debug_assert!(!tail.reuse_anchor);
                    h.select(tail.lane)?;
                    let ids =
                        h.plain_tail(model, tail.start, tail.kept[0], tail.anchor, tail.depth)?;
                    head_anchors[tail.lane] = tail.completed_anchor(h, &ids);
                    result.drafted[tail.lane] += ids.len();
                    drafts[tail.lane] = ids;
                } else {
                    for (s, ids) in head_tails(model, h, &tails, &mut head_anchors)? {
                        result.drafted[s] += ids.len();
                        drafts[s] = ids;
                    }
                }
            }
            #[cfg(not(feature = "mtp"))]
            match *h {}
        }
        let mut limits = [usize::MAX; MAX_WIDTH];
        for (i, (&s, &carried)) in live.iter().zip(&plan).enumerate() {
            let (proposals, estimate) = if use_lookup[s] {
                (&guesses[s], &mut from_lookup[s])
            } else {
                (&drafts[s], &mut from_head[s])
            };
            // The feedback uses logical availability, even if a zero-width
            // offer let the head skip its whole chain.
            if carried == 0 && (!proposals.is_empty() || intended[s] > 0) {
                estimate.idle();
            }
            let proposed = &proposals[..carried];
            limits[i] = install_limit(proposed, max[s] - outputs[s].len(), eos);
            passes[s].clear();
            passes[s].push(*outputs[s].last().unwrap());
            passes[s].extend_from_slice(proposed);
        }
        let plain = live.len() == 1 && plan[0] == 0;
        let verdicts = if plain {
            model.drain_journal(journal)?;
            model.select(live[0])?;
            let next = model.greedy(&passes[live[0]])?;
            vec![crate::agreement::Accepted { keep: 1, next }]
        } else {
            let lanes: Vec<(usize, &[u32])> = live.iter().map(|&s| (s, &passes[s][..])).collect();
            if defer {
                model.speculate_with_journal_limited(&lanes, journal, &limits)?
            } else {
                model.speculate_sequences_limited(&lanes, &limits)?
            }
        };
        #[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
        paired_catch_up_check::verdicts(&live, &plan, &use_lookup, &verdicts);
        let now = Instant::now();
        for (i, ((&s, &carried), verdict)) in live.iter().zip(&plan).zip(&verdicts).enumerate() {
            let judged = carried.min(limits[i]);
            let keep = verdict.keep;
            result.rows[s][carried + 1] += 1;
            if judged > 0 {
                let (estimate, source) = if use_lookup[s] {
                    (&mut from_lookup[s], &mut result.lookup[s])
                } else {
                    (&mut from_head[s], &mut result.head[s])
                };
                // The head's acceptance changes slowly, and chance hits would ask for drafts that don't repay.
                if columns > MAX_WIDTH && !use_lookup[s] {
                    estimate.judge_steady(judged, keep - 1);
                } else {
                    estimate.judge(judged, keep - 1);
                }
                source.0 += 1;
                source.1 += carried;
                source.2 += keep - 1;
                if use_lookup[s] {
                    lookups[s].feedback(judged, keep - 1);
                }
            }
            let mut emitted = passes[s][1..keep].to_vec();
            emitted.push(verdict.next);
            #[cfg(feature = "sampling")]
            if model.sampling().is_some()
                && (outputs[s].len() + keep == max[s]
                    || crate::qwen35::ends_generation(verdict.next, eos))
            {
                model.finish_sampled_sequence(s);
            }
            if let Some(h) = head.as_deref_mut() {
                let judged = (judged > 0 && !use_lookup[s]).then_some((judged, keep, verdict.next));
                head_vocab(model, h, s, &emitted, judged, false)?;
            }
            if !use_lookup[s] && !guesses[s].is_empty() {
                let seen = guesses[s].len().min(emitted.len());
                let hits = guesses[s]
                    .iter()
                    .zip(&emitted)
                    .take_while(|(g, e)| g == e)
                    .count();
                from_lookup[s].judge(seen, hits);
            }
            lookups[s].observe(&emitted);
            debug_assert!(outputs[s].len() + emitted.len() <= max[s]);
            outputs[s].extend(emitted);
            if done(s, &outputs) {
                last[s] = Some(now);
            }
        }
        result.joint.steps_by_live[live.len()] += 1;
        #[cfg(feature = "mtp")]
        {
            was_plain = plain;
            let mut column = 0;
            for (&s, verdict) in live.iter().zip(&verdicts) {
                previous[s] = (column, verdict.keep);
                column += passes[s].len();
                head_anchors[s] = head_anchors[s].take().filter(|draft| {
                    draft.confirmed(
                        s,
                        use_lookup[s],
                        model.position_of(s),
                        verdict.keep,
                        &passes[s],
                    )
                });
            }
        }
    }
    let end = last
        .iter()
        .flatten()
        .max()
        .copied()
        .unwrap_or(joint_started);
    result.joint.sequences = outputs
        .into_iter()
        .zip(firsts)
        .zip(last)
        .map(|((output, (first_token, first_at)), last)| {
            let last = last.unwrap_or(first_at);
            Generated {
                output,
                first_token,
                decode: last.saturating_duration_since(first_at),
                joint: last.saturating_duration_since(joint_started),
            }
        })
        .collect();
    result.joint.joint = end.saturating_duration_since(joint_started);
    #[cfg(feature = "mtp")]
    if let Some(h) = head.as_deref_mut() {
        for s in 0..count {
            h.select(s)?;
            result.vocab.push(h.vocab_state());
        }
    }
    Ok(result)
}

/// The draft vocabulary of sequence `s`: with `judged` (carried, keep,
/// next) the verdict on its head's drafts first, then the IDs it consumed
/// or emitted; with `start`, a new vocabulary from `ids`.
#[cfg(feature = "mtp")]
fn head_vocab(
    model: &mut NativeModel,
    head: &mut Head,
    s: usize,
    ids: &[u32],
    judged: Option<(usize, usize, u32)>,
    start: bool,
) -> io::Result<()> {
    head.select(s)?;
    if let Some((carried, keep, next)) = judged {
        head.judge_vocab(carried, keep, next);
    }
    if start {
        head.start_vocab(model, ids)
    } else {
        head.observe_vocab(model, ids)
    }
}

#[cfg(not(feature = "mtp"))]
fn head_vocab(
    _: &mut NativeModel,
    head: &mut Head,
    _: usize,
    _: &[u32],
    _: Option<(usize, usize, u32)>,
    _: bool,
) -> io::Result<()> {
    match *head {}
}

/// A completed FP16 draft from this invocation, consumed by the next tail of
/// the same lane. Its predecessor is the head's pending row at the end of the
/// producing tail. The intervening trunk verifier and vocabulary feedback do
/// not write that row or the head cache. A new invocation starts without tags.
#[cfg(feature = "mtp")]
#[derive(Clone, Copy)]
struct HeadAnchor {
    lane: u8,
    origin: usize,
    position: usize,
    token: u32,
}

#[cfg(feature = "mtp")]
impl HeadAnchor {
    fn confirmed(
        self,
        lane: usize,
        lookup: bool,
        position: Option<usize>,
        keep: usize,
        pass: &[u32],
    ) -> bool {
        !lookup
            && usize::from(self.lane) == lane
            && keep > 0
            && pass.first() == Some(&self.token)
            && position.is_some()
            && position == self.position.checked_add(keep)
    }

    fn matches(self, lane: usize, origin: Option<usize>, position: usize, kept: &[u32]) -> bool {
        usize::from(self.lane) == lane
            && origin == Some(self.origin)
            && self.position == position
            && position >= self.origin
            && kept.first() == Some(&self.token)
    }
}

#[cfg(feature = "mtp")]
struct HeadTail<'a> {
    lane: usize,
    start: usize,
    column: usize,
    kept: &'a [u32],
    anchor: u32,
    depth: usize,
    reuse_anchor: bool,
}

#[cfg(feature = "mtp")]
impl HeadTail<'_> {
    // Only call after successful submission and reading this lane's draft IDs.
    fn completed_anchor(&self, head: &Head, drafts: &[u32]) -> Option<HeadAnchor> {
        debug_assert_eq!(head.selected(), self.lane);
        if !crate::attention_inputs::KV_FP16_ENABLED
            || drafts.is_empty()
            || drafts.len() != self.depth
        {
            return None;
        }
        Some(HeadAnchor {
            lane: u8::try_from(self.lane).ok()?,
            origin: head.joint_cache_origin(self.lane)?,
            position: self.start + self.kept.len(),
            token: self.anchor,
        })
    }
}

#[cfg(all(feature = "mtp", feature = "kv-fp16"))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PairedCatchUp {
    OneRow,
    TwoRows,
}

#[cfg(all(feature = "mtp", feature = "kv-fp16"))]
fn paired_catch_up(sequences: usize, tails: &[HeadTail<'_>]) -> Option<PairedCatchUp> {
    if sequences != 2 || !crate::attention_inputs::KV_FP16_ENABLED {
        return None;
    }
    let [a, b] = tails else {
        return None;
    };
    if !matches!((a.lane, b.lane), (0, 1) | (1, 0)) || !a.reuse_anchor || !b.reuse_anchor {
        return None;
    }
    match (a.kept.len(), b.kept.len()) {
        (2, 2) => Some(PairedCatchUp::OneRow),
        (3, 3) => Some(PairedCatchUp::TwoRows),
        _ => None,
    }
}

#[cfg(all(feature = "mtp", feature = "kv-fp16"))]
impl HeadTail<'_> {
    fn catch_up<const N: usize>(
        &self,
        spec: &crate::speculate::Scratch,
    ) -> super::mtp::CatchUpLane<N> {
        debug_assert_eq!(self.kept.len(), N + 1);
        super::mtp::CatchUpLane {
            sequence: self.lane,
            position: self.start + 1,
            tokens: std::array::from_fn(|i| self.kept[i + 1]),
            preceding: std::array::from_fn(|i| spec.final_row(self.column + i)),
            next_pending: spec.final_row(self.column + N),
        }
    }
}

/// Catch the selected lanes up from real trunk rows and draft in one command.
#[cfg(feature = "mtp")]
fn head_tails(
    model: &mut NativeModel,
    head: &mut Head,
    tails: &[HeadTail<'_>],
    completed: &mut [Option<HeadAnchor>; MAX_WIDTH],
) -> io::Result<Vec<(usize, Vec<u32>)>> {
    if tails.is_empty() {
        return Ok(Vec::new());
    }
    let prepared = head.uses_prepared_vocab(model);
    #[cfg(feature = "kv-fp16")]
    let paired_catch_up = paired_catch_up(model.sequences(), tails);
    #[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
    let paired_catch_up =
        paired_catch_up.filter(|&route| paired_catch_up_check::allows_batch(route));
    #[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
    paired_catch_up_check::before(head, tails, paired_catch_up)?;
    let settles = head.begin_drafts(
        model,
        tails.iter().filter(|t| t.depth > 0).map(|t| t.anchor),
    );
    let handles = head.table(model);
    let base = model.handles.len();
    let command = Pending::begin(&model.queue)?;
    let encoded = (|| -> io::Result<()> {
        let mut e = unsafe { MetalEncoder::new(command.encoder.0, &model.pipelines, &handles)? };
        let spec = &model
            .speculation
            .as_ref()
            .ok_or_else(|| io::Error::other("Speculation is not enabled"))?
            .scratch;
        let shared = match tails {
            [a, b] if crate::attention_inputs::KV_FP16_ENABLED && a.depth > 0 && b.depth > 0 => {
                Some([a, b].map(|tail| super::mtp::DraftLane {
                    sequence: tail.lane,
                    position: tail.start + tail.kept.len(),
                    anchor: tail.anchor,
                    length: tail.depth,
                }))
            }
            _ => None,
        };
        // Sessions of wide passes share every read of the head's weights.
        let grouped = crate::attention_inputs::KV_FP16_ENABLED
            && tails.len() > 1
            && spec.joint_width() > MAX_WIDTH;
        // A pair that kept the same one or two rows has a shorter way.
        #[cfg(feature = "kv-fp16")]
        let grouped = grouped && paired_catch_up.is_none();
        #[cfg(feature = "kv-fp16")]
        if grouped {
            let group: Vec<_> = tails
                .iter()
                .map(|t| super::mtp::GroupTail {
                    sequence: t.lane,
                    start: t.start,
                    column: t.column,
                    kept: t.kept,
                    anchor: t.anchor,
                    depth: t.depth,
                    reuse_anchor: t.reuse_anchor,
                })
                .collect();
            head.encode_group_tails(
                &mut e,
                &model.bindings,
                base,
                spec,
                &group,
                spec.matrix,
                prepared,
            )?;
        }
        #[cfg(feature = "kv-fp16")]
        if let Some(route) = paired_catch_up {
            let [a, b] = tails else {
                unreachable!("checked paired catch-up tails")
            };
            match route {
                PairedCatchUp::OneRow => {
                    let lanes = [a, b].map(|tail| tail.catch_up::<1>(spec));
                    head.encode_paired_catch_up(&mut e, &model.bindings, base, spec, lanes)?;
                }
                PairedCatchUp::TwoRows => {
                    let lanes = [a, b].map(|tail| tail.catch_up::<2>(spec));
                    head.encode_paired_catch_up(&mut e, &model.bindings, base, spec, lanes)?;
                }
            }
        }
        for tail in tails.iter().filter(|_| !grouped) {
            let draft = if shared.is_some() { 0 } else { tail.depth };
            #[cfg(feature = "kv-fp16")]
            if paired_catch_up.is_some() {
                if draft != 0 {
                    head.select(tail.lane)?;
                    head.encode_draft_from(
                        &mut e,
                        &model.bindings,
                        base,
                        super::mtp::Token::Host(tail.anchor),
                        head.pending(base),
                        tail.start + tail.kept.len(),
                        0,
                        draft,
                        0,
                        prepared,
                    )?;
                }
                continue;
            }
            head.select(tail.lane)?;
            head.encode_lane_tail(
                &mut e,
                &model.bindings,
                base,
                spec,
                tail.start,
                tail.column,
                tail.kept,
                tail.anchor,
                draft,
                tail.reuse_anchor,
                prepared,
            )?;
        }
        if let Some(lanes) = shared {
            head.encode_paired_drafts(&mut e, &model.bindings, base, spec, lanes, prepared)?;
        }
        Ok(())
    })();
    head.settles = false;
    encoded?;
    model.poisoned = true;
    command.finish()?;
    model.poisoned = false;
    let mut drafts = Vec::new();
    for tail in tails {
        if tail.depth == 0 {
            continue;
        }
        head.select(tail.lane)?;
        let ids = head.settle_drafts(model, tail.start + tail.kept.len(), tail.depth, settles)?;
        completed[tail.lane] = tail.completed_anchor(head, &ids);
        drafts.push((tail.lane, ids));
    }
    #[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
    paired_catch_up_check::after(head, tails, &drafts)?;
    Ok(drafts)
}

#[cfg(test)]
#[path = "sequences_check.rs"]
mod sequences_check;

#[cfg(test)]
#[path = "sequences_speculate_check.rs"]
mod sequences_speculate_check;

#[cfg(test)]
mod journal_checks {
    use super::*;
    use crate::decode_workspace::Persistent;
    use std::{fs::File, io::BufReader};

    fn prompt(model: &mut NativeModel, ids: &[Vec<u32>; 2]) -> Vec<u32> {
        (0..ids.len())
            .map(|s| {
                model.select(s).unwrap();
                model.reset().unwrap();
                model.greedy(&ids[s]).unwrap()
            })
            .collect()
    }

    fn recurrent(model: &mut NativeModel) -> Vec<Vec<u8>> {
        let ranges: Vec<_> = (0..2)
            .flat_map(|s| model.bindings.workspace.persistent_of(s).unwrap().to_vec())
            .filter_map(|p| match p {
                Persistent::Recurrent { history, state } => Some([state, history]),
                Persistent::Attention { .. } => None,
            })
            .flatten()
            .collect();
        ranges
            .into_iter()
            .map(|r| {
                super::super::buffer_bytes(&mut model.buffers, r.start, r.byte_len)
                    .unwrap()
                    .to_vec()
            })
            .collect()
    }

    #[test]
    #[ignore = "loads the 9B model and requires exclusive GPU access"]
    fn deferred_grouped_recurrence_matches_forced_keeps_and_a_plain_drain() {
        let path = std::env::var_os("LWIE_TEST_GGUF").expect("point at OmniCoder Q8_0");
        let file = File::open(path).unwrap();
        let size = file.metadata().unwrap().len();
        let mut reader = BufReader::new(file);
        let tokenizer =
            crate::bpe::ByteBpe::from_gguf(crate::gguf::read_tokenizer(&mut reader, size).unwrap())
                .unwrap();
        let ids = [
            crate::text::encode(&tokenizer, "def lower(text):\n    return text.").unwrap(),
            crate::text::encode(
                &tokenizer,
                "The original source reports the following results:",
            )
            .unwrap(),
        ];
        let mut model = NativeModel::load_sequences(reader, size, 256, 2).unwrap();
        model.enable_speculation().unwrap();
        // The passes of this check have to keep the bits of plain steps.
        model.set_matrix_products(false).unwrap();
        let first = prompt(&mut model, &ids);
        let mut gold = [Vec::new(), Vec::new()];
        for (s, tokens) in gold.iter_mut().enumerate() {
            model.select(s).unwrap();
            tokens.push(first[s]);
            for _ in 0..20 {
                tokens.push(model.greedy(&[*tokens.last().unwrap()]).unwrap());
            }
        }

        let mut cursor = [0; 2];
        assert_eq!(prompt(&mut model, &ids), first);
        let mut journal = None;
        for schedule in [
            &[(0, 4, 2), (1, 4, 4)][..],
            &[(1, 3, 1), (0, 5, 5)],
            &[(0, 1, 1), (1, 2, 1)],
            &[(1, 5, 3)],
        ] {
            let proposals: Vec<Vec<u32>> = schedule
                .iter()
                .map(|&(s, width, keep)| {
                    let mut lane = gold[s][cursor[s]..cursor[s] + width].to_vec();
                    if keep < width {
                        lane[keep] = (lane[keep] + 1) % VOCABULARY as u32;
                    }
                    lane
                })
                .collect();
            let lanes: Vec<_> = schedule
                .iter()
                .zip(&proposals)
                .map(|(&(s, _, _), ids)| (s, &ids[..]))
                .collect();
            let verdicts = model.speculate_with_journal(&lanes, &mut journal).unwrap();
            for (&(s, _, keep), v) in schedule.iter().zip(verdicts) {
                cursor[s] += keep;
                assert_eq!((v.keep, v.next), (keep, gold[s][cursor[s]]));
                assert_eq!(model.position_of(s), Some(ids[s].len() + cursor[s]));
            }
        }
        let invalid = [VOCABULARY as u32];
        assert_eq!(
            model
                .speculate_with_journal(&[(1, &invalid)], &mut journal)
                .unwrap_err()
                .kind(),
            io::ErrorKind::InvalidInput,
        );
        assert!(journal.is_some());
        assert!(!model.poisoned);
        assert_eq!(model.position_of(1), Some(ids[1].len() + cursor[1]));
        model.drain_journal(&mut journal).unwrap();
        assert!(journal.is_none());
        model.select(1).unwrap();
        assert_eq!(
            model.greedy(&[gold[1][cursor[1]]]).unwrap(),
            gold[1][cursor[1] + 1]
        );
        cursor[1] += 1;
        let actual = recurrent(&mut model);

        assert_eq!(prompt(&mut model, &ids), first);
        for (s, count) in cursor.into_iter().enumerate() {
            model.select(s).unwrap();
            for i in 0..count {
                assert_eq!(model.greedy(&[gold[s][i]]).unwrap(), gold[s][i + 1]);
            }
        }
        let expected = recurrent(&mut model);
        assert!(actual.iter().zip(&expected).all(|(a, b)| a == b));
    }
}

#[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
#[path = "paired_anchor_check.rs"]
mod paired_anchor_check;

#[cfg(all(test, feature = "mtp", feature = "prefill-fp16", feature = "kv-fp16"))]
#[path = "paired_catch_up_check.rs"]
mod paired_catch_up_check;

#[cfg(all(
    test,
    feature = "sampling",
    feature = "mtp",
    feature = "prefill-fp16",
    feature = "kv-fp16"
))]
#[path = "d52_check.rs"]
mod d52_check;
