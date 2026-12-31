//! Sampling in the resident session: a child of `native_model`, so that it
//! reads the session's buffers. With sampling set, every selection the
//! session encodes (the decode step's and each position of a speculative
//! pass) leaves exact top candidates instead of one ID, and the session
//! draws the token at absolute position `p` from them with the IDs before
//! `p` and the uniform number of `p` (see [`crate::sample`]).
//!
//! With several sequences, each keeps its own history and sequence `s`
//! draws with seed `seed + s`, so it returns the IDs it returns alone
//! with that seed.
//!
//! The decode step first selects with `Params::first_seeds` seeds (four,
//! the cost of greedy selection). When the chain is settled by what that
//! selection knows ([`sample::partial_survivors`]), the token is drawn from
//! it; otherwise a second command buffer selects again from the same
//! high-plane scores with every candidate the chain needs.
use std::io;

use super::{buffer_bytes, MetalEncoder, NativeModel, Pending};
use crate::{
    metal::Slice,
    qwen35::VOCABULARY,
    sample::{self, Candidate, Params, Rule, MAX_CANDIDATES},
    vocab_prune::{encode_top_all, encode_top_refine, read_top, TOP_BYTES, TOP_OFFSET},
};

#[derive(Default)]
pub(super) struct State {
    params: Option<Params>,
    /// By sequence, every ID consumed or being consumed, prompt included:
    /// the penalties' window. Kept whether sampling is set or not.
    histories: Vec<Vec<u32>>,
    /// The rule of the reply, and the IDs before it.
    rule: Option<(Box<dyn Rule>, usize)>,
    pub(super) counts: Counts,
}

/// How the decode steps' selections went.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    /// Decode steps sampled.
    pub steps: usize,
    /// Of those, settled by the first selection.
    pub settled: usize,
    /// Second selections with every candidate.
    pub refined: usize,
    /// Selections that read the score of every token, because a rule left too few candidates.
    pub whole: usize,
    /// Selections whose list overflowed and were read from the full scores.
    pub overflows: usize,
}

impl NativeModel {
    /// Sample every following token with `params`, or go back to the
    /// highest score with `None`. The history of IDs is kept.
    pub fn set_sampling(&mut self, params: Option<Params>) -> io::Result<()> {
        if let Some(p) = &params {
            p.validate()?;
            if self.bindings.vocab_prune.is_none() {
                return Err(io::Error::new(io::ErrorKind::Unsupported, "Sampling needs the vocab-prune selection"));
            }
        }
        self.dispatch.set_top(params.map(|p| p.first_seeds()));
        #[cfg(feature = "speculative")]
        if let Some(spec) = self.speculation.as_mut() { spec.scratch.top = params.map(|p| p.candidates()); }
        self.sampling.params = params;
        self.sampling.rule = None;
        self.sampling.counts = Counts::default();
        #[cfg(feature = "sequences")]
        if self.sequences() == 2 { self.prepare_paired_sampling(); }
        Ok(())
    }

    /// Keep the reply that starts after `before` IDs to `rule`, until the next
    /// [`Self::set_sampling`]. Sampling has to be set, with temperature 0 for
    /// the highest admitted score. It serves the selected sequence.
    pub fn set_rule(&mut self, rule: Box<dyn Rule>, before: usize) -> io::Result<()> {
        if self.sampling.params.is_none() {
            return Err(io::Error::other("A rule needs the sampler"));
        }
        self.sampling.rule = Some((rule, before));
        Ok(())
    }

    /// What the rule admits at `position`, or `None` where any token can come.
    fn admitted(&mut self, position: usize) -> io::Result<Option<Vec<u32>>> {
        let s = self.bindings.workspace.selected();
        let State {
            rule, histories, ..
        } = &mut self.sampling;
        let Some((rule, before)) = rule else {
            return Ok(None);
        };
        let reply = histories
            .get(s)
            .and_then(|h| h.get(*before..position))
            .ok_or_else(|| io::Error::other("Sampling history out of step"))?;
        rule.admitted(reply)
    }

    /// The sampling parameters in force.
    pub fn sampling(&self) -> Option<Params> { self.sampling.params }

    /// How the decode steps' selections went since sampling was set.
    pub fn sampling_counts(&self) -> Counts { self.sampling.counts }

    /// The candidate count a pass's selections return.
    pub(super) fn sampling_top(&self) -> Option<usize> { self.sampling.params.map(|p| p.candidates()) }

    /// Record that `ids` are consumed from the current position on. The
    /// history past the position (rejected proposals of an earlier pass) is
    /// dropped first, so it always equals the IDs the session holds.
    pub(super) fn stage(&mut self, ids: &[u32]) {
        let (s, position) = (self.bindings.workspace.selected(), self.position);
        self.stage_sequence(s, position, ids);
    }

    fn stage_sequence(&mut self, s: usize, position: usize, ids: &[u32]) {
        let histories = &mut self.sampling.histories;
        if histories.len() <= s { histories.resize(s + 1, Vec::new()); }
        histories[s].truncate(position);
        histories[s].extend_from_slice(ids);
    }

    /// The parameters of the selected sequence: its seed is the set seed
    /// plus its index.
    fn params(&self) -> io::Result<Params> { self.params_of(self.bindings.workspace.selected()) }

    fn params_of(&self, s: usize) -> io::Result<Params> {
        let p = self.sampling.params.ok_or_else(|| io::Error::other("Sampling is not set"))?;
        Ok(Params { seed: p.seed.wrapping_add(s as u64), ..p })
    }

    fn history(&self, position: usize) -> io::Result<&[u32]> { self.history_of(self.bindings.workspace.selected(), position) }

    fn history_of(&self, s: usize, position: usize) -> io::Result<&[u32]> {
        self.sampling.histories.get(s).and_then(|h| h.get(..position))
            .ok_or_else(|| io::Error::other("Sampling history out of step"))
    }

    fn valid(id: Option<u32>) -> io::Result<u32> {
        id.filter(|&id| u64::from(id) < VOCABULARY).ok_or_else(|| io::Error::other("The selection returned no valid candidate"))
    }

    /// The best `k` candidates of a completed top area and its cutoff, or
    /// the best `k` of the full scores when its list overflowed.
    fn candidates(&mut self, area: Slice, scores: Slice, speculative: bool, k: usize)
        -> io::Result<(Vec<Candidate>, f32)>
    {
        let read = |model: &mut Self, at: Slice, len: usize| -> io::Result<Vec<u8>> {
            #[cfg(feature = "speculative")]
            if speculative { return model.speculation_bytes(at, len).map(<[u8]>::to_vec); }
            let _ = speculative;
            buffer_bytes(&mut model.buffers, at, len).map(|b| b.to_vec())
        };
        if let Some(top) = read_top(&read(self, area, TOP_BYTES)?, k) { return Ok(top); }
        self.sampling.counts.overflows += 1;
        let mut all = self.listed(scores, speculative)?;
        all.truncate(k);
        Ok((all, f32::NEG_INFINITY))
    }

    fn decode_area(&self) -> io::Result<(Slice, Slice)> {
        let arena = self.bindings.vocab_prune.ok_or_else(|| io::Error::other("Sampling needs vocab-prune"))?;
        Ok((Slice { byte_offset: arena.byte_offset + TOP_OFFSET, ..arena }, self.bindings.workspace.output().logits))
    }

    /// Select again after a completed decode step with every candidate.
    fn refine(&mut self) -> io::Result<()> {
        let k = self.params()?.candidates();
        self.refine_to(k)
    }

    fn refine_to(&mut self, k: usize) -> io::Result<()> {
        let arena = self.bindings.vocab_prune.ok_or_else(|| io::Error::other("Sampling needs vocab-prune"))?;
        let command = Pending::begin(&self.queue)?;
        {
            let mut e = unsafe { MetalEncoder::new(command.encoder.0, &self.pipelines, &self.handles)? };
            encode_top_refine(&mut e, self.bindings.output, &self.bindings.workspace.output(), arena, k)?;
        }
        command.finish()
    }

    /// The exact raw score of every token, by ID, after a completed prompt or
    /// plain step: what the rule, the penalties and the sampler start from. It
    /// takes one more command and no device memory, and the steps after it
    /// select as they do without it. [`Counts`] does not count it.
    pub fn scores(&mut self) -> io::Result<Vec<f32>> {
        if self.poisoned || self.position == 0 {
            return Err(io::Error::other("Complete a prompt or a step before reading its scores"));
        }
        self.poisoned = true;
        let scores = self.score_every_token()?;
        let bytes = buffer_bytes(&mut self.buffers, scores, VOCABULARY as usize * 4)?;
        let row = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        self.poisoned = false;
        Ok(row)
    }

    /// The exact score of every token after a completed decode step.
    pub(super) fn every_score(&mut self) -> io::Result<Vec<Candidate>> {
        let scores = self.score_every_token()?;
        self.sampling.counts.whole += 1;
        self.listed(scores, false)
    }

    /// Score every token of a completed decode step on the device. Returns
    /// where the full score vector is.
    fn score_every_token(&mut self) -> io::Result<Slice> {
        let (area, scores) = self.decode_area()?;
        // A cutoff below every bound prunes nothing. The count starts again.
        let header = buffer_bytes(&mut self.buffers, area, 8)?;
        header[..4].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        header[4..].fill(0);
        let arena = Slice {
            byte_offset: area.byte_offset - TOP_OFFSET,
            ..area
        };
        let command = Pending::begin(&self.queue)?;
        {
            let mut e =
                unsafe { MetalEncoder::new(command.encoder.0, &self.pipelines, &self.handles)? };
            encode_top_all(
                &mut e,
                self.bindings.output,
                &self.bindings.workspace.output(),
                arena,
            )?;
        }
        command.finish()?;
        Ok(scores)
    }

    /// The tokens of a full score vector, in the sampler's order.
    fn listed(&mut self, scores: Slice, speculative: bool) -> io::Result<Vec<Candidate>> {
        let len = VOCABULARY as usize * 4;
        #[cfg(feature = "speculative")]
        let bytes = if speculative {
            self.speculation_bytes(scores, len)?
        } else {
            buffer_bytes(&mut self.buffers, scores, len)?
        };
        #[cfg(not(feature = "speculative"))]
        let bytes = {
            let _ = speculative;
            buffer_bytes(&mut self.buffers, scores, len)?
        };
        let all = bytes
            .chunks_exact(4)
            .enumerate()
            .map(|(i, b)| (i as u32, f32::from_le_bytes(b.try_into().unwrap())))
            .collect();
        Ok(sample::top(all, usize::MAX))
    }

    /// The token at `end` of a completed decode step where only `admitted` can come.
    fn admitted_token(
        &mut self,
        params: &Params,
        admitted: &[u32],
        end: usize,
    ) -> io::Result<Option<u32>> {
        let (area, scores) = self.decode_area()?;
        for last in [false, true] {
            if last {
                self.sampling.counts.refined += 1;
                self.refine_to(MAX_CANDIDATES)?;
            }
            let (known, below) = self.candidates(area, scores, false, usize::MAX)?;
            // The list overflowed, and the scores behind it leave out the pruned tokens.
            if below == f32::NEG_INFINITY { break; }
            if let Some(id) = sample::choose_admitted(
                params,
                &known,
                Some(below),
                admitted,
                self.history(end)?,
                end as u64,
            ) {
                self.sampling.counts.settled += usize::from(!last);
                return Ok(Some(id));
            }
        }
        let all = self.every_score()?;
        Ok(sample::choose_admitted(
            params,
            &all,
            None,
            admitted,
            self.history(end)?,
            end as u64,
        ))
    }

    /// `read_selected_token` with sampling: the token at `end`.
    pub(super) fn read_sampled_token(&mut self, end: usize) -> io::Result<u32> {
        let params = self.params()?;
        self.sampling.counts.steps += 1;
        if let Some(admitted) = self.admitted(end)? {
            let id = Self::valid(self.admitted_token(&params, &admitted, end)?)?;
            self.position = end;
            self.poisoned = false;
            return Ok(id);
        }
        let (area, scores) = self.decode_area()?;
        let (known, below) = self.candidates(area, scores, false, usize::MAX)?;
        let id = match sample::partial_survivors(&params, &known, below) {
            Some(cur) => {
                self.sampling.counts.settled += 1;
                sample::draw(&params, &cur, end as u64)
            }
            _ => {
                let (all, _) = if known.len() >= params.candidates() {
                    (known, below)
                } else {
                    self.sampling.counts.refined += 1;
                    self.refine()?;
                    self.candidates(area, scores, false, params.candidates())?
                };
                sample::choose(&params, &all[..all.len().min(params.candidates())], self.history(end)?, end as u64)
            }
        };
        let id = Self::valid(id)?;
        self.position = end;
        self.poisoned = false;
        Ok(id)
    }

    /// With sampling, the tokens of the `n` positions of the completed pass
    /// that started at the current position, over the staged IDs.
    #[cfg(feature = "speculative")]
    pub(super) fn sampled_pass_tokens(&mut self, n: usize) -> io::Result<Vec<u32>> {
        let params = self.params()?;
        let start = self.position;
        if self.sampling.rule.is_some() {
            return self.admitted_pass_tokens(&params, start, n);
        }
        (0..n).map(|i| {
            let spec = &self.speculation.as_ref().ok_or_else(|| io::Error::other("Speculation is not enabled"))?.scratch;
            let (area, scores) = (spec.top_area(i), spec.logits(i));
            let (candidates, _) = self.candidates(area, scores, true, params.candidates())?;
            Self::valid(sample::choose(&params, &candidates, self.history(start + i + 1)?, (start + i + 1) as u64))
        }).collect()
    }

    /// [`Self::sampled_pass_tokens`] under a rule.
    #[cfg(feature = "speculative")]
    fn admitted_pass_tokens(
        &mut self,
        params: &Params,
        start: usize,
        n: usize,
    ) -> io::Result<Vec<u32>> {
        let proposals = self.history(start + n)?[start..].to_vec();
        sample::held_pass(&proposals, |i| {
            let at = start + i + 1;
            let admitted = self.admitted(at)?;
            let spec = &self.speculation.as_ref().ok_or_else(|| io::Error::other("Speculation is not enabled"))?.scratch;
            let (area, scores) = (spec.top_area(i), spec.logits(i));
            let Some(admitted) = admitted else {
                let (candidates, _) = self.candidates(area, scores, true, params.candidates())?;
                return Self::valid(sample::choose(params, &candidates, self.history(at)?, at as u64)).map(Some);
            };
            // Nothing follows the end of a reply.
            if admitted.iter().all(|&word| word == 0) { return Ok(None); }
            let (known, below) = self.candidates(area, scores, true, usize::MAX)?;
            let id = sample::choose_admitted(params, &known, Some(below), &admitted, self.history(at)?, at as u64);
            if id.is_some() { return Ok(id); }
            self.sampling.counts.whole += 1;
            let all = self.listed(scores, true)?;
            Self::valid(sample::choose_admitted(params, &all, None, &admitted, self.history(at)?, at as u64)).map(Some)
        })
    }

    /// What the first selection of the decode step just completed knows.
    #[cfg(test)]
    pub(super) fn first_selection(&mut self) -> io::Result<(Vec<Candidate>, f32)> {
        let (area, scores) = self.decode_area()?;
        self.candidates(area, scores, false, usize::MAX)
    }

    /// With sampling, the token after each column of the completed lane pass
    /// over `lanes` (each sequence's IDs from its start position), lanes in
    /// order: the plain two-sequence step's choice of the token.
    #[cfg(feature = "sequences")]
    pub(super) fn sampled_lane_tokens(&mut self, lanes: &[crate::speculate::Lane], limits: &[usize]) -> io::Result<Vec<u32>> {
        let mut tokens = Vec::new();
        for (lane, &limit) in lanes.iter().zip(limits) {
            let draws = lane.ids.len().min(limit);
            let end_column = tokens.len() + lane.ids.len();
            self.stage_sequence(lane.sequence, lane.start, &lane.ids[..draws]);
            let params = self.params_of(lane.sequence)?;
            for j in 0..draws {
                let column = tokens.len();
                let spec = &self.speculation.as_ref().ok_or_else(|| io::Error::other("Speculation is not enabled"))?.scratch;
                let (area, scores) = (spec.top_area(column), spec.logits(column));
                let (candidates, _) = self.candidates(area, scores, true, params.candidates())?;
                let at = lane.start + j + 1;
                let id = sample::choose(&params, &candidates, self.history_of(lane.sequence, at)?, at as u64);
                tokens.push(Self::valid(id)?);
            }
            // Results still use the graph's column strides. The verdict
            // reads only the prefix whose samples were drawn.
            tokens.resize(end_column, u32::MAX);
        }
        Ok(tokens)
    }

    #[cfg(feature = "sequences")]
    pub(super) fn finish_sampled_sequence(&mut self, sequence: usize) {
        let position = self.position_of(sequence).expect("a live sequence has a position");
        self.sampling.histories[sequence].truncate(position);
    }

    /// The exact top `k` candidates of the decode step just completed
    /// (selecting again with every candidate first), for tests.
    #[cfg(test)]
    pub(super) fn selected_candidates(&mut self) -> io::Result<Vec<Candidate>> {
        self.refine()?;
        let (area, scores) = self.decode_area()?;
        let k = self.params()?.candidates();
        Ok(self.candidates(area, scores, false, k)?.0)
    }
}

#[cfg(test)]
impl NativeModel {
    pub(super) fn d52_history(&self, sequence: usize) -> &[u32] {
        &self.sampling.histories[sequence]
    }
}
