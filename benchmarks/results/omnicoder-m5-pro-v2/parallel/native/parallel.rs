//! External benchmark bindings for the resident sequence API.
use super::{bad, native_phase_clock, qwen35, Emit, State};
use compute::native_model::mtp::{fixed::Round, prefill_with_head_as, PrefillHead};
use serde_json::{json, Value};
use std::io;

fn split(ids: &[u32], width: usize, cap: usize, budget: usize) -> io::Result<Vec<&[u32]>> {
    let len = match (width, cap, budget) {
        (1 | 2, 51200, 1024) => 50000,
        (1 | 2 | 4 | 8, 12288, 1024) => 10000,
        _ => return Err(bad("Use the frozen sequence count, capacity and output budget")),
    };
    if ids.len() != len * width {
        return Err(bad("Expected one complete prompt per lane"));
    }
    let parts: Vec<_> = ids.chunks_exact(len).collect();
    if parts.iter().enumerate().any(|(i, part)| parts[..i].contains(part)) {
        return Err(bad("Provide independent prompts"));
    }
    Ok(parts)
}

// The benchmark callback has a single u32 argument. Reserve its high byte
// for the lane. The consumer restores the exact vocabulary ID immediately.
fn tagged(lane: usize, id: u32) -> io::Result<u32> {
    if lane >= 8 || id >= 1 << 24 {
        return Err(bad("Check the lane and vocabulary ID"));
    }
    Ok((lane as u32) << 24 | id)
}

fn stamp() -> u64 {
    native_phase_clock(true).unwrap()
}

impl State {
    pub(super) fn batch(
        &mut self, ids: &[u32], budget: usize, emit: &mut Emit<'_>,
    ) -> io::Result<Value> {
        let count = self.model.sequences();
        let inputs = split(ids, count, self.model.capacity(), budget)?;
        let before = self.model.pair_optimization_counts();
        let reset_ns = if self.used {
            let at = stamp();
            for lane in 0..count {
                self.model.select(lane)?;
                self.model.reset()?;
                if let Some(head) = &mut self.head {
                    head.select(lane)?;
                    head.reset(0)?;
                }
            }
            stamp() - at
        } else {
            0
        };
        self.used = true;

        // All lanes arrive in one call. Timestamp each real native prefill.
        // Dispatch token 1 at the batch barrier, then advance live lanes fairly.
        let mut next = Vec::with_capacity(count);
        let mut prefill = Vec::with_capacity(count);
        let mut occupied = Vec::with_capacity(count);
        for (lane, input) in inputs.iter().enumerate() {
            self.model.select(lane)?;
            let begin = stamp();
            let id = if let Some(head) = &mut self.head {
                head.select(lane)?;
                prefill_with_head_as(&mut self.model, head, input, PrefillHead::Auto)?
            } else {
                self.model.greedy(input)?
            };
            prefill.push((begin, stamp()));
            let position = self.model.position();
            if position != input.len() {
                return Err(bad("Native prefill did not fill the expected lane positions"));
            }
            occupied.push(position);
            next.push(id);
        }

        let mut totals = vec![0_usize; count];
        let bpe = &self.bpe;
        let specials = &self.specials;
        let mut deliver = |lane: usize, id: u32| -> io::Result<()> {
            let stop = qwen35::ends_generation(id, bpe.eos());
            let bytes = if stop { Vec::new() } else { specials.decode(bpe, id)? };
            if !emit.token(tagged(lane, id)?, &bytes) {
                return Err(bad("Generation cancelled"));
            }
            totals[lane] += 1;
            if stop && totals[lane] < budget {
                return Err(bad("Early end of generation"));
            }
            Ok(())
        };
        for (lane, &anchor) in next.iter().enumerate() {
            deliver(lane, anchor)?;
        }
        let mut rounds = Vec::new();
        if let Some(head) = &mut self.head {
            for (lane, input) in inputs.iter().enumerate() {
                self.model.select(lane)?;
                head.select(lane)?;
                rounds.push(Round::start(
                    &mut self.model, head, input, next[lane], budget - 1,
                )?);
            }
            // One anchor and four proposals fit in an eight-row pass.
            // Alternate at each complete verification, including the tail.
            while rounds.iter().any(Round::live) {
                for (lane, round) in rounds.iter_mut().enumerate() {
                    if round.live() {
                        self.model.select(lane)?;
                        head.select(lane)?;
                        round.advance(&mut self.model, head, |id| deliver(lane, id))?;
                    }
                }
            }
        } else {
            for _ in 1..budget {
                if count == 1 {
                    next[0] = self.model.greedy(&next)?;
                } else {
                    let lanes: Vec<_> = next.iter().copied().enumerate().collect();
                    next = self.model.step_sequences(&lanes)?;
                    if next.len() != count {
                        return Err(bad("Expected one token per active sequence"));
                    }
                }
                for (lane, &id) in next.iter().enumerate() {
                    deliver(lane, id)?;
                }
            }
        }
        let mut lanes = Vec::new();
        for (i, input) in inputs.iter().enumerate() {
            let mut lane = json!({
                "prompt_tokens":input.len(), "completion_tokens":totals[i],
                "occupied_at_first":occupied[i],
                "prefill_start_ns":prefill[i].0, "prefill_end_ns":prefill[i].1,
            });
            if let Some(round) = rounds.get(i) {
                lane["mtp_steps"] = Value::Array(round.steps.iter().map(|s| json!({
                    "depth":s.proposed, "proposed":s.proposed, "accepted":s.accepted,
                    "rejected":s.proposed-s.accepted, "bonus":s.bonus, "fallback":s.fallback,
                    "draft_ns":s.draft_ns, "verify_ns":s.verify_ns,
                })).collect());
            }
            lanes.push(lane);
        }
        let after = self.model.pair_optimization_counts();
        let flags = self.model.pair_options();
        Ok(json!({
            "lanes":lanes,"device":self.status(),"native_timing":{"reset_ns":reset_ns},
            "pair":{"first_projection_cache":flags.first_projection_cache,
                    "five_bit_vocabulary":flags.five_bit_vocabulary,
                    "restores":after.0-before.0,"saves":after.1-before.1,
                    "screens":after.2-before.2},
        }))
    }
}

include!("check.rs");
