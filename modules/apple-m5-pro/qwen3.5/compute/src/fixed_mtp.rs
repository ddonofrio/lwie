//! Fixed-depth head-only trials. Each verification reads the trunk's greedy IDs.
use super::{Hidden, MtpHead, NativeModel};
use crate::agreement::agreement;
use std::io;
use std::time::Instant;

#[derive(Debug)]
pub struct Step {
    pub proposed: usize,
    pub accepted: usize,
    pub bonus: usize,
    pub fallback: usize,
    pub draft_ns: u64,
    pub verify_ns: u64,
}

/// The first output has already been delivered. Keep the anchor out of draft counts.
/// The callback returns false on a stop token or cancellation.
pub fn run(
    model: &mut NativeModel,
    head: &mut MtpHead,
    input: &[u32],
    first: u32,
    remaining: usize,
    mut emit: impl FnMut(u32) -> io::Result<bool>,
) -> io::Result<Vec<Step>> {
    let mut left = remaining;
    let mut id = first;
    let mut steps = Vec::new();
    if left == 0 {
        return Ok(steps);
    }
    let began = Instant::now();
    head.start_vocab(model, input)?;
    head.observe_vocab(model, &[first])?;
    let mut drafts = head.cycle_tail(
        model,
        None,
        model.position,
        &[],
        Hidden::Pass,
        id,
        left.min(4),
    )?;
    let mut draft_ns = began.elapsed().as_nanos() as u64;
    while left > 0 {
        let began = Instant::now();
        let k = drafts.len();
        if k != left.min(4) {
            return Err(io::Error::other("Incomplete MTP draft"));
        }
        let start = model.position;
        let mut pass = Vec::with_capacity(k + 1);
        pass.push(id);
        pass.extend_from_slice(&drafts);
        let outputs = model.run_pass(&pass)?;
        let verdict = agreement(&pass, &outputs)?;
        let accepted = verdict.keep - 1;
        model.position += verdict.keep;
        head.judge_vocab(k, verdict.keep, verdict.next);
        let mut issued = 0;
        for token in drafts[..accepted].iter().copied().chain([verdict.next]) {
            if left == 0 {
                break;
            }
            left -= 1;
            issued += 1;
            id = token;
            if !emit(id)? {
                left = 0;
                break;
            }
        }
        let accepted = accepted.min(issued);
        steps.push(Step {
            proposed: k,
            accepted,
            bonus: usize::from(issued > accepted && accepted == k),
            fallback: usize::from(issued > accepted && accepted < k),
            draft_ns,
            verify_ns: began.elapsed().as_nanos() as u64,
        });
        // As in the native loop, rollback and catch-up share the following draft submission.
        let tail = Instant::now();
        let replay = (verdict.keep < pass.len()).then_some((start, verdict.keep));
        if left > 0 {
            head.observe_vocab(model, &outputs[..issued])?;
        }
        drafts = head.cycle_tail(
            model,
            replay,
            start,
            &pass[..verdict.keep],
            Hidden::Pass,
            id,
            left.min(4),
        )?;
        draft_ns = tail.elapsed().as_nanos() as u64;
        if left == 0 {
            steps.last_mut().unwrap().verify_ns += draft_ns;
        }
    }
    Ok(steps)
}
