//! Reuse of a processed prompt prefix by the next request, without a device.
//!
//! K/V slots are per position, so the ones of a shared prefix stay valid in
//! place. A recurrent layer has one state for the whole sequence. Resuming at
//! a position therefore needs a copy of every recurrent state taken there.
//!
//! The prompt path rounds differently at different block widths. Copies are
//! taken only at the end of full blocks of a prompt, and a copy serves only a
//! prompt that would run the same blocks up to it. The resumed request then
//! performs the work a request from position zero performs after that point,
//! on the same bits. State left by generated tokens never serves a prompt.
use crate::attention_dispatch::PrefillAttention;

/// Copies one session keeps unless told otherwise: the end of the prompt, the
/// end of the last user query and the end of the system instructions.
pub const DEFAULT_SNAPSHOTS: usize = 3;
pub const MAX_SNAPSHOTS: usize = 8;

/// Everything besides the IDs that decides the kernels of a full block.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Schedule {
    pub width: usize,
    pub attention: PrefillAttention,
    /// Late blocks may use the register reader reserved for plain prompts.
    pub single_register: bool,
}

/// What one prompt does with the copies held for the previous one.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Plan {
    /// Positions already processed; 0 starts afresh.
    pub resume: usize,
    /// Held positions that stay.
    pub keep: Vec<usize>,
    /// Positions to copy while the prompt runs, ascending.
    pub capture: Vec<usize>,
}

/// The last full-block end that a prompt of `len` IDs passes at or before
/// `position`. The last ID never belongs to a block.
fn boundary(position: usize, len: usize, width: usize) -> usize {
    position.min(len.saturating_sub(1)) / width * width
}

/// Plan a prompt of `len` IDs whose first `common` IDs are those behind the
/// copies at `held`, taken under the same schedule. `stable` lists positions
/// up to which later prompts are likely to repeat this one, most useful
/// first; the end of the prompt goes before all of them. At most `limit`
/// copies exist afterwards.
pub fn plan(
    common: usize,
    len: usize,
    width: usize,
    held: &[usize],
    stable: &[usize],
    limit: usize,
) -> Plan {
    let mut valid: Vec<_> = held
        .iter()
        .copied()
        .filter(|&p| p != 0 && p <= boundary(common, len, width))
        .collect();
    valid.sort_unstable_by(|a, b| b.cmp(a));
    valid.dedup();
    let resume = valid.first().copied().unwrap_or(0);
    let mut wanted = Vec::new();
    for position in std::iter::once(len).chain(stable.iter().copied()) {
        let at = boundary(position, len, width);
        if at != 0 && !wanted.contains(&at) && (at > resume || valid.contains(&at)) {
            wanted.push(at);
        }
    }
    wanted.truncate(limit);
    let mut capture: Vec<_> = wanted.iter().copied().filter(|&p| p > resume).collect();
    capture.sort_unstable();
    let mut keep: Vec<_> = wanted.into_iter().filter(|&p| p <= resume).collect();
    // Spare room holds the longest other prefixes.
    for p in valid {
        if keep.len() + capture.len() >= limit {
            break;
        }
        if !keep.contains(&p) {
            keep.push(p);
        }
    }
    Plan {
        resume,
        keep,
        capture,
    }
}

/// IDs both prompts start with.
pub fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_prompt_copies_its_last_full_block_and_the_stable_ends() {
        assert_eq!(
            plan(0, 10_000, 2048, &[], &[], 3),
            Plan {
                resume: 0,
                keep: vec![],
                capture: vec![8192]
            }
        );
        // Query end in block 3 and system end in block 2.
        assert_eq!(
            plan(0, 10_000, 2048, &[], &[7000, 5000], 3).capture,
            [4096, 6144, 8192]
        );
        // The end of the prompt and then the first listed position win.
        assert_eq!(
            plan(0, 10_000, 2048, &[], &[7000, 5000], 2).capture,
            [6144, 8192]
        );
        // Positions in the same block share one copy; the first block has none before it.
        assert_eq!(plan(0, 10_000, 2048, &[], &[9000, 2000], 3).capture, [8192]);
    }

    #[test]
    fn the_last_id_stays_outside_the_blocks() {
        assert!(plan(0, 2048, 2048, &[], &[], 3).capture.is_empty());
        assert_eq!(plan(0, 2049, 2048, &[], &[], 3).capture, [2048]);
        // An identical shorter prompt cannot resume at its own end.
        assert_eq!(plan(2048, 2048, 1024, &[2048, 1024], &[], 3).resume, 1024);
        assert_eq!(plan(2049, 2049, 1024, &[2048, 1024], &[], 3).resume, 2048);
    }

    #[test]
    fn a_prompt_resumes_at_the_longest_copy_inside_the_shared_ids() {
        let next = plan(9000, 14_000, 2048, &[8192, 4096], &[], 3);
        assert_eq!(
            next,
            Plan {
                resume: 8192,
                keep: vec![8192, 4096],
                capture: vec![12_288]
            }
        );
        assert_eq!(plan(8191, 14_000, 2048, &[8192, 4096], &[], 3).resume, 4096);
        assert_eq!(plan(4095, 14_000, 2048, &[8192, 4096], &[], 3).resume, 0);
    }

    #[test]
    fn copies_past_the_shared_ids_are_never_kept() {
        for shared in 0..20_000 {
            let p = plan(
                shared,
                20_001,
                2048,
                &[2048, 6144, 12_288, 18_432],
                &[13_000, 3000],
                3,
            );
            assert!(p.keep.iter().all(|&k| k <= shared && k <= p.resume));
            assert!(p
                .capture
                .iter()
                .all(|&c| c > p.resume && c < 20_001 && c % 2048 == 0));
            assert!(p.keep.len() + p.capture.len() <= 3);
            assert!(p.capture.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn an_agent_loop_keeps_the_query_end_for_the_next_query() {
        // Turn 1 ends at its query. Each step extends the prompt.
        let mut held = vec![];
        let mut shared = 0;
        for len in [5000, 9000, 13_000, 17_000] {
            let p = plan(shared, len, 2048, &held, &[4990, 2100], 3);
            held = [p.keep, p.capture].concat();
            shared = len;
        }
        held.sort_unstable();
        assert_eq!(held, [2048, 4096, 16_384]);
        // The next query drops the reasoning after the previous one.
        assert_eq!(
            plan(5000, 12_000, 2048, &held, &[11_990, 2100], 3).resume,
            4096
        );
        // Another conversation shares the system instructions.
        assert_eq!(
            plan(2100, 12_000, 2048, &held, &[11_990, 2100], 3).resume,
            2048
        );
    }

    #[test]
    fn a_limit_of_zero_or_one_is_respected() {
        assert_eq!(plan(9000, 14_000, 2048, &[], &[5000], 0), Plan::default());
        let p = plan(9000, 14_000, 2048, &[8192], &[8500], 1);
        assert_eq!((p.resume, p.keep, p.capture), (8192, vec![], vec![12_288]));
    }

    #[test]
    fn the_shared_prefix_ends_at_the_first_difference_or_the_shorter_prompt() {
        assert_eq!(common(&[1, 2, 3], &[1, 2, 4, 5]), 2);
        assert_eq!(common(&[1, 2], &[1, 2, 4]), 2);
        assert_eq!(common(&[], &[1]), 0);
    }
}
