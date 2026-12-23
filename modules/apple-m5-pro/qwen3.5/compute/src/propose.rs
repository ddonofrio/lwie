//! Proposers for the speculative step: who guesses the tokens a pass checks.
//!
//! The engine calls a proposer between passes and never knows what is behind
//! it. The proposer sees the final token IDs in order through
//! [`Proposer::observe`]: the prompt and the first output token, then the
//! tokens each pass emitted. Rejected proposals are never observed, so the
//! history only grows and a proposer may index it incrementally. A proposal
//! is a list of IDs guessed to follow everything observed; an empty proposal
//! declines, and the engine then takes a plain single step, which costs
//! nothing extra. Proposers own their state and are `Send`, so one may later
//! run on another thread and receive the same calls as messages.
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub trait Proposer: Send {
    /// Append IDs that became final, in generation order.
    fn observe(&mut self, ids: &[u32]);
    /// Replace `out` with at most `max` IDs guessed to follow the observed
    /// history. Leaving it empty declines to propose.
    fn propose(&mut self, max: usize, out: &mut Vec<u32>);
    /// After the pass that checked the last proposal: of `proposed` IDs, the
    /// first `accepted` were the model's own. The accepted IDs and the
    /// model's next token then arrive through `observe`.
    fn feedback(&mut self, _proposed: usize, _accepted: usize) {}
}

/// Never proposes: every pass is a plain single step.
#[derive(Default)]
pub struct NoProposer;

impl Proposer for NoProposer {
    fn observe(&mut self, _ids: &[u32]) {}
    fn propose(&mut self, _max: usize, out: &mut Vec<u32>) {
        out.clear();
    }
}

/// Which earlier occurrence of the matched suffix supplies the continuation
/// when several disagree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Choice {
    /// Follow the latest occurrence.
    Recent,
    /// At each proposed position, take the token most occurrences continue
    /// with (ties to the latest), and keep only the occurrences that agree.
    Frequent,
}

#[derive(Clone, Copy, Debug)]
pub struct SuffixConfig {
    /// Gate: propose nothing unless the current suffix occurred earlier with
    /// at least this many tokens.
    pub min_match: usize,
    /// Propose at most `floor(alpha * match length)` tokens.
    pub alpha: f64,
    pub choice: Choice,
}

impl Default for SuffixConfig {
    /// Propose up to twice the match length from the latest occurrence.
    fn default() -> Self {
        Self {
            min_match: 1,
            alpha: 2.0,
            choice: Choice::Recent,
        }
    }
}

/// Longest match lengths the index distinguishes. A longer match counts as
/// this long, which is more than any pass width worth building.
pub const MAX_MATCH: usize = 32;
/// Occurrences consulted by [`Choice::Frequent`], the latest first.
const MAX_OCCURRENCES: usize = 64;
const NONE: u32 = u32::MAX;

/// The keys are already well mixed; hashing them again only costs time.
#[derive(Default)]
struct Identity(u64);
impl Hasher for Identity {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("keys are u64")
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Prompt-lookup and SuffixDecoding in one: find the longest suffix of the
/// history that occurred earlier, and propose what followed it.
///
/// The index maps every k-gram (k up to [`MAX_MATCH`]) to the end of its
/// latest occurrence and chains each end to the previous occurrence of the
/// same k-gram. Observing a token adds its `MAX_MATCH` k-grams in O(1)
/// each; nothing is rescanned. A proposal binary-searches the match length
/// and walks at most [`MAX_OCCURRENCES`] chain links per proposed token.
/// Hash collisions are harmless: every occurrence is checked token by token.
pub struct SuffixLookup {
    config: SuffixConfig,
    tokens: Vec<u32>,
    /// `hashes[k - 1]`: hash of the k-gram ending at the last token.
    hashes: [u64; MAX_MATCH],
    latest: HashMap<u64, u32, BuildHasherDefault<Identity>>,
    /// `chain[end * MAX_MATCH + k - 1]`: the previous end of the same k-gram.
    chain: Vec<u32>,
    candidates: Vec<u32>,
    tally: Vec<(u32, usize)>,
}

impl SuffixLookup {
    pub fn new(config: SuffixConfig) -> Self {
        Self {
            config,
            tokens: Vec::new(),
            hashes: [0; MAX_MATCH],
            latest: HashMap::default(),
            chain: Vec::new(),
            candidates: Vec::new(),
            tally: Vec::new(),
        }
    }

    /// Make room for `tokens` more observed IDs, so that the index does not
    /// grow (and rehash, up to about 0.7 ms at 6,500 tokens) between passes.
    pub fn reserve(&mut self, tokens: usize) {
        self.tokens.reserve(tokens);
        self.chain.reserve(tokens * MAX_MATCH);
        self.latest.reserve(tokens * MAX_MATCH);
    }

    fn key(k: usize, hash: u64) -> u64 {
        mix(hash ^ (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
    }

    fn push(&mut self, id: u32) {
        let end = self.tokens.len();
        self.tokens.push(id);
        self.chain.resize(self.chain.len() + MAX_MATCH, NONE);
        let mut hash = 0u64;
        for k in 1..=MAX_MATCH.min(end + 1) {
            hash = mix(hash
                .wrapping_add(u64::from(self.tokens[end + 1 - k]))
                .wrapping_add(k as u64));
            self.hashes[k - 1] = hash;
            let previous = self
                .latest
                .insert(Self::key(k, hash), end as u32)
                .unwrap_or(NONE);
            self.chain[end * MAX_MATCH + k - 1] = previous;
        }
    }

    /// Ends of earlier occurrences of the k-gram ending at the last token,
    /// latest first, verified token by token.
    fn occurrences(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        let last = self.tokens.len() - 1;
        let suffix = &self.tokens[last + 1 - k..];
        let mut at = self.chain[last * MAX_MATCH + k - 1];
        std::iter::from_fn(move || {
            while at != NONE {
                let end = at as usize;
                at = self.chain[end * MAX_MATCH + k - 1];
                if end + 1 >= k && self.tokens[end + 1 - k..=end] == *suffix {
                    return Some(end);
                }
            }
            None
        })
    }

    /// The longest k such that the last k tokens occurred earlier, capped at
    /// [`MAX_MATCH`]. Occurrence is monotone in k, so binary search applies.
    pub fn match_len(&self) -> usize {
        let (mut low, mut high) = (0, MAX_MATCH.min(self.tokens.len().saturating_sub(1)));
        while low < high {
            let mid = (low + high).div_ceil(2);
            if self.occurrences(mid).next().is_some() {
                low = mid
            } else {
                high = mid - 1
            }
        }
        low
    }

    /// The token `j` places after an occurrence ending at `end`. Past the end
    /// of the history the occurrence runs into the proposal itself, which
    /// continues a periodic sequence the way an overlapping LZ77 copy does.
    fn after(&self, end: usize, j: usize, out: &[u32]) -> u32 {
        let index = end + 1 + j;
        self.tokens
            .get(index)
            .copied()
            .unwrap_or_else(|| out[index - self.tokens.len()])
    }
}

impl Proposer for SuffixLookup {
    fn observe(&mut self, ids: &[u32]) {
        for &id in ids {
            self.push(id);
        }
    }

    fn propose(&mut self, max: usize, out: &mut Vec<u32>) {
        out.clear();
        if self.tokens.is_empty() {
            return;
        }
        let matched = self.match_len();
        if matched == 0 || matched < self.config.min_match {
            return;
        }
        let budget = max.min((self.config.alpha * matched as f64).floor() as usize);
        if budget == 0 {
            return;
        }
        match self.config.choice {
            Choice::Recent => {
                let end = self
                    .occurrences(matched)
                    .next()
                    .expect("a match has an occurrence");
                for j in 0..budget {
                    let id = self.after(end, j, out);
                    out.push(id);
                }
            }
            Choice::Frequent => {
                let mut candidates = std::mem::take(&mut self.candidates);
                let mut tally = std::mem::take(&mut self.tally);
                candidates.clear();
                candidates.extend(
                    self.occurrences(matched)
                        .take(MAX_OCCURRENCES)
                        .map(|e| e as u32),
                );
                for j in 0..budget {
                    // Tally in order of first appearance; candidates are latest
                    // first, so the first strict maximum wins ties.
                    tally.clear();
                    for &end in &candidates {
                        let id = self.after(end as usize, j, out);
                        match tally.iter_mut().find(|(seen, _)| *seen == id) {
                            Some((_, count)) => *count += 1,
                            None => tally.push((id, 1)),
                        }
                    }
                    let mut best = tally[0];
                    for &entry in &tally[1..] {
                        if entry.1 > best.1 {
                            best = entry;
                        }
                    }
                    let id = best.0;
                    candidates.retain(|&e| self.after(e as usize, j, out) == id);
                    out.push(id);
                }
                self.candidates = candidates;
                self.tally = tally;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proposal(p: &mut impl Proposer, max: usize) -> Vec<u32> {
        let mut out = vec![99];
        p.propose(max, &mut out);
        out
    }

    fn lookup(min_match: usize, alpha: f64, choice: Choice, history: &[u32]) -> SuffixLookup {
        let mut p = SuffixLookup::new(SuffixConfig {
            min_match,
            alpha,
            choice,
        });
        p.observe(history);
        p
    }

    #[test]
    fn no_proposer_always_declines() {
        let mut p = NoProposer;
        p.observe(&[1, 2, 3, 1, 2]);
        assert!(proposal(&mut p, 8).is_empty());
    }

    #[test]
    fn proposes_what_followed_the_longest_earlier_match() {
        // Suffix [1, 2, 3] occurred at the start, followed by 4, 5.
        let mut p = lookup(1, 10.0, Choice::Recent, &[1, 2, 3, 4, 5, 9, 1, 2, 3]);
        assert_eq!(p.match_len(), 3);
        assert_eq!(proposal(&mut p, 2), [4, 5]);
        assert_eq!(proposal(&mut p, 5), [4, 5, 9, 1, 2]);
    }

    #[test]
    fn the_longer_match_wins_over_a_more_recent_shorter_one() {
        // [7, 3] last occurred followed by 8, but [6, 7, 3] occurred earlier followed by 4.
        let mut p = lookup(
            1,
            10.0,
            Choice::Recent,
            &[6, 7, 3, 4, 0, 7, 3, 8, 0, 6, 7, 3],
        );
        assert_eq!(p.match_len(), 3);
        assert_eq!(proposal(&mut p, 1), [4]);
    }

    #[test]
    fn the_gate_declines_short_matches() {
        let history = [1, 2, 5, 3, 2];
        assert_eq!(
            proposal(&mut lookup(1, 10.0, Choice::Recent, &history), 4),
            [5, 3, 2, 5]
        );
        assert!(proposal(&mut lookup(2, 10.0, Choice::Recent, &history), 4).is_empty());
        // No earlier occurrence at all.
        assert!(proposal(&mut lookup(1, 10.0, Choice::Recent, &[1, 2, 3]), 4).is_empty());
        assert!(proposal(&mut lookup(1, 10.0, Choice::Recent, &[]), 4).is_empty());
    }

    #[test]
    fn the_proposal_length_grows_with_the_match() {
        let history = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3];
        assert_eq!(
            proposal(&mut lookup(1, 1.0, Choice::Recent, &history), 8),
            [4, 5, 6]
        );
        assert_eq!(
            proposal(&mut lookup(1, 0.5, Choice::Recent, &history), 8),
            [4]
        );
        assert_eq!(
            proposal(&mut lookup(1, 2.0, Choice::Recent, &history), 8),
            [4, 5, 6, 7, 8, 1]
        );
        assert_eq!(
            proposal(&mut lookup(1, 2.0, Choice::Recent, &history), 2),
            [4, 5]
        );
        assert!(proposal(&mut lookup(1, 2.0, Choice::Recent, &history), 0).is_empty());
    }

    #[test]
    fn a_periodic_sequence_continues_past_the_end_of_the_history() {
        let mut p = lookup(1, 10.0, Choice::Recent, &[5, 6, 5, 6, 5]);
        assert_eq!(proposal(&mut p, 5), [6, 5, 6, 5, 6]);
        let mut p = lookup(1, 10.0, Choice::Recent, &[7, 7, 7]);
        assert_eq!(proposal(&mut p, 4), [7, 7, 7, 7]);
    }

    #[test]
    fn recent_and_frequent_settle_disagreement_differently() {
        // The longest match is [1, 2]: followed by 3 twice, then by 4 most recently.
        let history = [1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 4, 9, 1, 2];
        assert_eq!(
            proposal(&mut lookup(1, 1.0, Choice::Recent, &history), 1),
            [4]
        );
        assert_eq!(
            proposal(&mut lookup(1, 1.0, Choice::Frequent, &history), 1),
            [3]
        );
        // A tie goes to the latest occurrence.
        let history = [1, 2, 3, 7, 1, 2, 4, 8, 1, 2];
        assert_eq!(
            proposal(&mut lookup(1, 1.0, Choice::Frequent, &history), 1),
            [4]
        );
    }

    #[test]
    fn frequent_follows_only_the_occurrences_that_agree_so_far() {
        // The longest match is [1]: "1 2 3" twice, "1 2 5" once, "1 7 7" once (latest).
        // Votes: 2 (3 of 4), then among those three: 3 (2 of 3).
        let history = [1, 2, 3, 10, 1, 2, 3, 11, 1, 2, 5, 12, 1, 7, 7, 13, 1];
        assert_eq!(
            proposal(&mut lookup(1, 10.0, Choice::Frequent, &history), 2),
            [2, 3]
        );
    }

    #[test]
    fn observing_in_pieces_equals_observing_at_once() {
        let history: Vec<u32> = (0..400).map(|i| (i * i % 37) as u32).collect();
        let mut whole = lookup(1, 1.0, Choice::Frequent, &history);
        let mut pieces = SuffixLookup::new(SuffixConfig {
            min_match: 1,
            alpha: 1.0,
            choice: Choice::Frequent,
        });
        for chunk in history.chunks(7) {
            pieces.observe(chunk);
        }
        assert_eq!(whole.match_len(), pieces.match_len());
        assert_eq!(proposal(&mut whole, 8), proposal(&mut pieces, 8));
    }

    #[test]
    fn match_length_agrees_with_a_brute_force_search() {
        // A small alphabet makes many repeats; compare at every prefix.
        let history: Vec<u32> = (0..300u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) % 3)
            .collect();
        let mut p = SuffixLookup::new(SuffixConfig::default());
        for end in 0..history.len() {
            p.observe(&history[end..=end]);
            let seen = &history[..=end];
            let brute = (0..=MAX_MATCH.min(end))
                .rev()
                .find(|&k| {
                    k == 0 || (k - 1..end).any(|e| seen[e + 1 - k..=e] == seen[end + 1 - k..])
                })
                .unwrap();
            assert_eq!(p.match_len(), brute, "prefix ending at {end}");
        }
    }
}
