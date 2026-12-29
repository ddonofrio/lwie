//! Draws a token from the best scores of a row, as Splash does (`../../../head.md`).

use super::{best_of, Candidate, BLOCK, MOST_KEPT};
use std::io;

/// What a request asks of the sampler.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// 0 takes the best token.
    pub temperature: f64,
    /// 0 keeps the whole vocabulary.
    pub top_k: usize,
    pub top_p: f64,
    pub min_p: f64,
}

/// A token and its probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Share {
    pub id: u32,
    pub odds: f64,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

impl Settings {
    /// The [fixed launch](https://github.com/ddonofrio/lwie/issues/41).
    pub const LAUNCH: Self = Self { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0 };

    pub fn validate(&self) -> io::Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(invalid(format!("temperature is {}, and has to be 0 or more", self.temperature)));
        }
        for (name, value) in [("top_p", self.top_p), ("min_p", self.min_p)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(invalid(format!("{name} is {value}, and has to be from 0 to 1")));
            }
        }
        Ok(())
    }

    /// How many tokens the device has to select for this request.
    pub fn kept(&self) -> usize {
        match self.top_k {
            _ if self.temperature == 0.0 => 1,
            0 => MOST_KEPT,
            top_k => top_k.min(MOST_KEPT),
        }
    }

    /// Whether tokens after the selected ones can be drawn. `odds` is then not
    /// enough, and `odds_within` needs the total weight of the vocabulary.
    pub fn is_wider(&self) -> bool {
        self.temperature > 0.0 && !(1..=MOST_KEPT).contains(&self.top_k)
    }

    /// The tokens that a row is drawn from, best first, and their probabilities.
    ///
    /// `best` holds the best tokens of the row in order, at least `top_k` of them
    /// or every admitted one. After the temperature, min_p drops the tokens below
    /// its share of the first one's probability, top_k keeps the first of the
    /// rest, and top_p the fewest of those whose part of their sum passes it.
    pub fn odds(&self, best: &[Candidate]) -> io::Result<Vec<Share>> {
        let Some(first) = best.first().filter(|first| first.score.is_finite()) else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "A row has no admitted token with a finite score"));
        };
        if self.temperature == 0.0 {
            return Ok(vec![Share { id: first.id, odds: 1.0 }]);
        }
        let mut shares = self.weights(best, first.score);
        // Rounding can leave a limit near the sum unreached, and then all stay.
        let count = passing(&shares, self.top_p * total(&shares)).unwrap_or(shares.len());
        shares.truncate(count);
        Ok(normal(shares))
    }

    /// Weights relative to the first token, before top_p.
    fn weights(&self, best: &[Candidate], first: f32) -> Vec<Share> {
        let most = if self.top_k == 0 { best.len() } else { self.top_k };
        best.iter().take(most)
            .map(|one| Share { id: one.id, odds: ((f64::from(one.score) - f64::from(first)) / self.temperature).exp() })
            .take_while(|share| share.odds > 0.0 && share.odds >= self.min_p)
            .collect()
    }

    /// The same as `odds` over the whole vocabulary, if the best tokens of it prove
    /// where top_p cuts. `whole` is the sum of the weights of every token, relative
    /// to the first one, and `error` a limit of its relative error.
    ///
    /// The weights that count for top_p add up to no less than those of `best` and
    /// to no more than `whole`. The result stands when both ends cut at one token.
    pub fn odds_within(&self, best: &[Candidate], whole: f64, error: f64) -> io::Result<Option<Vec<Share>>> {
        let Some(first) = best.first().filter(|first| first.score.is_finite()) else {
            return self.odds(best).map(Some);
        };
        let mut shares = self.weights(best, first.score);
        if shares.len() < best.len() || shares.len() == self.top_k {
            return self.odds(best).map(Some);
        }
        let own = total(&shares);
        // A sum that is no number, or too small to hold these tokens, proves nothing.
        if !(whole.is_finite() && whole >= own * (1.0 - error)) {
            return Ok(None);
        }
        // Without another cut the whole sum counts, so both ends are near it.
        let least = if self.top_k == 0 && self.min_p == 0.0 { own.max(whole * (1.0 - error)) } else { own };
        let ends = [least, whole.max(own) * (1.0 + error)].map(|end| passing(&shares, self.top_p * end));
        let [Some(count), Some(last)] = ends else { return Ok(None) };
        if count != last {
            return Ok(None);
        }
        shares.truncate(count);
        Ok(Some(normal(shares)))
    }

    /// The odds of a row where only the tokens of `admitted` can come, a bit for each as in
    /// `best_of`. They are those of a sort of the whole vocabulary without the others.
    /// `best` holds the best tokens of the row, and `scores` gives all of its scores. It is
    /// asked when too few of `best` are admitted, or this sampler `is_wider`. `uniform` is
    /// that of `odds_with_one_other`.
    pub fn odds_admitted(
        &self,
        best: &[Candidate],
        admitted: &[u32],
        scores: impl FnOnce() -> Vec<f32>,
        uniform: f64,
    ) -> io::Result<Vec<Share>> {
        let admits = |id: usize| {
            admitted
                .get(id / BLOCK)
                .is_some_and(|word| word >> (id % BLOCK) & 1 == 1)
        };
        let kept: Vec<_> = best
            .iter()
            .copied()
            .filter(|one| admits(one.id as usize))
            .collect();
        if !self.is_wider() && kept.len() >= self.kept() {
            return self.odds(&kept);
        }
        let mut scores = scores();
        scores
            .iter_mut()
            .enumerate()
            .filter(|(id, _)| !admits(*id))
            .for_each(|(_, score)| *score = f32::NAN);
        if self.is_uncut() && !kept.is_empty() {
            return self.odds_with_one_other(&kept, &scores, uniform);
        }
        self.odds_of(&scores)
    }

    /// Whether every token of the vocabulary can be drawn but for min_p.
    pub fn is_uncut(&self) -> bool {
        self.temperature > 0.0 && self.top_k == 0 && self.top_p == 1.0
    }

    /// Odds for a sampler that `is_uncut`: the `best` tokens, and one of the others
    /// with the odds of all of them. `uniform` draws that one by its share, and has to
    /// be independent of every other number that the row uses, and the same each time
    /// the odds of the row are asked.
    ///
    /// Whoever draws from the result, or tests guesses against it, gives each token
    /// its odds on average over `uniform`, within 1e-5 by the rounding of the sum. So
    /// nothing has to sort or list the vocabulary.
    pub fn odds_with_one_other(&self, best: &[Candidate], scores: &[f32], uniform: f64) -> io::Result<Vec<Share>> {
        /// Tokens whose weights add up before the search looks at them one by one.
        const PART: usize = 1024;
        let Some(first) = best.first().filter(|first| first.score.is_finite()) else {
            return self.odds(best);
        };
        let mut shares = self.weights(best, first.score);
        if shares.len() < best.len() {
            return Ok(normal(shares));
        }
        let (scale, least) = (1.0 / self.temperature as f32, self.min_p as f32);
        let mut weights: Vec<f32> = scores.iter().map(|score| {
            let weight = small_exp((score - first.score) * scale);
            if weight >= least { weight } else { 0.0 }
        }).collect();
        best.iter().for_each(|one| weights[one.id as usize] = 0.0);
        let parts: Vec<f64> = weights.chunks(PART).map(|part| f64::from(part.iter().sum::<f32>())).collect();
        let others: f64 = parts.iter().sum();
        let mut left = uniform * others;
        let part = parts.iter().position(|&part| {
            let here = left < part;
            left -= if here { 0.0 } else { part };
            here
        });
        // Rounding can pass the end of a part, and its last token with a weight stays.
        let mut found = None;
        if let Some(part) = part {
            for (id, &weight) in weights.iter().enumerate().skip(part * PART).take(PART).filter(|(_, weight)| **weight > 0.0) {
                found = Some(id as u32);
                left -= f64::from(weight);
                if left < 0.0 {
                    break;
                }
            }
        }
        shares.extend(found.map(|id| Share { id, odds: others }));
        Ok(normal(shares))
    }

    /// `odds` from the scores of the whole vocabulary, for a row that the selected
    /// tokens do not decide.
    pub fn odds_of(&self, scores: &[f32]) -> io::Result<Vec<Share>> {
        /// Rounding of a sum of a whole vocabulary in doubles.
        const ERROR: f64 = 1e-10;
        let most = if self.top_k == 0 { scores.len() } else { self.top_k.min(scores.len()) };
        // Few tokens are cheap to sort. With top_p 1 no part of them is enough.
        if self.top_p < 1.0 {
            let first = scores.iter().copied().filter(|score| !score.is_nan()).fold(f32::NEG_INFINITY, f32::max);
            let whole = scores.iter().filter(|score| !score.is_nan())
                .map(|&score| ((f64::from(score) - f64::from(first)) / self.temperature).exp()).sum();
            let mut keep = MOST_KEPT * 8;
            while keep < most {
                if let Some(odds) = self.odds_within(&best_of(scores, None, keep), whole, ERROR)? {
                    return Ok(odds);
                }
                keep *= 8;
            }
        }
        self.odds(&best_of(scores, None, most))
    }
}

/// The exponential of a number up to 0, within 3e-7 of its value. The compiler
/// turns a loop over it into vector code, which it cannot with that of the library.
/// 0 below -87 and for a NaN.
fn small_exp(value: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    // The logarithm of 2 in two parts, the first with few bits.
    const HIGH: f32 = 0.693_359_4;
    const LOW: f32 = -2.121_944_4e-4;
    let kept = if value >= -87.0 { value } else { -87.0 };
    let whole = (kept * LOG2_E - 0.5) as i32;
    let rest = kept - whole as f32 * HIGH - whole as f32 * LOW;
    let mut sum = 1.0 / 5040.0;
    for factor in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        sum = sum * rest + factor;
    }
    let power = f32::from_bits(((whole + 127) as u32) << 23);
    if value >= -87.0 { sum * power } else { 0.0 }
}

/// How many shares it takes for their sum to pass a limit.
fn passing(shares: &[Share], limit: f64) -> Option<usize> {
    let mut sum = 0.0;
    shares.iter().position(|share| {
        sum += share.odds;
        sum > limit
    }).map(|last| last + 1)
}

fn normal(mut shares: Vec<Share>) -> Vec<Share> {
    let sum = total(&shares);
    shares.iter_mut().for_each(|share| share.odds /= sum);
    shares
}

fn total(shares: &[Share]) -> f64 {
    shares.iter().map(|share| share.odds).sum()
}

/// The token at `uniform`, a number from 0 to below 1. Panics without shares.
pub fn draw(shares: &[Share], uniform: f64) -> u32 {
    let target = uniform * total(shares);
    let mut sum = 0.0;
    shares.iter()
        .find(|share| {
            sum += share.odds;
            sum > target
        })
        .or(shares.last())
        .expect("a row keeps at least one token").id
}

/// The random numbers of a request. Each is a function of the seed, the position
/// of the token and the number of the draw there, so a request repeats and a row
/// does not depend on the other rows of its pass.
///
/// The same seed gives another text than in Splash, which has other random numbers
/// and draws in the order of the IDs, where `draw` goes from the best token down.
/// The odds of each token are the same.
#[derive(Debug, Clone, Copy)]
pub struct Uniforms {
    seed: u64,
}

impl Uniforms {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    /// From 0 to below 1.
    pub fn at(&self, position: u32, draw: u32) -> f64 {
        let place = u64::from(position) << 32 | u64::from(draw);
        (mix(mix(self.seed).wrapping_add(place)) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// The step of SplitMix64 (Steele, Lea and Flood, 2014): a bijection whose
/// outputs for consecutive inputs look independent.
fn mix(value: u64) -> u64 {
    let value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let value = (value ^ value >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ value >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ value >> 31
}
