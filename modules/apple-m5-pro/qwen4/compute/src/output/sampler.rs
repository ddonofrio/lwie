//! Draws a token from the best scores of a row, as Splash does (`../../../head.md`).

use super::{best_of, Candidate, MOST_KEPT};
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

    /// How many tokens the device has to select for `odds` to be exact. `None`
    /// asks for the slow path: `best_of` over the scores of the whole vocabulary.
    pub fn kept(&self) -> Option<usize> {
        match self.top_k {
            _ if self.temperature == 0.0 => Some(1),
            1..=MOST_KEPT => Some(self.top_k),
            _ => None,
        }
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
        let most = if self.top_k == 0 { best.len() } else { self.top_k };
        let mut shares: Vec<_> = best.iter().take(most)
            .map(|one| Share { id: one.id, odds: ((f64::from(one.score) - f64::from(first.score)) / self.temperature).exp() })
            .take_while(|share| share.odds > 0.0 && share.odds >= self.min_p)
            .collect();
        let limit = self.top_p * total(&shares);
        let mut sum = 0.0;
        // Rounding can leave a limit near the sum unreached, and then all stay.
        let passed = shares.iter().position(|share| {
            sum += share.odds;
            sum > limit
        });
        shares.truncate(passed.map_or(shares.len(), |last| last + 1));
        let sum = total(&shares);
        shares.iter_mut().for_each(|share| share.odds /= sum);
        Ok(shares)
    }

    /// The same for a row whose `selected` tokens the device chose before it knew
    /// the request. `scores` gives the scores of the vocabulary if they are too few.
    pub fn odds_among(&self, selected: &[Candidate], scores: impl FnOnce() -> Vec<f32>) -> io::Result<Vec<Share>> {
        if self.kept().is_some_and(|kept| kept <= selected.len()) {
            return self.odds(selected);
        }
        let most = if self.top_k == 0 { usize::MAX } else { self.top_k };
        self.odds(&best_of(&scores(), None, most))
    }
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
