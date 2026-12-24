//! How likely the target is to choose a guess, learned from the cycles.

use super::{Kept, Tree, LEVELS};

const SIZE: usize = 1 + LEVELS;
/// Splash's fit over two other models (4250b866, `runtime/model/VerifyBudget.hpp`):
/// the slope of the draft's log odds, then a constant for each level.
const START: [f64; SIZE] = [0.7, 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45];
/// How sure the start is, as variances. Splash's precisions, about 20 guesses each.
const SLOPE: f64 = 1.0 / 50.0;
const CONSTANT: f64 = 1.0 / 4.0;
/// What a guess adds to the variance of its two terms, so that old text fades. A
/// term settles where about 4,096 guesses decide it, the number that Splash keeps.
const DRIFT: f64 = 4e-7;

/// A child of a row that the text went through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Label {
    pub level: usize,
    /// The draft's odds of the guess.
    pub odds: f64,
    pub cap: f64,
    /// Whether the text went on with it.
    pub chosen: bool,
}

/// The logistic model `slope * logit(odds) + constant[level]`, corrected after
/// each guess with the step of a Kalman filter. A cycle costs a few of them.
#[derive(Debug, Clone)]
pub struct Chances {
    terms: [f64; SIZE],
    spread: [[f64; SIZE]; SIZE],
}

impl Default for Chances {
    fn default() -> Self {
        let mut spread = [[0.0; SIZE]; SIZE];
        for (term, row) in spread.iter_mut().enumerate() {
            row[term] = if term == 0 { SLOPE } else { CONSTANT };
        }
        Self { terms: START, spread }
    }
}

fn logit(odds: f64) -> f64 {
    let odds = odds.clamp(1e-6, 1.0 - 1e-6);
    (odds / (1.0 - odds)).ln()
}

impl Chances {
    fn free(&self, level: usize, feature: f64) -> f64 {
        1.0 / (1.0 + (-(self.terms[0] * feature + self.terms[1 + level])).exp())
    }

    /// The chance that the token after a kept row is this guess. The target
    /// chooses one token, so it is at most what the guesses before it left.
    pub fn of(&self, level: usize, odds: f64, cap: f64) -> f64 {
        self.free(level, logit(odds)).min(cap)
    }

    /// Learns from every drawn child of the rows that the text went through.
    pub fn learn(&mut self, tree: &Tree, kept: &Kept) {
        for (&row, &token) in kept.rows.iter().zip(&kept.tokens) {
            let node = &tree.nodes[row];
            for child in node.children.iter().filter(|child| child.copied.is_none()) {
                self.observe(Label { level: node.level, odds: child.odds, cap: child.cap, chosen: child.token == token });
            }
        }
    }

    pub fn observe(&mut self, label: Label) {
        let (feature, own) = (logit(label.odds), 1 + label.level);
        let chance = self.free(label.level, feature);
        // Where the cap decides, the guess says nothing about the terms.
        if chance > label.cap {
            return;
        }
        self.spread[0][0] += DRIFT;
        self.spread[own][own] += DRIFT;
        let reach: [f64; SIZE] = std::array::from_fn(|term| self.spread[term][0] * feature + self.spread[term][own]);
        let weight = chance * (1.0 - chance);
        let scale = 1.0 + weight * (feature * reach[0] + reach[own]);
        let miss = f64::from(u8::from(label.chosen)) - chance;
        for term in 0..SIZE {
            self.terms[term] += reach[term] * miss / scale;
            for other in 0..SIZE {
                self.spread[term][other] -= weight * reach[term] * reach[other] / scale;
            }
        }
    }
}
