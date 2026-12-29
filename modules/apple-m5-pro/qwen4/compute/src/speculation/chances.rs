//! How likely the target is to choose a guess, learned from the cycles.

use super::{Kept, Tree, LEVELS};

/// Children of a row whose place has a constant of its own. Later ones share the last.
const ORDERS: usize = 4;
/// A slope for the first child and one for the later ones, and a constant for each
/// level and for each place after the first.
const SIZE: usize = 2 + LEVELS + ORDERS - 1;
/// At temperature 0, Splash's fit over two other models (4250b866,
/// `runtime/model/VerifyBudget.hpp`): the slope of the draft's log odds, then a
/// constant for each level. The place of a child changes nothing.
const GREEDY: [f64; SIZE] = [
    0.7, 0.0, 0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45, 0.0, 0.0, 0.0,
];
/// When sampling, a fit over the guesses of four recorded replies of this model.
const SAMPLED: [f64; SIZE] = [
    0.42, 0.13, 0.30, -0.02, -0.01, -0.10, 0.04, -0.14, 0.01, -0.99, -1.56, -1.96,
];
/// How sure the start is, as variances. Splash's precisions, about 20 guesses each.
const SLOPE: f64 = 1.0 / 50.0;
const CONSTANT: f64 = 1.0 / 4.0;
/// What a guess adds to the variance of its terms, so that old text fades. A term
/// settles where about 4,096 guesses decide it, the number that Splash keeps.
const DRIFT: f64 = 4e-7;

/// A child of a row that the text went through.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Label {
    pub level: usize,
    /// Children drawn before it from the same row.
    pub order: usize,
    /// The draft's odds of the guess, among those left to draw when sampling.
    pub odds: f64,
    pub cap: f64,
    /// Whether the text went on with it.
    pub chosen: bool,
}

/// The logistic model `slope * logit(odds) + constants`, corrected after each guess
/// with the step of a Kalman filter. A cycle costs a few of them.
///
/// At temperature 0 it gives the chance that the target's best token is the guess.
/// When sampling, a guess is drawn first and kept with min(1, p / q), so even an
/// unlikely one is often kept if it is the first, and a later one gets its test only
/// if the target refused all before it. The model then gives the chance of that test.
#[derive(Debug, Clone)]
pub struct Chances {
    sampled: bool,
    terms: [f64; SIZE],
    spread: [[f64; SIZE]; SIZE],
}

fn logit(odds: f64) -> f64 {
    let odds = odds.clamp(1e-6, 1.0 - 1e-6);
    (odds / (1.0 - odds)).ln()
}

impl Chances {
    /// 0 gives every guess the chance that fits a target without draws.
    pub fn new(temperature: f64) -> Self {
        let sampled = temperature > 0.0;
        let mut spread = [[0.0; SIZE]; SIZE];
        for (term, row) in spread.iter_mut().enumerate() {
            row[term] = if term < 2 { SLOPE } else { CONSTANT };
        }
        Self {
            sampled,
            terms: if sampled { SAMPLED } else { GREEDY },
            spread,
        }
    }

    /// Whether a guess has the chance of its own test, given its place.
    pub fn sampled(&self) -> bool {
        self.sampled
    }

    /// The terms of a guess, with their factors.
    fn factors(&self, level: usize, order: usize, odds: f64) -> [f64; SIZE] {
        let order = if self.sampled {
            order.min(ORDERS - 1)
        } else {
            0
        };
        let mut factors = [0.0; SIZE];
        factors[order.min(1)] = logit(odds);
        factors[2 + level] = 1.0;
        if order > 0 {
            factors[1 + LEVELS + order] = 1.0;
        }
        factors
    }

    fn free(&self, factors: &[f64; SIZE]) -> f64 {
        1.0 / (1.0
            + (-self
                .terms
                .iter()
                .zip(factors)
                .map(|(term, factor)| term * factor)
                .sum::<f64>())
            .exp())
    }

    /// The chance that the token after a kept row is this guess, the `order`-th drawn.
    /// The target chooses one token, and `cap` is what the guesses before it left.
    pub fn of(&self, level: usize, order: usize, odds: f64, cap: f64) -> f64 {
        let free = self.free(&self.factors(level, order, odds));
        if self.sampled {
            cap * free
        } else {
            free.min(cap)
        }
    }

    /// Learns from every drawn child of the rows that the text went through.
    pub fn learn(&mut self, tree: &Tree, kept: &Kept) {
        for (&row, &token) in kept.rows.iter().zip(&kept.tokens) {
            let node = &tree.nodes[row];
            // A copied guess that stays leaves no test to the drawn ones.
            if self.sampled
                && node
                    .children
                    .first()
                    .is_some_and(|child| child.copied.is_some() && child.token == token)
            {
                continue;
            }
            for (order, child) in node
                .children
                .iter()
                .filter(|child| child.copied.is_none())
                .enumerate()
            {
                let chosen = child.token == token;
                self.observe(Label {
                    level: node.level,
                    order,
                    odds: child.odds,
                    cap: child.cap,
                    chosen,
                });
                if self.sampled && chosen {
                    break;
                }
            }
        }
    }

    pub fn observe(&mut self, label: Label) {
        let factors = self.factors(label.level, label.order, label.odds);
        let chance = self.free(&factors);
        // Where the cap decides, the guess says nothing about the terms.
        if !self.sampled && chance > label.cap {
            return;
        }
        (0..SIZE)
            .filter(|&term| factors[term] != 0.0)
            .for_each(|term| self.spread[term][term] += DRIFT);
        let reach: [f64; SIZE] = std::array::from_fn(|term| {
            self.spread[term]
                .iter()
                .zip(factors)
                .map(|(own, factor)| own * factor)
                .sum()
        });
        let weight = chance * (1.0 - chance);
        let scale = 1.0
            + weight
                * reach
                    .iter()
                    .zip(factors)
                    .map(|(reach, factor)| reach * factor)
                    .sum::<f64>();
        let miss = f64::from(u8::from(label.chosen)) - chance;
        for term in 0..SIZE {
            self.terms[term] += reach[term] * miss / scale;
            for other in 0..SIZE {
                self.spread[term][other] -= weight * reach[term] * reach[other] / scale;
            }
        }
    }
}
