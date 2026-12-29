//! Cheaper forms of the prediction block, to score its guesses before a build.
//!
//! The target tests every guess, so a coarse block changes how many guesses stay
//! and never the text.

use super::blocks::{softmax, Place, Stored};
use super::draft::{streams_before, DraftStep};
use super::{invalid, KeyValues, Reference};
use std::io;

/// What the block runs. `Form::default()` is the whole block.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Form {
    /// Routed experts of a row, the model's number by default. The shared expert always runs.
    pub experts: Option<usize>,
    /// The experts in memory, all by default.
    pub present: Option<Vec<bool>>,
    /// Whether the best experts in memory take the places of those that are not there.
    /// Without it they are left out.
    pub refill: bool,
    /// Whether the experts left out keep their share, so that the others add less.
    pub hold: bool,
    /// Whether the routed experts are read as if they were stored in Q4_K.
    pub coarse: bool,
}

impl Form {
    /// The experts that run for one row, best first, and their weights.
    pub(super) fn choose(
        &self,
        scores: &[f32],
        order: Vec<usize>,
        used: usize,
    ) -> (Vec<usize>, Vec<f32>) {
        let present = |expert: &usize| self.present.as_ref().is_none_or(|present| present[*expert]);
        let count = self.experts.unwrap_or(used);
        let named: Vec<_> = if self.refill {
            order.into_iter().filter(present).take(count).collect()
        } else {
            order
                .into_iter()
                .take(if self.hold { used } else { count })
                .collect()
        };
        let runs = |(place, expert): &(usize, usize)| *place < count && present(expert);
        let shares = |experts: &[usize]| {
            let mut weights: Vec<_> = experts.iter().map(|&expert| scores[expert]).collect();
            softmax(&mut weights);
            weights
        };
        let run: Vec<_> = named.iter().copied().enumerate().filter(runs).collect();
        let experts: Vec<_> = run.iter().map(|(_, expert)| *expert).collect();
        let weights = if self.hold {
            let all = shares(&named);
            run.iter().map(|(place, _)| all[*place]).collect()
        } else {
            shares(&experts)
        };
        (experts, weights)
    }
}

impl Reference<'_> {
    /// Runs a form of the prediction block over every row of a text. `sees` gives
    /// the positions, in order and up to its own, whose keys a row reads.
    /// `residual` is that of a run of the same tokens.
    pub fn opinion(
        &self,
        tokens: &[u32],
        residual: &[f32],
        key_values: KeyValues,
        form: &Form,
        sees: impl Fn(usize) -> Vec<usize>,
    ) -> io::Result<DraftStep> {
        let wide = self.config.width * self.config.streams;
        if residual.len() != tokens.len() * wide {
            return Err(invalid(format!(
                "{} residual values do not fit {} tokens",
                residual.len(),
                tokens.len()
            )));
        }
        let places: Vec<_> = (0..tokens.len())
            .map(|position| Place {
                position,
                drafted: Vec::new(),
            })
            .collect();
        let seen: Vec<_> = (0..tokens.len()).map(sees).collect();
        if seen
            .iter()
            .enumerate()
            .any(|(row, seen)| seen.is_empty() || seen.iter().any(|&position| position > row))
        {
            return Err(invalid(
                "A row has to see a position, and none after its own".into(),
            ));
        }
        self.predict(
            tokens,
            &streams_before(residual, wide),
            &mut Stored::default(),
            &places,
            (1..=tokens.len()).collect(),
            key_values,
            form,
            Some(seen),
        )
    }

    /// The scores of some tokens for one row of `hidden`.
    pub fn token_scores(&self, hidden: &[f32], tokens: &[u32]) -> io::Result<Vec<f32>> {
        tokens
            .iter()
            .map(|&token| {
                let mut weights = vec![0.0; hidden.len()];
                self.weights
                    .rows(self.trunk.output, token as usize, &mut weights)?;
                Ok(super::weights::dot(&weights, hidden))
            })
            .collect()
    }
}

const BLOCK: usize = 32;
const LEVELS: f32 = 15.0;
const SCALES: f32 = 63.0;

/// Rounds a row as Q4_K stores it: 4-bit codes over blocks of 32 values, whose
/// scales and lowest values have 6 bits over 256. The search for a block's scale
/// is that of llama.cpp's encoder in kind, and not bit for bit.
pub fn round_to_q4(row: &mut [f32]) {
    for group in row.chunks_mut(8 * BLOCK) {
        let fits: Vec<_> = group.chunks(BLOCK).map(fit).collect();
        let highest =
            |pick: fn(&(f32, f32)) -> f32| fits.iter().map(pick).fold(0.0, f32::max) / SCALES;
        let (scale_step, low_step) = (highest(|fit| fit.0), highest(|fit| fit.1));
        let coded = |value: f32, step: f32| {
            if step == 0.0 {
                0.0
            } else {
                (value / step).round_ties_even() * step
            }
        };
        for (values, (scale, low)) in group.chunks_mut(BLOCK).zip(&fits) {
            let (scale, low) = (coded(*scale, scale_step), coded(*low, low_step));
            for value in values {
                *value = if scale == 0.0 {
                    -low
                } else {
                    ((*value + low) / scale)
                        .round_ties_even()
                        .clamp(0.0, LEVELS)
                        * scale
                        - low
                };
            }
        }
    }
}

/// The scale of a block, and how far its lowest code lies below zero.
fn fit(values: &[f32]) -> (f32, f32) {
    let lowest = values.iter().copied().fold(0.0_f32, f32::min);
    let highest = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if highest <= lowest {
        return (0.0, -lowest);
    }
    let size = (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32).sqrt();
    let mut best = ((highest - lowest) / LEVELS, -lowest);
    let mut least = f32::INFINITY;
    for step in 0..=20 {
        let inverse = (LEVELS - 1.0 + 0.1 * step as f32) / (highest - lowest);
        let code = |value: f32| {
            ((value - lowest) * inverse)
                .round_ties_even()
                .clamp(0.0, LEVELS)
        };
        // Weighted least squares of `value = scale × code - low`.
        let (mut w, mut l, mut l2, mut x, mut xl) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &value in values {
            let (weight, code) = (size + value.abs(), code(value));
            (w, l, l2) = (w + weight, l + weight * code, l2 + weight * code * code);
            (x, xl) = (x + weight * value, xl + weight * value * code);
        }
        let area = w * l2 - l * l;
        if area <= 0.0 {
            continue;
        }
        let (mut scale, mut low) = ((w * xl - x * l) / area, (l * xl - l2 * x) / area);
        if low < 0.0 {
            (scale, low) = (xl / l2, 0.0);
        }
        let error = values
            .iter()
            .map(|&value| (size + value.abs()) * (scale * code(value) - low - value).powi(2))
            .sum();
        if error < least {
            (best, least) = ((scale, low), error);
        }
    }
    best
}
