//! Guesses copied from earlier in the text, and how likely the target is to take them.

use super::{Kept, Lookup, Tree, ROWS};

/// The tokens that may follow the text, because they followed its last tokens before.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Copied {
    /// Tokens of the match.
    pub length: usize,
    pub tokens: Vec<u32>,
}

/// What the draft thinks of a copied token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    /// It is the best candidate of its level.
    Best,
    Candidate,
    Absent,
    /// The draft has no candidates there.
    Unknown,
}

const LENGTHS: usize = 6;
const DEPTHS: usize = 6;
const AGREEMENTS: usize = 4;

/// Splash's table (4250b866, `runtime/model/LookupProposals.hpp:126-172`), by the
/// length of the match (3, 4 to 7, 8 to 15, 16 to 31, 32 to 63, 64), the place of
/// the token (0, 1, 2 to 3, 4 to 7, 8 to 15) and the agreement. It is a fit over
/// 161,360 copied tokens of two other models at temperature 0.
const START: [[[f64; AGREEMENTS]; DEPTHS]; LENGTHS] = [
    [
        [0.966, 0.214, 0.125, 0.648],
        [0.973, 0.307, 0.232, 0.709],
        [0.980, 0.516, 0.559, 0.787],
        [0.979, 0.652, 0.732, 0.830],
        [0.973, 0.569, 0.551, 0.856],
        [0.979, 0.634, 0.617, 0.911],
    ],
    [
        [0.975, 0.249, 0.153, 0.749],
        [0.980, 0.349, 0.276, 0.798],
        [0.985, 0.564, 0.614, 0.857],
        [0.984, 0.694, 0.775, 0.888],
        [0.980, 0.616, 0.607, 0.906],
        [0.984, 0.678, 0.670, 0.943],
    ],
    [
        [0.981, 0.307, 0.163, 0.812],
        [0.985, 0.419, 0.292, 0.851],
        [0.989, 0.634, 0.633, 0.897],
        [0.988, 0.753, 0.789, 0.920],
        [0.985, 0.682, 0.626, 0.933],
        [0.989, 0.738, 0.688, 0.960],
    ],
    [
        [0.987, 0.327, 0.220, 0.867],
        [0.990, 0.441, 0.374, 0.896],
        [0.992, 0.655, 0.714, 0.929],
        [0.992, 0.770, 0.844, 0.946],
        [0.990, 0.702, 0.708, 0.955],
        [0.992, 0.756, 0.761, 0.973],
    ],
    [
        [0.995, 0.648, 0.439, 0.935],
        [0.996, 0.750, 0.624, 0.950],
        [0.997, 0.878, 0.874, 0.967],
        [0.997, 0.927, 0.937, 0.975],
        [0.996, 0.899, 0.871, 0.979],
        [0.997, 0.921, 0.898, 0.988],
    ],
    [
        [0.999, 0.955, 0.859, 0.993],
        [1.000, 0.972, 0.928, 0.995],
        [1.000, 0.988, 0.982, 0.997],
        [1.000, 0.993, 0.992, 0.997],
        [1.000, 0.990, 0.981, 0.998],
        [1.000, 0.993, 0.986, 0.999],
    ],
];
/// When sampling, the share of copied tokens that the target drew after a kept parent,
/// by length and place: four sampled replies of this model, 40,000 tokens, before
/// any of them falls into a loop. Few tokens stand behind the matches of 16 and more.
const SAMPLED: [[f64; DEPTHS]; LENGTHS] = [
    [0.36, 0.48, 0.54, 0.64, 0.74, 0.74],
    [0.50, 0.57, 0.63, 0.68, 0.83, 0.83],
    [0.70, 0.72, 0.75, 0.82, 0.89, 0.89],
    [0.87, 0.89, 0.90, 0.95, 0.95, 0.95],
    [0.97, 0.97, 0.97, 0.96, 0.96, 0.96],
    [0.99, 0.98, 0.98, 0.99, 0.99, 0.99],
];

/// Guesses that the table counts as, and guesses after which one counts half
/// (Splash, `LookupProposals.hpp:173-184`).
const WEIGHT: f64 = 4.0;
const HALF: f64 = 4096.0;

/// What a trial of a copy weighs against the ones before it.
const PART: f64 = 0.25;
/// A match of this length shows by itself that the text repeats.
const SURE: usize = 16;

/// Finds the copied guesses of each cycle, and none while the text does not repeat.
///
/// Copies are tried against the text as it grows, whether they were guesses or not.
/// So a reply without repetition pays for no row, and one that starts to repeat
/// shows it before any copied guess is checked.
#[derive(Debug, Clone, Default)]
pub struct Copier {
    lookup: Lookup,
    /// The tokens of the text when a copy was made, and the copy.
    trial: Option<(usize, Vec<u32>)>,
}

impl Copier {
    /// The copied guesses after `text`, from a match of at least `shortest` tokens,
    /// once a trial gives `trust` tokens on average.
    pub fn read(
        &mut self,
        text: &[u32],
        (shortest, trust): (usize, f64),
        copies: &mut Copies,
    ) -> Copied {
        if let Some((start, tokens)) = &self.trial {
            let since = &text[*start..];
            let right = tokens
                .iter()
                .zip(since)
                .take_while(|(copied, token)| copied == token)
                .count();
            if right == tokens.len() || right < since.len() {
                copies.tried(right);
                self.trial = None;
            }
        }
        let Some(found) = self
            .lookup
            .read(text)
            .filter(|found| found.length >= shortest)
        else {
            return Copied::default();
        };
        let copied = Copied {
            length: found.length,
            tokens: found.copy(text, ROWS - 1),
        };
        self.trial
            .get_or_insert_with(|| (text.len(), copied.tokens.clone()));
        if copies.run >= trust || found.length >= SURE {
            copied
        } else {
            Copied::default()
        }
    }
}

/// The place of `value` among 1, 2 to 3, 4 to 7 and so on, up to `most` places.
fn doubling(value: usize, most: usize) -> usize {
    (usize::BITS - value.leading_zeros())
        .saturating_sub(1)
        .min(most as u32 - 1) as usize
}

#[derive(Debug, Clone, Copy, Default)]
struct Count {
    taken: f64,
    seen: f64,
}

/// The chance of a copied token after its parent was kept: the table, corrected by
/// what the target did with the ones before.
#[derive(Debug, Clone)]
pub struct Copies {
    start: [[[f64; AGREEMENTS]; DEPTHS]; LENGTHS],
    counts: [[[Count; AGREEMENTS]; DEPTHS]; LENGTHS],
    /// Tokens that a copy had right in a row, as an average of the last trials.
    run: f64,
}

impl Copies {
    /// 0 gives Splash's table, and more the shares of sampled replies that repeat little.
    /// What the draft says shifts the log odds as in Splash's table.
    pub fn new(temperature: f64) -> Self {
        let logit =
            |share: f64| (share.clamp(0.001, 0.999) / (1.0 - share.clamp(0.001, 0.999))).ln();
        let mut start = START;
        if temperature > 0.0 {
            for (row, shares) in start
                .as_flattened_mut()
                .iter_mut()
                .zip(SAMPLED.as_flattened())
            {
                let shift = logit(*shares) - logit(row[Agreement::Unknown as usize]);
                *row = row.map(|share| 1.0 / (1.0 + (-logit(share) - shift).exp()));
            }
        }
        Self {
            start,
            counts: Default::default(),
            run: 0.0,
        }
    }

    fn place(length: usize, level: usize) -> (usize, usize) {
        let depth = if level == 0 {
            0
        } else {
            1 + doubling(level, DEPTHS - 1)
        };
        (doubling(length, LENGTHS + 1).saturating_sub(1), depth)
    }

    /// For a match of `length` tokens, and `level` copied tokens before this one.
    pub fn of(&self, length: usize, level: usize, agreement: Agreement) -> f64 {
        let (length, depth) = Self::place(length, level);
        let count = &self.counts[length][depth][agreement as usize];
        (count.taken + WEIGHT * self.start[length][depth][agreement as usize])
            / (count.seen + WEIGHT)
    }

    /// Learns that a copy was right for `tokens` tokens in a row.
    pub fn tried(&mut self, tokens: usize) {
        self.run += PART * (tokens as f64 - self.run);
    }

    /// The chance of each copied token with all before it, while the draft is unknown.
    pub fn ahead(&self, copied: &Copied) -> Vec<f64> {
        (0..copied.tokens.len())
            .scan(1.0, |path, level| {
                *path *= self.of(copied.length, level, Agreement::Unknown);
                Some(*path)
            })
            .collect()
    }

    /// Learns from the copied child of every row that the text went through.
    pub fn learn(&mut self, tree: &Tree, kept: &Kept) {
        for (&row, &token) in kept.rows.iter().zip(&kept.tokens) {
            let node = &tree.nodes[row];
            let Some((child, agreement)) = node
                .children
                .first()
                .and_then(|child| Some((child, child.copied?)))
            else {
                return;
            };
            self.observe(tree.matched, node.level, agreement, child.token == token);
        }
    }

    pub fn observe(&mut self, length: usize, level: usize, agreement: Agreement, taken: bool) {
        let fade = (-1.0 / HALF).exp2();
        for count in self.counts.as_flattened_mut().as_flattened_mut() {
            count.taken *= fade;
            count.seen *= fade;
        }
        let (length, depth) = Self::place(length, level);
        let known = (agreement != Agreement::Unknown).then_some(agreement);
        for agreement in known.into_iter().chain([Agreement::Unknown]) {
            let count = &mut self.counts[length][depth][agreement as usize];
            count.taken += f64::from(u8::from(taken));
            count.seen += 1.0;
        }
    }
}
