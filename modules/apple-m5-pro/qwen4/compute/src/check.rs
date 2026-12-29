//! Compares the output of a kernel with the scalar result.

use std::fmt;

/// Both errors are over the root mean square of the expected values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Difference {
    /// The root mean square of the differences.
    pub mean: f64,
    pub largest: f64,
}

/// A missing or a non-finite value gives an infinite difference.
pub fn difference(expected: &[f32], found: &[f32]) -> Difference {
    if expected.len() != found.len() || expected.iter().chain(found).any(|value| !value.is_finite())
    {
        return Difference {
            mean: f64::INFINITY,
            largest: f64::INFINITY,
        };
    }
    let mean = |sum: f64| (sum / expected.len().max(1) as f64).sqrt();
    let size = mean(expected.iter().map(|&value| f64::from(value).powi(2)).sum());
    let (mut squares, mut largest) = (0.0, 0.0_f64);
    for (&expected, &found) in expected.iter().zip(found) {
        let error = (f64::from(expected) - f64::from(found)).abs();
        squares += error * error;
        largest = largest.max(error);
    }
    // Zeros have no size to compare with, so only zeros agree with them.
    let over = |error: f64| if error == 0.0 { 0.0 } else { error / size };
    Difference {
        mean: over(mean(squares)),
        largest: over(largest),
    }
}

/// The largest error over the bound of its value. Infinite when a value is missing
/// or not finite.
pub fn largest_share(expected: &[f32], found: &[f32], bounds: &[f32]) -> f64 {
    if expected.len() != found.len() || expected.len() != bounds.len() {
        return f64::INFINITY;
    }
    expected
        .iter()
        .zip(found)
        .zip(bounds)
        .map(|((&expected, &found), &bound)| {
            let error = (f64::from(expected) - f64::from(found)).abs();
            let share = if error == 0.0 {
                0.0
            } else {
                error / f64::from(bound)
            };
            if share.is_nan() {
                f64::INFINITY
            } else {
                share
            }
        })
        .fold(0.0, f64::max)
}

/// Whether the `count` largest values of each row of `width` are the same in both.
/// Returns how far `expected` puts a value that `found` leaves out above one that
/// it takes in, over what chance explains: six standard deviations of the
/// difference of two errors of the row. Values closer than that are ties.
pub fn best_share(width: usize, count: usize, expected: &[f32], found: &[f32]) -> f64 {
    let finite = expected.iter().chain(found).all(|value| value.is_finite());
    if expected.len() != found.len()
        || expected.is_empty()
        || !expected.len().is_multiple_of(width)
        || !finite
    {
        return f64::INFINITY;
    }
    let best = |row: &[f32]| {
        let mut order: Vec<_> = (0..row.len()).collect();
        order.sort_unstable_by(|&a, &b| row[b].total_cmp(&row[a]));
        order.truncate(count);
        order
    };
    expected
        .chunks_exact(width)
        .zip(found.chunks_exact(width))
        .map(|(expected, found)| {
            let (right, taken) = (best(expected), best(found));
            let out = right
                .iter()
                .filter(|at| !taken.contains(at))
                .map(|&at| f64::from(expected[at]))
                .fold(f64::NEG_INFINITY, f64::max);
            let within = taken
                .iter()
                .filter(|at| !right.contains(at))
                .map(|&at| f64::from(expected[at]))
                .fold(f64::INFINITY, f64::min);
            // Also when both have the same values.
            if out <= within {
                return 0.0;
            }
            let squares: f64 = expected
                .iter()
                .zip(found)
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                .sum();
            (out - within) / (6.0 * (2.0 * squares / width as f64).sqrt())
        })
        .fold(0.0, f64::max)
}

#[derive(Debug, Clone, PartialEq)]
struct Row {
    name: String,
    values: usize,
    limit: f64,
    /// What the largest error may be, when the limit is one of the mean.
    most: Option<f64>,
    /// The largest error over the bound of its own value, for a comparison with bounds.
    share: Option<f64>,
    difference: Difference,
    /// Set when the output has to equal bit for bit.
    same_bits: Option<bool>,
}

impl Row {
    fn passed(&self) -> bool {
        let Difference { mean, largest } = self.difference;
        self.values > 0
            && self.same_bits != Some(false)
            && match (self.most, self.share) {
                (None, None) => largest <= self.limit,
                (most, share) => {
                    mean <= self.limit
                        && most.is_none_or(|most| largest <= most)
                        && share.is_none_or(|share| share <= 1.0)
                }
            }
    }
}

/// The outputs that a check has compared, one line for each.
#[derive(Debug, Default)]
pub struct Report(Vec<Row>);

impl Report {
    /// Compares one output. It passes when its largest error is within `limit`,
    /// and a limit of zero asks for equal values.
    pub fn compare(
        &mut self,
        name: impl Into<String>,
        limit: f64,
        expected: &[f32],
        found: &[f32],
    ) {
        let difference = difference(expected, found);
        self.0.push(Row {
            name: name.into(),
            values: expected.len(),
            limit,
            most: None,
            share: None,
            difference,
            same_bits: None,
        });
    }

    /// Compares an output of a kernel that rounds its input. It passes when the
    /// root mean square of its errors is within `limit` and none is above ten
    /// times that, which a value from a wrong place is.
    pub fn compare_rounded(
        &mut self,
        name: impl Into<String>,
        limit: f64,
        expected: &[f32],
        found: &[f32],
    ) {
        let difference = difference(expected, found);
        self.0.push(Row {
            name: name.into(),
            values: expected.len(),
            limit,
            most: Some(10.0 * limit),
            share: None,
            difference,
            same_bits: None,
        });
    }

    /// As `compare_rounded`, for the rows of `width` values of many tokens. A few tokens
    /// carry the rounding much further than the others, so ten times the limit holds for
    /// the root mean square of each token's row, and not for its single values. A row
    /// from a wrong place is off by more than its own size. A second line holds each
    /// single value to the size of its row, which rounding does not reach.
    pub fn compare_tokens(
        &mut self,
        name: impl Into<String>,
        limit: f64,
        width: usize,
        expected: &[f32],
        found: &[f32],
    ) {
        let name = name.into();
        let (mut furthest, mut stray) = (0.0_f64, 0.0_f64);
        for (expected, found) in expected.chunks(width).zip(found.chunks(width)) {
            let Difference { mean, largest } = difference(expected, found);
            (furthest, stray) = (furthest.max(mean), stray.max(largest));
        }
        let whole = difference(expected, found);
        let one = Difference {
            largest: stray,
            ..whole
        };
        self.0.push(Row {
            name: name.clone(),
            values: expected.len(),
            limit,
            most: Some(10.0 * limit),
            share: None,
            difference: Difference {
                largest: furthest,
                ..whole
            },
            same_bits: None,
        });
        self.0.push(Row {
            name: format!("{name}, one value"),
            values: expected.len(),
            limit: 1.0,
            most: None,
            share: None,
            difference: one,
            same_bits: None,
        });
    }

    /// As `compare_rounded`, but each error has a bound of its own, `bounds`, in
    /// place of one for all. What rounding does to a sum grows with the sizes of its
    /// terms, so a large value or one whose terms cancel has a larger error.
    pub fn compare_bounded(
        &mut self,
        name: impl Into<String>,
        limit: f64,
        expected: &[f32],
        found: &[f32],
        bounds: &[f32],
    ) {
        let share = largest_share(expected, found, bounds);
        let difference = difference(expected, found);
        self.0.push(Row {
            name: name.into(),
            values: expected.len(),
            limit,
            most: None,
            share: Some(share),
            difference,
            same_bits: None,
        });
    }

    /// Compares the `count` largest values of each row of `width`, as `best_share`
    /// does. It sees one wrong score that the mean of a wide row hides.
    pub fn compare_best(
        &mut self,
        name: impl Into<String>,
        width: usize,
        count: usize,
        expected: &[f32],
        found: &[f32],
    ) {
        let share = best_share(width, count, expected, found);
        let difference = difference(expected, found);
        self.0.push(Row {
            name: name.into(),
            values: expected.len(),
            limit: f64::INFINITY,
            most: None,
            share: Some(share),
            difference,
            same_bits: None,
        });
    }

    /// Compares one output bit for bit, so zeros of another sign differ too.
    pub fn equal_bits(&mut self, name: impl Into<String>, expected: &[f32], found: &[f32]) {
        let same = expected.len() == found.len()
            && expected
                .iter()
                .zip(found)
                .all(|(expected, found)| expected.to_bits() == found.to_bits());
        self.compare(name, 0.0, expected, found);
        self.0.last_mut().expect("a row was added").same_bits = Some(same);
    }

    /// Whether every output is within its limit. A report without outputs fails.
    pub fn passed(&self) -> bool {
        !self.0.is_empty() && self.0.iter().all(Row::passed)
    }
}

impl fmt::Display for Report {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            out,
            "{:<32} {:>10} {:>9} {:>9} {:>9} {:>6}",
            "output", "values", "rms", "largest", "limit", "share"
        )?;
        for row in &self.0 {
            let Difference { mean, largest } = row.difference;
            let verdict = if row.passed() { "" } else { "  FAILED" };
            // The largest error over the bound of its value, where values have one.
            let share = row.share.map_or("-".into(), |share| format!("{share:.2}"));
            writeln!(
                out,
                "{:<32} {:>10} {mean:>9.1e} {largest:>9.1e} {:>9.1e} {share:>6}{verdict}",
                row.name, row.values, row.limit
            )?;
        }
        if self.0.is_empty() {
            writeln!(out, "No output was compared")?;
        }
        Ok(())
    }
}
