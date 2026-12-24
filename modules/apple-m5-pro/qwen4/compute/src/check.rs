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
    if expected.len() != found.len() || expected.iter().chain(found).any(|value| !value.is_finite()) {
        return Difference { mean: f64::INFINITY, largest: f64::INFINITY };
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
    Difference { mean: over(mean(squares)), largest: over(largest) }
}

#[derive(Debug, Clone, PartialEq)]
struct Row {
    name: String,
    values: usize,
    limit: f64,
    /// What the largest error may be, when the limit is one of the mean.
    most: Option<f64>,
    difference: Difference,
    /// Set when the output has to equal bit for bit.
    same_bits: Option<bool>,
}

impl Row {
    fn passed(&self) -> bool {
        let Difference { mean, largest } = self.difference;
        self.values > 0 && match self.most {
            None => largest <= self.limit,
            Some(most) => mean <= self.limit && largest <= most,
        }
        self.values > 0 && self.same_bits != Some(false) && self.difference.largest <= self.limit
    }
}

/// The outputs that a check has compared, one line for each.
#[derive(Debug, Default)]
pub struct Report(Vec<Row>);

impl Report {
    /// Compares one output. It passes when its largest error is within `limit`,
    /// and a limit of zero asks for equal values.
    pub fn compare(&mut self, name: impl Into<String>, limit: f64, expected: &[f32], found: &[f32]) {
        let difference = difference(expected, found);
        self.0.push(Row { name: name.into(), values: expected.len(), limit, most: None, difference });
    }

    /// Compares an output of a kernel that rounds its input. It passes when the
    /// root mean square of its errors is within `limit` and none is above ten
    /// times that, which a value from a wrong place is.
    pub fn compare_rounded(&mut self, name: impl Into<String>, limit: f64, expected: &[f32], found: &[f32]) {
        let difference = difference(expected, found);
        self.0.push(Row { name: name.into(), values: expected.len(), limit, most: Some(10.0 * limit), difference });
        self.0.push(Row { name: name.into(), values: expected.len(), limit, difference, same_bits: None });
    }

    /// Compares one output bit for bit, so zeros of another sign differ too.
    pub fn equal_bits(&mut self, name: impl Into<String>, expected: &[f32], found: &[f32]) {
        let same = expected.len() == found.len()
            && expected.iter().zip(found).all(|(expected, found)| expected.to_bits() == found.to_bits());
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
        writeln!(out, "{:<32} {:>10} {:>9} {:>9} {:>9}", "output", "values", "rms", "largest", "limit")?;
        for row in &self.0 {
            let Difference { mean, largest } = row.difference;
            let verdict = if row.passed() { "" } else { "  FAILED" };
            writeln!(out, "{:<32} {:>10} {mean:>9.1e} {largest:>9.1e} {:>9.1e}{verdict}", row.name, row.values, row.limit)?;
        }
        if self.0.is_empty() {
            writeln!(out, "No output was compared")?;
        }
        Ok(())
    }
}
