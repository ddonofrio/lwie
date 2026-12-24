//! What a row costs, and so which rows are worth checking.

use super::Tree;

/// The rows that a pass can be compiled for.
pub const SIZES: [usize; 5] = [1, 2, 4, 8, 16];

/// The numbers a request starts from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Costs {
    /// Milliseconds that a checked row adds to a cycle.
    pub row: f64,
    /// Tokens per millisecond.
    pub rate: f64,
    /// Milliseconds that a pass of each of `SIZES` takes more than the smallest
    /// one that holds the same rows.
    pub sizes: [f64; SIZES.len()],
}

/// What each cycle weighs against the next one. Splash's, about the last 33 cycles.
const DECAY: f64 = 0.97;
/// Cycles that the starting slope is worth, if their rows differ by one.
const START: f64 = 5.0;
/// The most that a cycle counts, as a multiple of what the line expects.
const STALL: f64 = 2.0;
/// Every so many cycles, one takes another number of rows if all took the same.
const EXPLORE: u64 = 32;

/// Decayed sums over cycles of `rows` rows and `time` milliseconds.
#[derive(Debug, Clone, Copy, Default)]
struct Sums {
    cycles: f64,
    rows: f64,
    squares: f64,
    time: f64,
    products: f64,
    tokens: f64,
}

/// Fits `base + row * rows` to the time of the last cycles.
///
/// A row pays when its chance of a token is at least the tokens that a pass makes
/// in the time of the row. That is Splash's rule for experts that stream from the
/// SSD (4250b866, `docs/models.md:1297-1312`).
#[derive(Debug, Clone)]
pub struct Pace {
    costs: Costs,
    repeatable: bool,
    sums: Sums,
    cycles: u64,
    /// For each size, the decayed tokens that its rows gave above their cost.
    gains: [f64; SIZES.len()],
}

impl Pace {
    pub fn new(costs: Costs, repeatable: bool) -> Self {
        Self { costs, repeatable, sums: Sums::default(), cycles: 0, gains: [0.0; SIZES.len()] }
    }

    pub fn repeatable(&self) -> bool {
        self.repeatable
    }

    fn spread(&self) -> f64 {
        let mean = self.sums.rows / self.sums.cycles;
        (self.sums.squares / self.sums.cycles - mean * mean).max(0.0)
    }

    /// Milliseconds of a row.
    pub fn row(&self) -> f64 {
        let sums = &self.sums;
        if self.repeatable || sums.cycles == 0.0 {
            return self.costs.row;
        }
        let shared = sums.products / sums.cycles - sums.rows / sums.cycles * sums.time / sums.cycles;
        let slope = (sums.cycles * shared + START * self.costs.row) / (sums.cycles * self.spread() + START);
        // A cycle without rows takes no less than no time.
        slope.clamp(0.0, sums.time / sums.rows)
    }

    /// Tokens per millisecond.
    pub fn rate(&self) -> f64 {
        if self.repeatable || self.sums.time == 0.0 { self.costs.rate } else { self.sums.tokens / self.sums.time }
    }

    /// The chance from which a row pays.
    pub fn floor(&self) -> f64 {
        self.row() * self.rate()
    }

    /// Without different numbers of rows, the line has no slope of its own.
    fn explores(&self) -> bool {
        !self.repeatable && self.cycles % EXPLORE == EXPLORE - 1 && self.spread() < 1.0
    }

    /// The floor of the next cycle.
    pub fn cut(&self) -> f64 {
        if self.explores() { 0.0 } else { self.floor() }
    }

    /// The size of the next pass, up to `most` rows: the one whose rows gave the
    /// most over the last cycles, less what the size costs by itself. `ahead` has
    /// the chances of guesses that are known already, at least which a row may hold.
    pub fn size(&self, most: usize, ahead: &[f64]) -> usize {
        let holds = |size: &usize| *size <= most.max(1);
        if self.cycles == 0 || self.explores() {
            let other = if self.cycles > 0 && self.sums.rows / self.sums.cycles > 6.0 { 4 } else { 8 };
            return SIZES.into_iter().filter(holds).rfind(|&size| size <= other).unwrap_or(1);
        }
        let floor = self.floor();
        let known = |size: usize| ahead.iter().take(size - 1).map(|chance| (chance - floor).max(0.0)).sum::<f64>();
        let worth = |index: usize| self.gains[index].max(known(SIZES[index])) - self.costs.sizes[index] * self.rate();
        let allowed = SIZES.iter().filter(|size| holds(size)).count();
        let best = (0..allowed).rev().max_by(|&a, &b| worth(a).total_cmp(&worth(b)));
        best.map_or(1, |index| SIZES[index])
    }

    /// Learns from a cycle whose pass had `size` rows.
    pub fn observe(&mut self, tree: &Tree, size: usize, tokens: usize, milliseconds: f64) {
        let floor = self.floor();
        let old = if self.cycles == 0 { 0.0 } else { DECAY };
        for (gain, size) in self.gains.iter_mut().zip(SIZES) {
            let found: f64 = tree.nodes.iter().take(size).skip(1).map(|node| (node.chance - floor).max(0.0)).sum();
            *gain = old * *gain + (1.0 - old) * found;
        }
        self.cycles += 1;
        if self.repeatable || !(milliseconds > 0.0 && milliseconds.is_finite()) {
            return;
        }
        let rows = tree.rows as f64;
        let own = SIZES.iter().position(|&own| own == size).map_or(0.0, |index| self.costs.sizes[index]);
        let mut time = (milliseconds - own).max(0.0);
        if self.sums.cycles > 0.0 {
            let mean = self.sums.time / self.sums.cycles;
            let line = mean + self.row() * (rows - self.sums.rows / self.sums.cycles);
            time = time.min(STALL * line.max(mean));
        }
        let sums = &mut self.sums;
        let terms = [
            (&mut sums.cycles, 1.0), (&mut sums.rows, rows), (&mut sums.squares, rows * rows),
            (&mut sums.time, time), (&mut sums.products, rows * time), (&mut sums.tokens, tokens as f64),
        ];
        for (sum, term) in terms {
            *sum = DECAY * *sum + term;
        }
    }
}
