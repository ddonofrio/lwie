//! What a row costs, and so which rows are worth checking.

use super::{Tree, ROWS};

/// The rows that a pass can be compiled for.
pub const SIZES: [usize; 5] = [1, 2, 4, 8, 16];

/// The numbers a request starts from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Costs {
    /// Milliseconds of a pass, by its rows less one. Only the differences count.
    pub pass: [f64; ROWS],
    /// Tokens per millisecond.
    pub rate: f64,
    /// Milliseconds that a pass of each of `SIZES` takes more than the smallest
    /// one that holds the same rows.
    pub sizes: [f64; SIZES.len()],
}

impl Costs {
    /// Trees over a code text on the Mac mini, with almost every expert in memory
    /// (`.agents/investigations/qwen4-40.md`), and the rate that the replay of issue
    /// #121 gives with them.
    pub const MEASURED: Self = Self {
        pass: [12.9, 15.1, 17.7, 19.1, 20.4, 21.3, 22.0, 22.5, 24.9, 25.5, 26.3, 26.7, 27.4, 28.0, 28.5, 28.9],
        rate: 0.11,
        sizes: [0.0; SIZES.len()],
    };

    /// Every row takes the same time.
    pub fn line(row: f64, rate: f64) -> Self {
        Self { pass: std::array::from_fn(|index| row * index as f64), rate, sizes: [0.0; SIZES.len()] }
    }
}

/// What each cycle weighs against the next one. Splash's, about the last 33 cycles.
const DECAY: f64 = 0.97;
/// Rows are worth checking somewhat below the rate of the cycles. In the replay of
/// issue #121 this share gives as much speed as any, with and without misses.
const RATE_SHARE: f64 = 0.9;
/// Cycles that the starting factor is worth, if their passes differ by a millisecond.
const START: f64 = 10.0;
/// The most that a cycle counts, as a multiple of what the line expects.
const STALL: f64 = 2.0;
/// Every so many cycles, one takes another number of rows if all took the same.
const EXPLORE: u64 = 32;

/// Decayed sums over cycles that took `time` milliseconds, with passes of `pass`
/// milliseconds by the table.
#[derive(Debug, Clone, Copy, Default)]
struct Sums {
    cycles: f64,
    pass: f64,
    squares: f64,
    time: f64,
    products: f64,
    tokens: f64,
}

/// Fits `base + factor * pass` to the time of the last cycles, where `pass` is the
/// table's time for their rows.
///
/// A row pays when its chance of a token is at least the tokens that a cycle makes in
/// the time that this row adds. That is Splash's rule for experts that stream from
/// the SSD (4250b866, `docs/models.md:1297-1312`), with a table in place of a line.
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

    fn spread(&self) -> f64 {
        let mean = self.sums.pass / self.sums.cycles;
        (self.sums.squares / self.sums.cycles - mean * mean).max(0.0)
    }

    /// How much longer the cycles take for a row than the table says.
    pub fn factor(&self) -> f64 {
        let sums = &self.sums;
        if self.repeatable || sums.cycles == 0.0 {
            return 1.0;
        }
        let shared = sums.products / sums.cycles - sums.pass / sums.cycles * sums.time / sums.cycles;
        let slope = (sums.cycles * shared + START) / (sums.cycles * self.spread() + START);
        // A cycle without rows takes no less than no time.
        if sums.pass > 0.0 { slope.clamp(0.0, sums.time / sums.pass) } else { slope.max(0.0) }
    }

    /// Tokens per millisecond.
    pub fn rate(&self) -> f64 {
        if self.repeatable || self.sums.time == 0.0 { self.costs.rate } else { RATE_SHARE * self.sums.tokens / self.sums.time }
    }

    /// The chance from which each row pays. The first is always there.
    pub fn floors(&self) -> [f64; ROWS] {
        let (pass, value) = (&self.costs.pass, self.factor() * self.rate());
        std::array::from_fn(|row| if row == 0 { 0.0 } else { value * (pass[row] - pass[row - 1]) })
    }

    /// Without different numbers of rows, the fit has no factor of its own.
    fn explores(&self) -> bool {
        !self.repeatable && self.cycles % EXPLORE == EXPLORE - 1 && self.spread() < 1.0
    }

    /// The floors of the next cycle.
    pub fn cut(&self) -> [f64; ROWS] {
        if self.explores() { [0.0; ROWS] } else { self.floors() }
    }

    /// The size of the next pass, up to `most` rows: the one whose rows gave the
    /// most over the last cycles, less what the size costs by itself.
    pub fn size(&self, most: usize) -> usize {
        let holds = |size: &usize| *size <= most.max(1);
        if self.cycles == 0 || self.explores() {
            let other = if self.cycles > 0 && self.sums.pass / self.sums.cycles > self.costs.pass[5] { 4 } else { 8 };
            return SIZES.into_iter().filter(holds).rfind(|&size| size <= other).unwrap_or(1);
        }
        let worth = |index: usize| self.gains[index] - self.costs.sizes[index] * self.rate();
        let allowed = SIZES.iter().filter(|size| holds(size)).count();
        let best = (0..allowed).rev().max_by(|&a, &b| worth(a).total_cmp(&worth(b)));
        best.map_or(1, |index| SIZES[index])
    }

    /// Learns from a cycle whose pass had `size` rows.
    pub fn observe(&mut self, tree: &Tree, size: usize, tokens: usize, milliseconds: f64) {
        let floors = self.floors();
        let old = if self.cycles == 0 { 0.0 } else { DECAY };
        for (gain, size) in self.gains.iter_mut().zip(SIZES) {
            let found: f64 = tree.nodes.iter().zip(&floors).take(size).skip(1)
                .map(|(node, floor)| node.chance - floor).take_while(|&gain| gain >= 0.0).sum();
            *gain = old * *gain + (1.0 - old) * found;
        }
        self.cycles += 1;
        if self.repeatable || !(milliseconds > 0.0 && milliseconds.is_finite()) {
            return;
        }
        let pass = self.costs.pass[tree.rows - 1];
        let own = SIZES.iter().position(|&own| own == size).map_or(0.0, |index| self.costs.sizes[index]);
        let mut time = (milliseconds - own).max(0.0);
        if self.sums.cycles > 0.0 {
            let mean = self.sums.time / self.sums.cycles;
            let line = mean + self.factor() * (pass - self.sums.pass / self.sums.cycles);
            time = time.min(STALL * line.max(mean));
        }
        let sums = &mut self.sums;
        let terms = [
            (&mut sums.cycles, 1.0), (&mut sums.pass, pass), (&mut sums.squares, pass * pass),
            (&mut sums.time, time), (&mut sums.products, pass * time), (&mut sums.tokens, tokens as f64),
        ];
        for (sum, term) in terms {
            *sum = DECAY * *sum + term;
        }
    }
}
