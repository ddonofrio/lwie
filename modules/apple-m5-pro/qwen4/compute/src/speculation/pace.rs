//! What a row costs, and so which rows are worth checking.

use super::{Tree, ROWS};

/// The rows that a pass can be compiled for.
pub const SIZES: [usize; 5] = [1, 2, 4, 8, 16];

/// The numbers a request starts from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Costs {
    /// Milliseconds of a cycle, by the rows of its pass less one. Only the differences
    /// count.
    pub pass: [f64; ROWS],
    /// Milliseconds that a row takes more than `pass` says, without a sibling before
    /// it and with one. A second child of a row shares more experts with the rows
    /// before it than a deeper row does.
    pub alone: [f64; ROWS],
    pub beside: [f64; ROWS],
    /// Tokens per millisecond.
    pub rate: f64,
    /// Milliseconds that a pass of each of `SIZES` takes more than the smallest
    /// one that holds the same rows.
    pub sizes: [f64; SIZES.len()],
}

impl Costs {
    /// Whole cycles on the Mac mini with the experts that they missed: medians by their
    /// rows, from 17,659 cycles up to 8 rows and from a few for each size above
    /// (`benchmarks/results/qwen4-speculation`). By the replay of issue #121 they choose
    /// better rows than the times of passes alone. It also models the first rate, and
    /// what a row takes beside a sibling (`.agents/investigations/qwen4-40.md`).
    pub const MEASURED: Self = Self {
        pass: [13.67, 15.12, 16.22, 17.04, 18.00, 18.68, 19.45, 20.64, 22.4, 22.9, 23.5, 23.6, 23.9, 24.5, 24.9, 25.4],
        alone: [0.0, 0.0, 0.0, 0.186, 0.186, 0.0, 0.223, 0.224, 0.224, 0.224, 0.224, 0.224, 0.224, 0.224, 0.224, 0.224],
        beside: [0.0, 0.0, -0.151, 0.0, 0.0, -0.22, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        rate: 0.14,
        sizes: [0.0; SIZES.len()],
    };

    /// Every row takes the same time.
    pub fn line(row: f64, rate: f64) -> Self {
        Self {
            pass: std::array::from_fn(|index| row * index as f64), alone: [0.0; ROWS], beside: [0.0; ROWS], rate,
            sizes: [0.0; SIZES.len()],
        }
    }

    /// Milliseconds of the pass of a tree.
    pub fn of(&self, tree: &Tree) -> f64 {
        let own = tree.nodes[..tree.rows].iter().enumerate().skip(1)
            .map(|(row, node)| if node.beside { self.beside[row] } else { self.alone[row] });
        self.pass[tree.rows - 1] + own.sum::<f64>()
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
    /// A pass runs all the rows of its size, used or not.
    whole: bool,
    sums: Sums,
    cycles: u64,
    /// For each size, the decayed tokens that its rows gave above their cost.
    gains: [f64; SIZES.len()],
}

impl Pace {
    pub fn new(costs: Costs, repeatable: bool) -> Self {
        Self { costs, repeatable, whole: false, sums: Sums::default(), cycles: 0, gains: [0.0; SIZES.len()] }
    }

    /// For passes whose rows are paid for before the tree is known. Then every row of
    /// the pass is worth using, a size costs all of its rows, and the line follows
    /// the size.
    pub fn whole(mut self, whole: bool) -> Self {
        self.whole = whole;
        self
    }

    pub fn repeatable(&self) -> bool {
        self.repeatable
    }

    /// The tokens that a pass of `size` rows gives above their cost, if each of its
    /// guesses gives one of `gains`.
    fn worth(&self, gains: impl Iterator<Item = f64>, size: usize, floors: &[f64; ROWS]) -> f64 {
        let gains = gains.take(size - 1);
        if self.whole {
            // A row without a guess costs as much as one with it.
            let (used, found) = gains.fold((1, 0.0), |(used, sum), gain| (used + 1, sum + gain));
            found - floors[used..size].iter().sum::<f64>()
        } else {
            gains.take_while(|&gain| gain >= 0.0).sum()
        }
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

    /// The tokens that a millisecond of a row has to give.
    fn value(&self) -> f64 {
        self.factor() * self.rate()
    }

    /// The chance from which each row pays if no sibling stands before it. The first
    /// is always there.
    pub fn floors(&self) -> [f64; ROWS] {
        let (Costs { pass, alone, .. }, value) = (&self.costs, self.value());
        std::array::from_fn(|row| if row == 0 { 0.0 } else { value * (pass[row] - pass[row - 1] + alone[row]) })
    }

    /// How much lower the floor of each row lies if a sibling stands before it.
    pub fn less(&self) -> [f64; ROWS] {
        let (Costs { alone, beside, .. }, value) = (&self.costs, self.value());
        std::array::from_fn(|row| value * (alone[row] - beside[row]))
    }

    /// Without different numbers of rows, the fit has no factor of its own.
    fn explores(&self) -> bool {
        !self.repeatable && self.cycles % EXPLORE == EXPLORE - 1 && self.spread() < 1.0
    }

    /// The floors of the next cycle.
    pub fn cut(&self) -> [f64; ROWS] {
        if self.whole || self.explores() { [0.0; ROWS] } else { self.floors() }
    }

    /// The size of the next pass, up to `most` rows: the one whose rows gave the
    /// most over the last cycles, less what the size costs by itself. `ahead` has
    /// the chances of guesses that are known already, at least which a row may hold.
    pub fn size(&self, most: usize, ahead: &[f64]) -> usize {
        let holds = |size: &usize| *size <= most.max(1);
        if self.cycles == 0 || self.explores() {
            let other = if self.cycles > 0 && self.sums.pass / self.sums.cycles > self.costs.pass[5] { 4 } else { 8 };
            return SIZES.into_iter().filter(holds).rfind(|&size| size <= other).unwrap_or(1);
        }
        // Copied tokens follow each other, so none stands beside another.
        let floors = self.floors();
        let known = |size: usize| self.worth(ahead.iter().zip(&floors[1..]).map(|(chance, floor)| chance - floor), size, &floors);
        let worth = |index: usize| self.gains[index].max(known(SIZES[index])) - self.costs.sizes[index] * self.rate();
        let allowed = SIZES.iter().filter(|size| holds(size)).count();
        let best = (0..allowed).rev().max_by(|&a, &b| worth(a).total_cmp(&worth(b)));
        best.map_or(1, |index| SIZES[index])
    }

    /// Learns from a cycle whose pass had `size` rows.
    pub fn observe(&mut self, tree: &Tree, size: usize, tokens: usize, milliseconds: f64) {
        let floors = self.floors();
        let old = if self.cycles == 0 { 0.0 } else { DECAY };
        for (index, size) in SIZES.into_iter().enumerate() {
            let found = self.worth(tree.gains(&floors).skip(1), size, &floors);
            self.gains[index] = old * self.gains[index] + (1.0 - old) * found;
        }
        self.cycles += 1;
        if self.repeatable || !(milliseconds > 0.0 && milliseconds.is_finite()) {
            return;
        }
        let empty = if self.whole { self.costs.pass[size - 1] - self.costs.pass[tree.rows - 1] } else { 0.0 };
        let pass = self.costs.of(tree) + empty;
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
