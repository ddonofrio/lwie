//! The host's part of speculative generation: which guesses of the draft the
//! target checks in a pass, and which of them stay.
//!
//! A cycle has a [`Tree`]. Its first row is the last token of the text and every
//! other row is a guess. A row draws its children from the draft's odds, and the
//! target tests each of them in the order drawn, with or without a row of its own.
//! `../../speculation.md` states the rules and why the text follows the target's
//! odds under any choice of rows made here.

mod chances;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod conversation;
mod copies;
mod cycle;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device;
mod lookup;
mod pace;
mod record;
pub mod replay;
mod tree;

pub use chances::{Chances, Label};
pub use copies::{Agreement, Copied, Copier, Copies};
pub use cycle::{Engine, Generation, Guesses, Reply};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{
    read_prompt, start_prompt, Begun, DFlash, Guesser, Joined, Nothing, Spent, Unread,
};
pub use lookup::{Lookup, Match, LONGEST, SHORTEST};
pub use pace::{Costs, Pace, SIZES};
pub use record::{Cycle, Doing, Recorder, Span};
pub use tree::{accept, Child, Kept, Lattice, Node, Shape, Start, Tree};

use std::io;

pub use crate::draft::{CANDIDATES, LEVELS};
/// The most rows of a pass.
pub const ROWS: usize = 16;

/// A token and its probability.
pub type Share = (u32, f64);

/// The random choices of a request.
pub trait Draws {
    /// An index, with odds in proportion to `weights`. Their sum is above zero.
    fn pick(&mut self, weights: &[f64]) -> usize;

    /// Comes before the draws of a row's children, when it has only a copied one.
    /// `nodes` are the rows taken so far. Only a replay of a recorded text looks at
    /// them.
    fn enter(&mut self, _nodes: &[Node], _node: &Node) {}
}

impl<D: Draws + ?Sized> Draws for &mut D {
    fn pick(&mut self, weights: &[f64]) -> usize {
        (**self).pick(weights)
    }

    fn enter(&mut self, nodes: &[Node], node: &Node) {
        (**self).enter(nodes, node);
    }
}

/// Uniform numbers from a seed. No number serves two choices, because a choice of
/// rows may depend on the draws of another branch.
#[derive(Debug, Clone)]
pub struct Seeded(u64);

impl Seeded {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// From 0 to below 1, by SplitMix64 (Steele, Lea and Flood, 2014).
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let value = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let value = (value ^ value >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((value ^ value >> 31) >> 11) as f64 / (1_u64 << 53) as f64
    }
}

impl Draws for Seeded {
    fn pick(&mut self, weights: &[f64]) -> usize {
        let place = self.uniform() * weights.iter().sum::<f64>();
        let mut sum = 0.0;
        let found = weights.iter().position(|weight| {
            sum += weight;
            sum > place
        });
        // Rounding can leave a place near the sum unreached.
        found
            .or_else(|| weights.iter().rposition(|&weight| weight > 0.0))
            .expect("a choice needs a weight above zero")
    }
}

/// What the cycles of a request did.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counts {
    pub cycles: u64,
    pub tokens: u64,
    /// Rows that the target checked, and rows of the passes that held them.
    pub rows: u64,
    pub pass_rows: u64,
    /// Guesses kept, by their place after the last token of the text.
    pub kept: [u64; ROWS - 1],
    /// Cycles with copied guesses, and those of `kept` that were copied.
    pub matches: u64,
    pub copied: [u64; ROWS - 1],
    pub missing_experts: u64,
    /// Without the time in which the caller had the tokens.
    pub milliseconds: f64,
}

/// The choices of a request, from its first cycle to its last.
///
/// `read` finds the guesses that the text itself gives. Before the draft runs, `size`
/// gives the pass to encode. Then `grow` picks its rows, `accept` reads the target's
/// odds, and `finish` learns from the cycle.
#[derive(Debug, Clone)]
pub struct Speculation<D> {
    shape: Shape,
    chances: Chances,
    copier: Copier,
    copied: Copied,
    copies: Copies,
    pace: Pace,
    draws: D,
    counts: Counts,
}

impl<D: Draws> Speculation<D> {
    /// With `repeatable` no choice reads a clock, so a seed gives the same rows.
    pub fn new(shape: Shape, costs: Costs, repeatable: bool, draws: D) -> Self {
        let chances = Chances::new(if shape.by_place {
            shape.temperature
        } else {
            0.0
        });
        // Splash's chances fit the texts that turn copies on, also when sampling.
        let copies = Copies::new(if shape.trust > 0.0 {
            0.0
        } else {
            shape.temperature
        });
        Self {
            shape,
            chances,
            copier: Copier::default(),
            copied: Copied::default(),
            copies,
            pace: Pace::new(costs, repeatable),
            draws,
            counts: Counts::default(),
        }
    }

    /// Goes on from what the copied guesses of earlier replies showed. Replies at
    /// temperature 0 keep a copied token more often than sampled ones, so each kind
    /// has its own. A repeatable reply starts afresh, or its rows would depend on
    /// the replies before it.
    pub fn learned(mut self, copies: Copies) -> Self {
        if !self.pace.repeatable() {
            self.copies = copies;
        }
        self
    }

    pub fn copies(&self) -> &Copies {
        &self.copies
    }

    /// Finds the copied guesses of the next cycle. `text` is the prompt and the
    /// reply so far.
    pub fn read(&mut self, text: &[u32]) {
        let Some(shortest) = self.shape.lookup else {
            return;
        };
        self.copied = self
            .copier
            .read(text, (shortest, self.shape.trust), &mut self.copies);
    }

    /// The rows of the next pass, used or not. It reads finished cycles and the text.
    pub fn size(&self) -> usize {
        self.pace
            .size(self.shape.rows, &self.copies.ahead(&self.copied))
    }

    /// The tree after `token`, the last one of the text. At most `left` tokens are
    /// still wanted, and none after one of `stops`.
    pub fn grow(&mut self, token: u32, guesses: &Lattice, left: usize, stops: &[u32]) -> Tree {
        self.shape.beside = self.pace.less();
        let start = Start {
            token,
            copied: &self.copied,
            left,
            stops,
        };
        let mut tree = Tree::grow(
            &start,
            guesses,
            &self.shape,
            (&self.chances, &self.copies),
            &mut self.draws,
        );
        tree.cut(self.size(), &self.pace.cut());
        tree
    }

    /// `target` gives the odds of the token after a row of the pass.
    pub fn accept(
        &mut self,
        tree: &Tree,
        target: impl FnMut(usize) -> io::Result<Vec<Share>>,
    ) -> io::Result<Kept> {
        accept(tree, &mut self.draws, target)
    }

    /// Ends a cycle that took `milliseconds` from the end of the one before,
    /// without the caller's time.
    pub fn finish(&mut self, tree: &Tree, kept: &Kept, missing_experts: u64, milliseconds: f64) {
        let size = self.size();
        self.chances.learn(tree, kept);
        self.copies.learn(tree, kept);
        self.pace
            .observe(tree, size, kept.tokens.len(), milliseconds);
        let counts = &mut self.counts;
        counts.cycles += 1;
        counts.tokens += kept.tokens.len() as u64;
        counts.rows += tree.rows as u64;
        counts.pass_rows += size as u64;
        counts.kept[..kept.guesses]
            .iter_mut()
            .for_each(|count| *count += 1);
        counts.matches += u64::from(!self.copied.tokens.is_empty());
        for (level, (&row, &token)) in kept.rows.iter().zip(&kept.tokens).enumerate() {
            let own = tree.nodes[row]
                .children
                .first()
                .is_some_and(|child| child.copied.is_some() && child.token == token);
            counts
                .copied
                .get_mut(level)
                .into_iter()
                .for_each(|count| *count += u64::from(own));
        }
        counts.missing_experts += missing_experts;
        counts.milliseconds += milliseconds;
    }

    pub fn counts(&self) -> &Counts {
        &self.counts
    }
}
