//! The forms of the products of the routed experts.

/// How the two products run. All forms with the same `rounded` and `step` give the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertForm {
    /// Sets of 16 rows that share one decode of an expert: 1, 2, 4 or 8.
    pub sets: usize,
    pub cut: Cut,
    /// SIMD groups in a threadgroup of the second product: 1, 2, 4 or 8.
    pub out_simds: usize,
    /// Inputs that a product of the matrix units takes: 16 or 32.
    pub step: usize,
    /// Decodes with less arithmetic and the same results.
    pub narrow: bool,
    /// Decodes the scales of an output of the second product once.
    pub scales_once: bool,
    /// Stores the output of each expert in BF16.
    pub rounded: bool,
}

/// How threadgroups share the first product, gate and up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Cut {
    /// Four SIMD groups for each matrix, over a copy of the rows.
    Copied,
    /// One SIMD group for each matrix, and the rows stay where they lie.
    Pair,
    /// One SIMD group for both.
    Both,
}

impl ExpertForm {
    /// The first one, the control of the others.
    pub const COPIED: Self =
        Self { sets: 4, cut: Cut::Copied, out_simds: 8, step: 16, narrow: false, scales_once: false, rounded: false };
    /// Close to Splash's.
    pub const PAIR: Self =
        Self { sets: 2, cut: Cut::Pair, out_simds: 2, step: 16, narrow: true, scales_once: true, rounded: false };

    /// Why the form cannot run, if it cannot.
    pub fn problem(self) -> Option<&'static str> {
        let own = Self { sets: self.sets, rounded: self.rounded, ..Self::COPIED };
        if ![1, 2, 4, 8].contains(&self.sets) || ![1, 2, 4, 8].contains(&self.out_simds) || ![16, 32].contains(&self.step) {
            return Some("An expert form has 1, 2, 4 or 8 sets and SIMD groups, and steps of 16 or 32 inputs");
        }
        if self.cut == Cut::Copied && self != own {
            return Some("The form with a copy of the rows has no other choices");
        }
        None
    }

    pub(super) fn macros(self) -> [(&'static str, i64); 17] {
        let copied = self.cut == Cut::Copied;
        [
            ("SETS", self.sets as i64), ("METHOD", 1), ("LOCAL_TABLE", 1), ("PIECES", 4), ("MATRIX_FROM", 3),
            ("HIDDEN_BF16", 1), ("SCALE_FIRST", 1), ("ROW_ONCE", (self.step == 32).into()), ("STEP", self.step as i64),
            ("NARROW", self.narrow.into()), ("OUTPUT_BF16", self.rounded.into()), ("SCALES_ONCE", self.scales_once.into()),
            ("BOTH", (self.cut == Cut::Both).into()), ("OUT_SIMDS", self.out_simds as i64),
            // 0 keeps the codes of the second product in registers, as NARROW needs.
            ("NIBBLE_FROM", copied.into()),
            ("IN_BLOCKS", if copied { 4 } else { 16 }), ("OUT_BLOCKS", 64 / self.out_simds as i64),
        ]
    }

    /// The kernels of the two products, and their threads.
    pub(super) fn kernels(self) -> [(&'static str, usize); 2] {
        let second = self.out_simds * 32;
        match self.cut {
            Cut::Copied => [("lwie_prompt_experts_in", 256), ("lwie_prompt_experts_out", second)],
            Cut::Pair => [("lwie_prompt_tiles_in", 64), ("lwie_prompt_tiles_out", second)],
            Cut::Both => [("lwie_prompt_tiles_in", 32), ("lwie_prompt_tiles_out", second)],
        }
    }

    /// Bytes of an output value.
    pub fn output_bytes(self) -> usize {
        if self.rounded { 2 } else { 4 }
    }
}
