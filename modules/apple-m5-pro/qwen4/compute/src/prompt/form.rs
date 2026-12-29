//! The forms of the products of the routed experts.

use std::str::FromStr;

/// How the two products run. All forms with the same `rounded` and `step` give the same bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertForm {
    /// Sets of 16 rows that share one decode of an expert: 1, 2, 4 or 8.
    pub sets: usize,
    pub cut: Cut,
    /// SIMD groups in a threadgroup of the second product: 1, 2, 4 or 8.
    pub out_simds: usize,
    /// Times that a threadgroup of the second product runs, each over other outputs: 1, 2 or 4.
    pub out_turns: usize,
    /// Inputs that a product of the matrix units takes: 16 or 32.
    pub step: usize,
    /// Decodes with less arithmetic and the same results.
    pub narrow: bool,
    /// Decodes the scales of an output of the second product once.
    pub scales_once: bool,
    /// The same for the first product.
    pub in_scales_once: bool,
    /// Inputs whose weights wait in the matrix units while every set of rows takes them:
    /// 32 or 64. With 0 each set writes them there again.
    pub holds: usize,
    /// Finds the place of a lane in a matrix once, and adds to it at each step.
    pub advances: bool,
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
    pub const COPIED: Self = Self {
        sets: 4,
        cut: Cut::Copied,
        out_simds: 8,
        out_turns: 1,
        step: 16,
        narrow: false,
        scales_once: false,
        in_scales_once: false,
        holds: 0,
        advances: false,
        rounded: false,
    };
    /// The first form that reads the rows from where they lie, with the bits of `COPIED`.
    pub const PAIR: Self = Self {
        sets: 2,
        cut: Cut::Pair,
        out_simds: 2,
        out_turns: 4,
        step: 16,
        narrow: true,
        scales_once: true,
        in_scales_once: false,
        holds: 0,
        advances: false,
        rounded: false,
    };

    /// The fastest one on whole prompts.
    pub const BEST: Self = Self {
        step: 32,
        in_scales_once: true,
        holds: 32,
        advances: true,
        rounded: true,
        ..Self::PAIR
    };

    /// Why the form cannot run, if it cannot.
    pub fn problem(self) -> Option<&'static str> {
        let own = Self {
            sets: self.sets,
            rounded: self.rounded,
            ..Self::COPIED
        };
        if ![1, 2, 4, 8].contains(&self.sets)
            || ![1, 2, 4, 8].contains(&self.out_simds)
            || ![16, 32].contains(&self.step)
        {
            return Some("An expert form has 1, 2, 4 or 8 sets and SIMD groups, and steps of 16 or 32 inputs");
        }
        if ![0, 32, 64].contains(&self.holds) {
            return Some("An expert form holds the weights of 32 or 64 inputs, or none");
        }
        if self.advances && self.holds != 32 {
            return Some("An expert form advances with the weights of 32 inputs held");
        }
        if ![1, 2, 4].contains(&self.out_turns) {
            return Some("A threadgroup of an expert form takes 1, 2 or 4 turns");
        }
        if self.cut == Cut::Copied && self != own {
            return Some("The form with a copy of the rows has no other choices");
        }
        None
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn macros(self) -> [(&'static str, i64); 21] {
        let copied = self.cut == Cut::Copied;
        [
            ("SETS", self.sets as i64),
            ("METHOD", 1),
            ("LOCAL_TABLE", 1),
            ("PIECES", 4),
            ("MATRIX_FROM", 3),
            ("HIDDEN_BF16", 1),
            ("SCALE_FIRST", 1),
            ("ROW_ONCE", (self.step == 32).into()),
            ("STEP", self.step as i64),
            ("NARROW", self.narrow.into()),
            ("OUTPUT_BF16", self.rounded.into()),
            ("SCALES_ONCE", self.scales_once.into()),
            ("IN_SCALES_ONCE", self.in_scales_once.into()),
            ("ADVANCES", self.advances.into()),
            ("HOLDS", self.holds as i64),
            ("BOTH", (self.cut == Cut::Both).into()),
            ("OUT_SIMDS", self.out_simds as i64),
            ("OUT_TURNS", self.out_turns as i64),
            // 0 keeps the codes of the second product in registers, as NARROW needs.
            ("NIBBLE_FROM", copied.into()),
            ("IN_BLOCKS", if copied { 4 } else { 16 }),
            ("OUT_BLOCKS", 64 / (self.out_simds * self.out_turns) as i64),
        ]
    }

    /// The kernels of the two products, and their threads.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn kernels(self) -> [(&'static str, usize); 2] {
        let second = self.out_simds * 32;
        match self.cut {
            Cut::Copied => [
                ("lwie_prompt_experts_in", 256),
                ("lwie_prompt_experts_out", second),
            ],
            Cut::Pair => [
                ("lwie_prompt_tiles_in", 64),
                ("lwie_prompt_tiles_out", second),
            ],
            Cut::Both => [
                ("lwie_prompt_tiles_in", 32),
                ("lwie_prompt_tiles_out", second),
            ],
        }
    }

    /// Bytes of an output value.
    pub fn output_bytes(self) -> usize {
        if self.rounded {
            2
        } else {
            4
        }
    }
}

/// Reads the name of a form: `copied`, `pair` or `both`, and then after hyphens what
/// differs from `COPIED` or `PAIR`. `pair-4-out8-turns1-step32` has four sets, eight SIMD
/// groups and one turn in a threadgroup of the second product, and steps of 32 inputs. `wide` turns `narrow` off,
/// `each` turns `scales_once` off, `once` turns `in_scales_once` on, `hold32` keeps the weights of 32 inputs, `bf16` rounds the outputs,
/// and `advance` turns `advances` on.
impl FromStr for ExpertForm {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        let mut parts = name.split('-');
        let mut form = match parts.next() {
            Some("copied") => Self::COPIED,
            Some("pair") => Self::PAIR,
            Some("both") => Self {
                cut: Cut::Both,
                ..Self::PAIR
            },
            _ => {
                return Err(format!(
                    "{name} is no form of the experts. They start with copied, pair or both"
                ))
            }
        };
        for part in parts {
            let number = |digits: &str| {
                digits
                    .parse::<usize>()
                    .map_err(|_| format!("Unknown part {part} of {name}"))
            };
            match part {
                "wide" => form.narrow = false,
                "each" => form.scales_once = false,
                "once" => form.in_scales_once = true,
                "bf16" => form.rounded = true,
                "advance" => form.advances = true,
                _ => {
                    if let Some(simds) = part.strip_prefix("out") {
                        form.out_simds = number(simds)?;
                    } else if let Some(turns) = part.strip_prefix("turns") {
                        form.out_turns = number(turns)?;
                    } else if let Some(step) = part.strip_prefix("step") {
                        form.step = number(step)?;
                    } else if let Some(inputs) = part.strip_prefix("hold") {
                        form.holds = number(inputs)?;
                    } else {
                        form.sets = number(part)?;
                    }
                }
            }
        }
        form.problem()
            .map_or(Ok(form), |problem| Err(format!("{name}: {problem}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_gives_its_form() {
        let form = |name: &str| name.parse::<ExpertForm>();
        assert_eq!(form("copied"), Ok(ExpertForm::COPIED));
        assert_eq!(
            form("pair-hold32-step32-once-bf16-advance"),
            Ok(ExpertForm::BEST)
        );
        assert_eq!(
            form("copied-2-bf16"),
            Ok(ExpertForm {
                sets: 2,
                rounded: true,
                ..ExpertForm::COPIED
            })
        );
        assert_eq!(
            form("both-4-out8-turns2-step32-wide-each"),
            Ok(ExpertForm {
                sets: 4,
                cut: Cut::Both,
                out_simds: 8,
                out_turns: 2,
                step: 32,
                narrow: false,
                scales_once: false,
                in_scales_once: false,
                holds: 0,
                advances: false,
                rounded: false
            }),
        );
        for wrong in [
            "",
            "pairs",
            "pair-3",
            "pair-out",
            "pair-turns3",
            "pair-step8",
            "copied-step32",
        ] {
            assert!(form(wrong).is_err(), "{wrong}");
        }
    }
}
