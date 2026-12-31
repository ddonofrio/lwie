//! Forms of the prompt pass. A session takes every one that keeps the bits, each
//! where it applies. A check can switch them one by one, so that one build times
//! each of them against the pass without any.
use std::io;

/// The variable that names the forms of a session: a list with commas, or `none`.
pub const VARIABLE: &str = "LWIE_PROMPT_FORMS";

/// Which forms a session's FP16 prompts take. The first ten keep every bit.
/// The last three change the rounding.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PromptForms {
    /// The last block runs the kernels of a full one when it fills tiles of 64 positions.
    pub tail_kernels: bool,
    /// With `tail_kernels`, the last block pads itself to such tiles, so that it always does.
    pub padded_tiles: bool,
    /// The steps after the last block, the final one among them, run in one exact pass.
    pub last_pass: bool,
    /// A session of one sequence packs the queries of its attention first.
    pub device_queries: bool,
    /// With `device_queries`, the narrower blocks that run the kernels of a full one do it too.
    pub narrow_queries: bool,
    /// A session of one sequence prepares the recurrent inputs of a full block in one kernel.
    pub recurrent_inputs: bool,
    /// With `recurrent_inputs`, that kernel packs q and k for a step with eight rows in a SIMD group.
    pub packed_recurrence: bool,
    /// With `recurrent_inputs` and `tail_kernels`, the last block does it too.
    pub narrow_inputs: bool,
    /// The kernels that make the inputs of the next products write their FP16 copy too.
    pub staged_inputs: bool,
    /// With `staged_inputs`, each product that ends in a residual adds it to the hidden
    /// state. Nearly twice as many blocks then share an expansion in the same memory.
    pub added_residuals: bool,
    /// With `staged_inputs`, the recurrence takes 16 positions at a time in the matrix units.
    /// Its sums stay in FP32, and one kernel also makes its values and its output.
    pub recurrent_blocks: bool,
    /// The up to 15 positions after the last tile leave the blocks of four for that pass.
    pub end_pass: bool,
    /// The last block takes the positions after its tiles too, and pads itself.
    pub padded_tail: bool,
}

impl PromptForms {
    /// What a session takes unless told otherwise: every form that keeps the bits.
    pub const SERVED: Self = Self {
        tail_kernels: true, padded_tiles: true, last_pass: true, device_queries: true, narrow_queries: true, recurrent_inputs: true, packed_recurrence: true, narrow_inputs: true,
        staged_inputs: true, added_residuals: true, recurrent_blocks: false, end_pass: false, padded_tail: false,
    };

    /// The names of the forms that are on, as [`VARIABLE`] takes them.
    pub fn names(self) -> Vec<&'static str> {
        [("tail_kernels", self.tail_kernels), ("padded_tiles", self.padded_tiles), ("last_pass", self.last_pass), ("device_queries", self.device_queries), ("narrow_queries", self.narrow_queries),
            ("recurrent_inputs", self.recurrent_inputs), ("packed_recurrence", self.packed_recurrence),
            ("narrow_inputs", self.narrow_inputs), ("staged_inputs", self.staged_inputs), ("added_residuals", self.added_residuals),
            ("recurrent_blocks", self.recurrent_blocks), ("end_pass", self.end_pass), ("padded_tail", self.padded_tail)]
            .into_iter().filter_map(|(name, on)| on.then_some(name)).collect()
    }

    /// Whether the blocks leave a remainder of up to 15 positions to the last pass.
    pub fn leaves_rest(self) -> bool { self.end_pass || self.padded_tail }

    /// Whether the positions after the blocks run in one pass.
    pub fn joins_steps(self) -> bool { self.last_pass || self.leaves_rest() }

    /// The choice of the environment, or the served one.
    pub fn from_environment() -> io::Result<Self> {
        std::env::var(VARIABLE).map_or(Ok(Self::SERVED), |names| names.parse())
    }
}

impl std::str::FromStr for PromptForms {
    type Err = io::Error;

    fn from_str(names: &str) -> io::Result<Self> {
        let mut forms = Self::default();
        if names == "none" { return Ok(forms); }
        for name in names.split(',') {
            *match name {
                "tail_kernels" => &mut forms.tail_kernels,
                "padded_tiles" => &mut forms.padded_tiles,
                "last_pass" => &mut forms.last_pass,
                "device_queries" => &mut forms.device_queries,
                "narrow_queries" => &mut forms.narrow_queries,
                "recurrent_inputs" => &mut forms.recurrent_inputs,
                "packed_recurrence" => &mut forms.packed_recurrence,
                "narrow_inputs" => &mut forms.narrow_inputs,
                "staged_inputs" => &mut forms.staged_inputs,
                "added_residuals" => &mut forms.added_residuals,
                "recurrent_blocks" => &mut forms.recurrent_blocks,
                "end_pass" => &mut forms.end_pass,
                "padded_tail" => &mut forms.padded_tail,
                _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{VARIABLE} has no form {name:?}"))),
            } = true;
        }
        Ok(forms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forms_come_by_name_and_the_served_ones_keep_the_bits() {
        let forms = |names: &str| names.parse::<PromptForms>().unwrap();
        assert_eq!(forms("none"), PromptForms::default());
        assert_eq!(forms("tail_kernels,padded_tiles,last_pass,device_queries,narrow_queries,recurrent_inputs,packed_recurrence,narrow_inputs,staged_inputs,added_residuals"), PromptForms::SERVED);
        assert_eq!(forms(&PromptForms::SERVED.names().join(",")), PromptForms::SERVED);
        assert!(forms("none").names().is_empty());
        assert_eq!(forms("last_pass"), PromptForms { last_pass: true, ..Default::default() });
        let both = forms("tail_kernels,padded_tail");
        assert!(both.tail_kernels && both.padded_tail && both.leaves_rest() && both.joins_steps());
        assert!(!forms("last_pass").leaves_rest() && forms("last_pass").joins_steps());
        assert!("".parse::<PromptForms>().is_err() && "tail".parse::<PromptForms>().is_err());
    }
}
