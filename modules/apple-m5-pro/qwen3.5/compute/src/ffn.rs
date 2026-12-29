//! Dense Qwen3.5 feed-forward host sequence and paired-row reference.

use crate::{
    metal::{project_q8, Encoder, Kernel, Q8Dispatch, Slice},
    q8::Q8Row,
    qwen35::{FFN, WIDTH},
};
use std::io;

#[cfg(feature = "ffn-down-tile")]
pub(crate) const TILE_DOWN: bool = !cfg!(feature = "batch-verify");

pub struct FfnDispatch {
    gate_up: Q8Dispatch,
    down: Q8Dispatch,
}

pub struct Weights {
    pub gate: Slice,
    pub up: Slice,
    pub down: Slice,
}

pub struct Workspace {
    pub normalized: Slice,
    pub activated: Slice,
    pub projected: Slice,
}

impl FfnDispatch {
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            gate_up: Q8Dispatch::new(FFN as usize, WIDTH as usize)?,
            down: Q8Dispatch::new(WIDTH as usize, FFN as usize)?,
        })
    }

    /// The caller orders this after normalization and provides separate live
    /// ranges. The activation workspace can alias earlier mixer temporaries
    /// only after the mixer and its residual add have consumed them.
    pub fn encode(
        &self,
        encoder: &mut impl Encoder,
        weights: &Weights,
        work: &Workspace,
    ) -> io::Result<()> {
        encoder.dispatch(
            Kernel::FfnGateUp,
            self.gate_up.threadgroups,
            self.gate_up.threads_per_group,
            &[weights.gate, weights.up, work.normalized, work.activated],
            Some((4, &self.gate_up.params_bytes())),
        )?;
        encoder.buffer_barrier()?;
        #[cfg(feature = "ffn-down-tile")]
        if TILE_DOWN {
            encoder.dispatch(
                Kernel::FfnDownTile,
                self.down.threadgroups / 4,
                self.down.threads_per_group,
                &[weights.down, work.activated, work.projected],
                None,
            )?;
            return encoder.buffer_barrier();
        }
        project_q8(
            encoder,
            &self.down,
            weights.down,
            work.activated,
            work.projected,
        )?;
        encoder.buffer_barrier()
    }
}

pub fn reference_row(gate: &Q8Row<'_>, up: &Q8Row<'_>, input: &[f32]) -> io::Result<f32> {
    let g = gate.dot(input)?;
    let u = up.dot(input)?;
    let t = (-g.abs()).exp();
    Ok((if g >= 0.0 { g } else { g * t }) / (1.0 + t) * u)
}
