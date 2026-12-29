//! Serial GPU schedule for a single Qwen3.5 Gated DeltaNet token.
use std::io;

use crate::{
    metal::{
        project_q8, Encoder, Kernel, Q8Dispatch, Slice, DELTA_INPUTS_THREADGROUPS,
        DELTA_INPUTS_THREADS_PER_GROUP, DELTA_OUTPUT_THREADGROUPS, DELTA_OUTPUT_THREADS_PER_GROUP,
    },
    qwen35::{RECURRENT_QKV, RECURRENT_RANK, WIDTH},
};

pub struct Weights {
    pub qkv: Slice,
    pub z: Slice,
    pub alpha: Slice,
    pub beta: Slice,
    pub convolution: Slice,
    pub dt_bias: Slice,
    pub a: Slice,
    pub norm: Slice,
    pub output: Slice,
}

/// The caller allocates appropriately sized, nonoverlapping buffer ranges.
/// History and state are private to the layer/session and zeroed on reset.
/// The remaining temporaries can be reused by sequential layers.
pub struct Workspace {
    pub input: Slice,
    pub qkv: Slice,
    pub z: Slice,
    pub alpha: Slice,
    pub beta: Slice,
    pub history: Slice,
    pub gates: Slice,
    pub state: Slice,
    pub mixed: Slice,
    pub output: Slice,
}

pub struct RecurrentDispatch {
    qkv: Q8Dispatch,
    square: Q8Dispatch,
    #[cfg(not(feature = "recurrent-gates-fused"))]
    rank: Q8Dispatch,
    capacity: usize,
    epsilon_bytes: [u8; 4],
}

impl RecurrentDispatch {
    pub fn new(capacity: usize, epsilon: f32) -> io::Result<Self> {
        if capacity == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(invalid_range());
        }
        let width = WIDTH as usize;
        Ok(Self {
            qkv: Q8Dispatch::new(RECURRENT_QKV as usize, width)?,
            square: Q8Dispatch::new(width, width)?,
            #[cfg(not(feature = "recurrent-gates-fused"))]
            rank: Q8Dispatch::new(RECURRENT_RANK as usize, width)?,
            capacity,
            epsilon_bytes: epsilon.to_le_bytes(),
        })
    }

    /// Enqueue a token using the already normalized input. The caller must
    /// enqueue positions in order and reset or discard a partial submission.
    pub fn encode(
        &self,
        encoder: &mut impl Encoder,
        weights: &Weights,
        work: &Workspace,
        position: usize,
    ) -> io::Result<()> {
        if position >= self.capacity {
            return Err(invalid_range());
        }
        project_q8(encoder, &self.qkv, weights.qkv, work.input, work.qkv)?;
        project_q8(encoder, &self.square, weights.z, work.input, work.z)?;
        #[cfg(feature = "recurrent-gates-fused")]
        encoder.dispatch(
            Kernel::RecurrentGatePair,
            (RECURRENT_RANK / 2) as u32,
            128,
            &[
                weights.alpha,
                weights.beta,
                work.input,
                work.alpha,
                work.beta,
            ],
            None,
        )?;
        #[cfg(not(feature = "recurrent-gates-fused"))]
        {
            project_q8(encoder, &self.rank, weights.alpha, work.input, work.alpha)?;
            project_q8(encoder, &self.rank, weights.beta, work.input, work.beta)?;
        }
        encoder.buffer_barrier()?;
        self.mix_projected(encoder, weights, work, position)?;
        project_q8(
            encoder,
            &self.square,
            weights.output,
            work.mixed,
            work.output,
        )?;
        encoder.buffer_barrier()
    }
    /// Projected inputs are private per position; history and state are
    /// shared and must be mutated in ascending position order.
    pub(crate) fn mix_projected(
        &self,
        encoder: &mut impl Encoder,
        weights: &Weights,
        work: &Workspace,
        position: usize,
    ) -> io::Result<()> {
        if position >= self.capacity {
            return Err(invalid_range());
        }
        let oldest = ((position % 3) as u32).to_le_bytes();
        encoder.dispatch(
            Kernel::Convolution,
            64,
            128,
            &[work.qkv, work.history, weights.convolution],
            Some((3, &oldest)),
        )?;
        encoder.buffer_barrier()?;
        encoder.dispatch(
            Kernel::DeltaInputs,
            DELTA_INPUTS_THREADGROUPS,
            DELTA_INPUTS_THREADS_PER_GROUP,
            &[
                work.qkv,
                work.alpha,
                work.beta,
                weights.dt_bias,
                weights.a,
                work.gates,
            ],
            Some((6, &self.epsilon_bytes)),
        )?;
        encoder.buffer_barrier()?;
        encoder.dispatch(
            Kernel::DeltaStep,
            1024,
            128,
            &[work.qkv, work.gates, work.state, work.mixed],
            None,
        )?;
        encoder.buffer_barrier()?;
        encoder.dispatch(
            Kernel::DeltaOutput,
            DELTA_OUTPUT_THREADGROUPS,
            DELTA_OUTPUT_THREADS_PER_GROUP,
            &[work.mixed, work.z, weights.norm],
            Some((3, &self.epsilon_bytes)),
        )?;
        encoder.buffer_barrier()
    }
}

fn invalid_range() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "Invalid recurrent token position or configuration",
    )
}
