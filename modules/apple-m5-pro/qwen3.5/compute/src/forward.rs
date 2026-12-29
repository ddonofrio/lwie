//! Resident 32-layer decode schedule. Resource ownership and embeddings are
//! outside this module; the token path only sees resolved buffer slices.
use std::io;

use crate::{
    attention_dispatch::{AttentionDispatch, AttentionPath, KvSharing, MatrixReader},
    embedding,
    ffn::{FfnDispatch, Weights as FfnWeights},
    metal::Encoder,
    model_bindings::{Bindings, BoundMixer},
    output::OutputDispatch,
    recurrent_dispatch::RecurrentDispatch,
    residual_rms,
};

pub struct DecodeDispatch {
    attention: AttentionDispatch,
    recurrent: RecurrentDispatch,
    ffn: FfnDispatch,
    output: OutputDispatch,
    capacity: usize,
    epsilon: f32,
    /// With `sampling`: select this many exact top candidates instead of one ID.
    #[cfg(feature = "sampling")]
    top: Option<usize>,
}

impl DecodeDispatch {
    pub fn new(bindings: &Bindings, epsilon: f32) -> io::Result<Self> {
        let capacity = bindings.workspace.capacity();
        Ok(Self {
            attention: AttentionDispatch::new(capacity, epsilon)?,
            recurrent: RecurrentDispatch::new(capacity, epsilon)?,
            ffn: FfnDispatch::new()?,
            output: OutputDispatch::new()?,
            capacity,
            epsilon,
            #[cfg(feature = "sampling")]
            top: None,
        })
    }

    pub(crate) fn set_chunked_reader(&mut self, reader: crate::attention_dispatch::ChunkedReader) {
        self.attention.set_chunked_reader(reader);
    }

    pub(crate) fn set_kv_sharing(&mut self, policy: KvSharing) -> io::Result<()> {
        self.attention.set_kv_sharing(policy)
    }

    pub(crate) fn set_attention_path(&mut self, path: AttentionPath) -> io::Result<()> {
        self.attention.set_attention_path(path)
    }

    /// Have `encode_greedy` leave the `k` exact top candidates in the
    /// `vocab-prune` arena's top area (see `vocab_prune::encode_top`) rather
    /// than one ID, or go back to the ID with `None`.
    #[cfg(feature = "sampling")]
    pub(crate) fn set_top(&mut self, k: Option<usize>) {
        self.top = k;
    }

    pub(crate) fn set_matrix_reader(&mut self, policy: MatrixReader) -> io::Result<()> {
        self.attention.set_matrix_reader(policy)
    }

    /// The attention plan, for a pass that reads n rows with its arithmetic.
    #[cfg(feature = "speculative")]
    pub(crate) fn attention(&self) -> &AttentionDispatch {
        &self.attention
    }

    /// Enqueue one token and select the next ID without a logits readback.
    pub fn encode_greedy(
        &self,
        encoder: &mut impl Encoder,
        bindings: &Bindings,
        position: usize,
        token: u32,
    ) -> io::Result<()> {
        self.encode_token(encoder, bindings, position, token)?;
        self.encode_selection(encoder, bindings)
    }

    /// Select from the final normalized vector already in the workspace.
    pub(crate) fn encode_selection(
        &self,
        encoder: &mut impl Encoder,
        bindings: &Bindings,
    ) -> io::Result<()> {
        let work = bindings.workspace.output();
        #[cfg(feature = "sampling")]
        if let (Some(k), Some(arena)) = (self.top, bindings.vocab_prune) {
            return crate::vocab_prune::encode_top(encoder, bindings.output, &work, arena, k);
        }
        #[cfg(feature = "vocab-prune")]
        if let Some(arena) = bindings.vocab_prune {
            crate::vocab_prune::encode(encoder, bindings.output, &work, arena)?;
            return OutputDispatch::select(encoder, &work);
        }
        self.output.encode(encoder, bindings.output, &work)
    }

    pub fn encode_token(
        &self,
        encoder: &mut impl Encoder,
        bindings: &Bindings,
        position: usize,
        token: u32,
    ) -> io::Result<()> {
        self.check_position(bindings, position)?;
        embedding::encode(
            encoder,
            &bindings.embedding,
            bindings.workspace.hidden().start,
            token,
        )?;
        encoder.buffer_barrier()?;
        self.encode_hidden(encoder, bindings, position)
    }

    fn check_position(&self, bindings: &Bindings, position: usize) -> io::Result<()> {
        if position >= self.capacity || bindings.workspace.capacity() != self.capacity {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid decode position or capacity",
            ));
        }
        Ok(())
    }

    /// The caller has already placed the token's embedding in the hidden
    /// range and ordered any producer before this call. Return with the final
    /// normalized hidden vector ready for the output head, without readback.
    /// On partial encoding failure the caller discards the command and resets
    /// the session if previously submitted state may have changed.
    pub fn encode_hidden(
        &self,
        encoder: &mut impl Encoder,
        bindings: &Bindings,
        position: usize,
    ) -> io::Result<()> {
        self.check_position(bindings, position)?;
        let first = bindings
            .layers()
            .first()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Empty decode model"))?;
        let hidden = bindings.workspace.hidden().start;
        let scratch = bindings.workspace.ffn();

        residual_rms::encode(
            encoder,
            hidden,
            None,
            first.norm,
            scratch.normalized,
            self.epsilon,
        )?;
        encoder.buffer_barrier()?;
        for (index, layer) in bindings.layers().iter().enumerate() {
            match &layer.mixer {
                BoundMixer::Recurrent { weights, work } => {
                    self.recurrent.encode(encoder, weights, work, position)?
                }
                BoundMixer::Attention { weights, work } => {
                    self.attention.encode(encoder, weights, work, position)?
                }
            }

            // Mixer output is consumed before FFN reuses its scratch.
            residual_rms::encode(
                encoder,
                hidden,
                Some(scratch.projected),
                layer.post_attention_norm,
                scratch.normalized,
                self.epsilon,
            )?;
            encoder.buffer_barrier()?;
            self.ffn.encode(
                encoder,
                &FfnWeights {
                    gate: layer.ffn_gate,
                    up: layer.ffn_up,
                    down: layer.ffn_down,
                },
                &scratch,
            )?;

            // Fuse this layer's FFN residual with the next layer's input
            // norm (or the final output norm for the last layer).
            let next_norm = bindings
                .layers()
                .get(index + 1)
                .map_or(bindings.output_norm, |l| l.norm);
            residual_rms::encode(
                encoder,
                hidden,
                Some(scratch.projected),
                next_norm,
                scratch.normalized,
                self.epsilon,
            )?;
            encoder.buffer_barrier()?;
        }
        Ok(())
    }
}
