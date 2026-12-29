//! Exact known-position verification in layer order. The projections share
//! weights; recurrent mixers still update their state in position order.
use crate::{
    attention_dispatch::{self, AttentionDispatch},
    attention_inputs::{KvSlot, KV_SLOT_BYTES},
    embedding,
    metal::{Encoder, Kernel, Slice},
    model_bindings::{Bindings, BoundMixer},
    output::{self, OutputDispatch},
    qwen35::{FFN, KV_WIDTH, RECURRENT_QKV, RECURRENT_RANK, VOCABULARY, WIDTH},
    recurrent_dispatch::{self, RecurrentDispatch},
    residual_rms,
};
use std::io;

const WIDTH_N: usize = WIDTH as usize;
const RANK_N: usize = RECURRENT_RANK as usize;

#[derive(Clone, Copy)]
struct Plane {
    base: Slice,
    words: usize,
}
impl Plane {
    fn at(self, i: usize) -> Slice {
        Slice {
            buffer: self.base.buffer,
            byte_offset: self.base.byte_offset + i * self.words * 4,
        }
    }
}

pub(crate) struct BatchScratch {
    pub byte_len: usize,
    n: usize,
    hidden: Plane,
    norm: Plane,
    qkv: Plane,
    z: Plane,
    alpha: Plane,
    beta: Plane,
    gates: Plane,
    mixed: Plane,
    projected: Plane,
    activated: Plane,
    logits: Plane,
    tiles: Plane,
    token: Plane,
}

impl BatchScratch {
    pub(crate) fn new(buffer: usize, n: usize) -> io::Result<Self> {
        if !matches!(n, 2 | 4 | 8) {
            return Err(invalid());
        }
        let mut len = 0;
        let mut add = |width: usize| {
            let words = width.div_ceil(64) * 64;
            let base = Slice {
                buffer,
                byte_offset: len,
            };
            len += words * 4 * n;
            Plane { base, words }
        };
        let hidden = add(WIDTH_N);
        let norm = add(WIDTH_N);
        let qkv = add(RECURRENT_QKV as usize);
        let z = add(WIDTH_N);
        let alpha = add(RANK_N);
        let beta = add(RANK_N);
        let gates = add(2 * RANK_N);
        let mixed = add(WIDTH_N);
        let projected = add(WIDTH_N);
        let activated = add(FFN as usize);
        let logits = add(VOCABULARY as usize);
        let tiles = add(output::TILES * 2);
        let token = add(1);
        Ok(Self {
            byte_len: len,
            n,
            hidden,
            norm,
            qkv,
            z,
            alpha,
            beta,
            gates,
            mixed,
            projected,
            activated,
            logits,
            tiles,
            token,
        })
    }

    pub(crate) fn token(&self, slot: usize) -> Slice {
        self.token.at(slot)
    }
    pub(crate) fn logits(&self, slot: usize) -> Slice {
        self.logits.at(slot)
    }
}

pub(crate) struct BatchDispatch {
    attention: AttentionDispatch,
    recurrent: RecurrentDispatch,
    epsilon: f32,
}

impl BatchDispatch {
    pub(crate) fn new(capacity: usize, epsilon: f32) -> io::Result<Self> {
        Ok(Self {
            attention: AttentionDispatch::new(capacity, epsilon)?,
            recurrent: RecurrentDispatch::new(capacity, epsilon)?,
            epsilon,
        })
    }

    pub(crate) fn encode(
        &self,
        encoder: &mut impl Encoder,
        bindings: &Bindings,
        s: &BatchScratch,
        position: usize,
        ids: &[u32],
        checkpoints: Option<&Checkpoints>,
    ) -> io::Result<()> {
        if ids.len() != s.n
            || position
                .checked_add(s.n)
                .is_none_or(|end| end > bindings.workspace.capacity())
            || ids.iter().any(|&id| u64::from(id) >= VOCABULARY)
        {
            return Err(invalid());
        }
        let (q8, ff) = match s.n {
            2 => (Kernel::Q8Two, Kernel::FfnTwo),
            4 => (Kernel::Q8Four, Kernel::FfnFour),
            8 => (Kernel::Q8Eight, Kernel::FfnEight),
            _ => return Err(invalid()),
        };

        for (i, &id) in ids.iter().enumerate() {
            embedding::encode(encoder, &bindings.embedding, s.hidden.at(i), id)?;
        }
        encoder.buffer_barrier()?;
        let first = bindings.layers().first().ok_or_else(invalid)?.norm;
        for i in 0..s.n {
            residual_rms::encode(
                encoder,
                s.hidden.at(i),
                None,
                first,
                s.norm.at(i),
                self.epsilon,
            )?;
        }
        encoder.buffer_barrier()?;

        for (index, layer) in bindings.layers().iter().enumerate() {
            match &layer.mixer {
                BoundMixer::Recurrent { weights, work } => {
                    for (tensor, plane, rows) in [
                        (weights.qkv, s.qkv, RECURRENT_QKV as usize),
                        (weights.z, s.z, WIDTH_N),
                        (weights.alpha, s.alpha, RANK_N),
                        (weights.beta, s.beta, RANK_N),
                    ] {
                        project(encoder, q8, &[tensor], s.norm, plane, rows, WIDTH_N)?;
                    }
                    encoder.buffer_barrier()?;
                    for i in 0..s.n {
                        self.recurrent.mix_projected(
                            encoder,
                            weights,
                            &recurrent_dispatch::Workspace {
                                input: s.norm.at(i),
                                qkv: s.qkv.at(i),
                                z: s.z.at(i),
                                alpha: s.alpha.at(i),
                                beta: s.beta.at(i),
                                history: work.history,
                                gates: s.gates.at(i),
                                state: work.state,
                                mixed: s.mixed.at(i),
                                output: s.projected.at(i),
                            },
                            position + i,
                        )?;
                        if let Some(checkpoints) = checkpoints.filter(|_| i + 1 < s.n) {
                            checkpoints.save(encoder, index, i + 1, work.state, work.history)?;
                            encoder.buffer_barrier()?;
                        }
                    }
                    project(
                        encoder,
                        q8,
                        &[weights.output],
                        s.mixed,
                        s.projected,
                        WIDTH_N,
                        WIDTH_N,
                    )?;
                }
                BoundMixer::Attention { weights, work } => {
                    project(
                        encoder,
                        q8,
                        &[weights.query_gate],
                        s.norm,
                        s.qkv,
                        2 * WIDTH_N,
                        WIDTH_N,
                    )?;
                    let first =
                        KvSlot::new(position, bindings.workspace.capacity()).ok_or_else(invalid)?;
                    for (tensor, cache) in [
                        (weights.key, work.key_cache),
                        (weights.value, work.value_cache),
                    ] {
                        let base = Slice {
                            buffer: cache.buffer,
                            byte_offset: cache
                                .byte_offset
                                .checked_add(first.byte_offset)
                                .ok_or_else(invalid)?,
                        };
                        let slots = Plane {
                            base,
                            words: KV_SLOT_BYTES / 4,
                        };
                        project(
                            encoder,
                            q8,
                            &[tensor],
                            s.norm,
                            slots,
                            KV_WIDTH as usize,
                            WIDTH_N,
                        )?;
                    }
                    encoder.buffer_barrier()?;
                    for i in 0..s.n {
                        self.attention.mix_projected(
                            encoder,
                            weights,
                            &attention_dispatch::Workspace {
                                input: s.norm.at(i),
                                query_gate: s.qkv.at(i),
                                key_cache: work.key_cache,
                                value_cache: work.value_cache,
                                rotation_table: work.rotation_table,
                                mixed: s.mixed.at(i),
                                output: s.projected.at(i),
                                #[cfg(feature = "attention-chunked")]
                                partials: work.partials,
                            },
                            position + i,
                        )?;
                    }
                    project(
                        encoder,
                        q8,
                        &[weights.output],
                        s.mixed,
                        s.projected,
                        WIDTH_N,
                        WIDTH_N,
                    )?;
                }
            }
            encoder.buffer_barrier()?;
            for i in 0..s.n {
                residual_rms::encode(
                    encoder,
                    s.hidden.at(i),
                    Some(s.projected.at(i)),
                    layer.post_attention_norm,
                    s.norm.at(i),
                    self.epsilon,
                )?;
            }
            encoder.buffer_barrier()?;
            project(
                encoder,
                ff,
                &[layer.ffn_gate, layer.ffn_up],
                s.norm,
                s.activated,
                FFN as usize,
                WIDTH_N,
            )?;
            encoder.buffer_barrier()?;
            project(
                encoder,
                q8,
                &[layer.ffn_down],
                s.activated,
                s.projected,
                WIDTH_N,
                FFN as usize,
            )?;
            encoder.buffer_barrier()?;
            let next_norm = bindings
                .layers()
                .get(index + 1)
                .map_or(bindings.output_norm, |l| l.norm);
            for i in 0..s.n {
                residual_rms::encode(
                    encoder,
                    s.hidden.at(i),
                    Some(s.projected.at(i)),
                    next_norm,
                    s.norm.at(i),
                    self.epsilon,
                )?;
            }
            encoder.buffer_barrier()?;
        }

        project(
            encoder,
            q8,
            &[bindings.output],
            s.norm,
            s.logits,
            VOCABULARY as usize,
            WIDTH_N,
        )?;
        encoder.buffer_barrier()?;
        for i in 0..s.n {
            OutputDispatch::select(
                encoder,
                &output::Workspace {
                    normalized: s.norm.at(i),
                    logits: s.logits(i),
                    tiles: s.tiles.at(i),
                    token: s.token(i),
                },
            )?;
        }
        Ok(())
    }
}

fn project(
    encoder: &mut impl Encoder,
    kernel: Kernel,
    weights: &[Slice],
    input: Plane,
    out: Plane,
    rows: usize,
    cols: usize,
) -> io::Result<()> {
    let params = [
        rows as u32,
        (cols / 32) as u32,
        input.words as u32,
        out.words as u32,
    ];
    let mut bytes = [0; 16];
    for (b, p) in bytes.chunks_exact_mut(4).zip(params) {
        b.copy_from_slice(&p.to_le_bytes());
    }
    let bindings = match *weights {
        [a] => [a, input.base, out.base, out.base],
        [a, b] => [a, b, input.base, out.base],
        _ => return Err(invalid()),
    };
    let len = weights.len() + 2;
    encoder.dispatch(
        kernel,
        rows.div_ceil(4) as u32,
        128,
        &bindings[..len],
        Some((len, &bytes)),
    )
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "Invalid native LWIE verification batch",
    )
}

const STATE_BYTES: usize =
    RANK_N * crate::qwen35::RECURRENT_HEAD as usize * crate::qwen35::RECURRENT_HEAD as usize * 4;
const HISTORY_BYTES: usize = 3 * RECURRENT_QKV as usize * 4;

pub(crate) struct Checkpoints {
    buffer: usize,
    n: usize,
}
impl Checkpoints {
    pub(crate) fn new(buffer: usize, n: usize) -> io::Result<Self> {
        if !matches!(n, 2 | 4 | 8) {
            return Err(invalid());
        }
        Ok(Self { buffer, n })
    }
    pub(crate) fn byte_len(&self) -> usize {
        24 * (self.n - 1) * (STATE_BYTES + HISTORY_BYTES)
    }

    fn slots(&self, layer: usize, prefix: usize) -> io::Result<(Slice, Slice)> {
        if layer >= 32 || layer % 4 == 3 || prefix == 0 || prefix >= self.n {
            return Err(invalid());
        }
        let recurrent = layer - layer / 4;
        let byte_offset = (recurrent * (self.n - 1) + prefix - 1) * (STATE_BYTES + HISTORY_BYTES);
        let state = Slice {
            buffer: self.buffer,
            byte_offset,
        };
        Ok((
            state,
            Slice {
                byte_offset: byte_offset + STATE_BYTES,
                ..state
            },
        ))
    }

    fn save(
        &self,
        e: &mut impl Encoder,
        layer: usize,
        prefix: usize,
        state: Slice,
        history: Slice,
    ) -> io::Result<()> {
        let (to_state, to_history) = self.slots(layer, prefix)?;
        copy_recurrent(e, state, history, to_state, to_history)
    }

    /// Restore recurrent state for the accepted prefix. Attention simply
    /// rolls back its logical length; later slots are dead and overwritten.
    pub(crate) fn restore(
        &self,
        e: &mut impl Encoder,
        b: &Bindings,
        prefix: usize,
    ) -> io::Result<()> {
        for (index, layer) in b.layers().iter().enumerate() {
            if let BoundMixer::Recurrent { work, .. } = &layer.mixer {
                let (state, history) = self.slots(index, prefix)?;
                copy_recurrent(e, state, history, work.state, work.history)?;
            }
        }
        Ok(())
    }
}

fn copy_recurrent(
    e: &mut impl Encoder,
    state: Slice,
    history: Slice,
    to_state: Slice,
    to_history: Slice,
) -> io::Result<()> {
    let groups = (STATE_BYTES + HISTORY_BYTES).div_ceil(16 * 128) as u32;
    e.dispatch(
        Kernel::BatchStateCopy,
        groups,
        128,
        &[state, history, to_state, to_history],
        None,
    )
}
