//! Decode workspace layout for the exact Qwen3.5 text profile.
//! This module plans buffer ranges without opening a device.

use crate::{
    attention_dispatch,
    attention_inputs::{KvSlot, KV_SLOT_BYTES, ROTARY_PAIRS},
    ffn,
    metal::Slice,
    output,
    qwen35::{FFN, LAYERS, RECURRENT_HEAD, RECURRENT_QKV, RECURRENT_RANK, VOCABULARY, WIDTH},
    recurrent_dispatch,
};
use std::{io, mem::size_of};

const ALIGNMENT: usize = 256;
/// Query rows the chunk partials hold: a speculative pass reads up to
/// `ATTENTION_MAX_ROWS` positions at once, plain generation one.
#[cfg(feature = "attention-chunked")]
pub const PARTIAL_ROWS: usize = if cfg!(feature = "speculative") {
    attention_dispatch::ATTENTION_MAX_ROWS
} else {
    1
};
const FLOAT_BYTES: usize = size_of::<f32>();
const WIDTH_BYTES: usize = WIDTH as usize * FLOAT_BYTES;
const QKV_BYTES: usize = RECURRENT_QKV as usize * FLOAT_BYTES;
const RANK_BYTES: usize = RECURRENT_RANK as usize * FLOAT_BYTES;
const STATE_BYTES: usize =
    RECURRENT_RANK as usize * RECURRENT_HEAD as usize * RECURRENT_HEAD as usize * FLOAT_BYTES;
const HISTORY_BYTES: usize = 3 * QKV_BYTES;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Range {
    pub start: Slice,
    pub byte_len: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Persistent {
    Recurrent { history: Range, state: Range },
    Attention { key: Range, value: Range },
}

pub struct DecodeWorkspace {
    capacity: usize,
    hidden: Range,
    lengths: Vec<usize>,
    /// Per sequence, every layer's persistent ranges; placed `[layer][sequence]`.
    persistent: Vec<[Persistent; LAYERS]>,
    /// The sequence the single-sequence accessors (`persistent`,
    /// `reset_ranges`, `attention`, `recurrent`) answer for.
    selected: usize,
    normalized: Range,
    query_or_qkv: Range,
    z: Range,
    alpha: Range,
    beta: Range,
    gates: Range,
    mixed: Range,
    projected: Range,
    rotation: Range,
    logits: Range,
    tiles: Range,
    token: Range,
    #[cfg(feature = "attention-chunked")]
    partials: Range,
}

struct Arena {
    lengths: Vec<usize>,
    limit: usize,
}

impl Arena {
    fn place(&mut self, byte_len: usize) -> io::Result<Range> {
        if byte_len == 0 || byte_len > self.limit {
            return Err(invalid());
        }
        let offset = self.lengths.last().and_then(|&used| {
            let start = used.checked_add(ALIGNMENT - 1)? & !(ALIGNMENT - 1);
            let end = start.checked_add(byte_len)?;
            (end <= self.limit).then_some((start, end))
        });
        let byte_offset = if let Some((start, end)) = offset {
            *self
                .lengths
                .last_mut()
                .expect("an offset requires a buffer") = end;
            start
        } else {
            self.lengths.push(byte_len);
            0
        };
        Ok(Range {
            start: Slice {
                buffer: self.lengths.len() - 1,
                byte_offset,
            },
            byte_len,
        })
    }
}

impl DecodeWorkspace {
    /// Buffer slots are local to this workspace's buffer table. The executor
    /// remaps them once when it combines the workspace and resident weights.
    pub fn new(capacity: usize, device_limit: usize) -> io::Result<Self> {
        Self::with_sequences(capacity, device_limit, 1)
    }

    /// The same layout with `sequences` independent sequences, each with its
    /// own recurrent states, convolution rings and K/V caches of `capacity`
    /// positions; the scratch, the rotary table and the partials are shared.
    /// One sequence gives `new`'s layout byte for byte.
    pub fn with_sequences(
        capacity: usize,
        device_limit: usize,
        sequences: usize,
    ) -> io::Result<Self> {
        if sequences == 0 {
            return Err(invalid());
        }
        let last = capacity.checked_sub(1).ok_or_else(invalid)?;
        KvSlot::new(last, capacity).ok_or_else(invalid)?;
        let cache_bytes = capacity.checked_mul(KV_SLOT_BYTES).ok_or_else(invalid)?;
        let rotation_bytes = capacity
            .checked_mul(ROTARY_PAIRS * 2 * FLOAT_BYTES)
            .ok_or_else(invalid)?;

        let mut arena = Arena {
            lengths: Vec::new(),
            limit: device_limit,
        };
        let hidden = arena.place(WIDTH_BYTES)?;
        let normalized = arena.place(WIDTH_BYTES)?;
        let query_or_qkv = arena.place(QKV_BYTES.max(2 * WIDTH_BYTES))?;
        let z = arena.place(WIDTH_BYTES)?;
        let alpha = arena.place(RANK_BYTES)?;
        let beta = arena.place(RANK_BYTES)?;
        let gates = arena.place(2 * RANK_BYTES)?;
        let mixed = arena.place((FFN as usize * FLOAT_BYTES).max(WIDTH_BYTES))?;
        let projected = arena.place(WIDTH_BYTES)?;
        let rotation = arena.place(rotation_bytes)?;
        let logits = arena.place(VOCABULARY as usize * FLOAT_BYTES)?;
        let tiles = arena.place(output::TILES * 2 * FLOAT_BYTES)?;
        let token = arena.place(size_of::<u32>())?;
        #[cfg(feature = "attention-chunked")]
        let partials = arena.place(
            attention_dispatch::attention_partials_bytes(capacity, PARTIAL_ROWS)
                .ok_or_else(invalid)?,
        )?;

        let mut layers = vec![Vec::with_capacity(LAYERS); sequences];
        for layer in 0..LAYERS {
            for own in &mut layers {
                own.push(if layer % 4 == 3 {
                    Persistent::Attention {
                        key: arena.place(cache_bytes)?,
                        value: arena.place(cache_bytes)?,
                    }
                } else {
                    Persistent::Recurrent {
                        history: arena.place(HISTORY_BYTES)?,
                        state: arena.place(STATE_BYTES)?,
                    }
                });
            }
        }
        let persistent = layers
            .into_iter()
            .map(|own| own.try_into().map_err(|_| invalid()))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            lengths: arena.lengths,
            capacity,
            hidden,
            persistent,
            selected: 0,
            normalized,
            query_or_qkv,
            z,
            alpha,
            beta,
            gates,
            mixed,
            projected,
            rotation,
            logits,
            tiles,
            token,
            #[cfg(feature = "attention-chunked")]
            partials,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn hidden(&self) -> Range {
        self.hidden
    }
    pub fn buffer_lengths(&self) -> &[usize] {
        &self.lengths
    }
    pub fn rotation(&self) -> Range {
        self.rotation
    }
    /// Chunk partials of the chunked attention reader, shared by all attention layers.
    #[cfg(feature = "attention-chunked")]
    pub fn partials(&self) -> Range {
        self.partials
    }
    /// The selected sequence's persistent ranges.
    pub fn persistent(&self) -> &[Persistent; LAYERS] {
        &self.persistent[self.selected]
    }
    /// Sequence `s`'s persistent ranges.
    pub fn persistent_of(&self, s: usize) -> Option<&[Persistent; LAYERS]> {
        self.persistent.get(s)
    }
    /// Sequences this workspace holds.
    pub fn sequences(&self) -> usize {
        self.persistent.len()
    }
    /// The sequence the single-sequence accessors answer for.
    pub fn selected(&self) -> usize {
        self.selected
    }

    /// Make `s` the sequence the single-sequence accessors answer for.
    pub fn select(&mut self, s: usize) -> io::Result<()> {
        if s >= self.sequences() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "No such sequence",
            ));
        }
        self.selected = s;
        Ok(())
    }

    /// Start a fresh session of the selected sequence by zeroing these
    /// ranges. K/V slots beyond the causal prefix are never read and each
    /// active slot is overwritten first.
    pub fn reset_ranges(&self) -> impl Iterator<Item = Range> + '_ {
        reset_ranges(self.persistent())
    }

    /// The ranges that start a fresh session of sequence `s`; none of
    /// another sequence's.
    pub fn reset_ranges_of(&self, s: usize) -> Option<impl Iterator<Item = Range> + '_> {
        self.persistent_of(s).map(reset_ranges)
    }

    pub fn output(&self) -> output::Workspace {
        output::Workspace {
            normalized: self.normalized.start,
            logits: self.logits.start,
            tiles: self.tiles.start,
            token: self.token.start,
        }
    }

    pub fn ffn(&self) -> ffn::Workspace {
        ffn::Workspace {
            normalized: self.normalized.start,
            activated: self.mixed.start,
            projected: self.projected.start,
        }
    }

    /// Layer `layer`'s attention workspace on the selected sequence's cache.
    pub fn attention(&self, layer: usize) -> Option<attention_dispatch::Workspace> {
        self.attention_of(layer, self.selected)
    }

    /// Layer `layer`'s attention workspace on sequence `s`'s cache.
    pub fn attention_of(&self, layer: usize, s: usize) -> Option<attention_dispatch::Workspace> {
        let Persistent::Attention { key, value } = *self.persistent_of(s)?.get(layer)? else {
            return None;
        };
        Some(attention_dispatch::Workspace {
            input: self.normalized.start,
            query_gate: self.query_or_qkv.start,
            key_cache: key.start,
            value_cache: value.start,
            rotation_table: self.rotation.start,
            mixed: self.mixed.start,
            output: self.projected.start,
            #[cfg(feature = "attention-chunked")]
            partials: self.partials.start,
        })
    }

    /// Layer `layer`'s recurrent workspace on the selected sequence's state.
    pub fn recurrent(&self, layer: usize) -> Option<recurrent_dispatch::Workspace> {
        self.recurrent_of(layer, self.selected)
    }

    /// Layer `layer`'s recurrent workspace on sequence `s`'s state and ring.
    pub fn recurrent_of(&self, layer: usize, s: usize) -> Option<recurrent_dispatch::Workspace> {
        let Persistent::Recurrent { history, state } = *self.persistent_of(s)?.get(layer)? else {
            return None;
        };
        Some(recurrent_dispatch::Workspace {
            input: self.normalized.start,
            qkv: self.query_or_qkv.start,
            z: self.z.start,
            alpha: self.alpha.start,
            beta: self.beta.start,
            gates: self.gates.start,
            history: history.start,
            state: state.start,
            mixed: self.mixed.start,
            output: self.projected.start,
        })
    }
}

fn reset_ranges(layers: &[Persistent; LAYERS]) -> impl Iterator<Item = Range> + '_ {
    layers
        .iter()
        .filter_map(|layer| match *layer {
            Persistent::Recurrent { history, state } => Some([history, state]),
            Persistent::Attention { .. } => None,
        })
        .flatten()
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "Decode workspace exceeds device limits",
    )
}
