//! Resolve GGUF tensor bindings and decode workspaces once, before generation.

use crate::{
    attention_dispatch as attention,
    decode_workspace::{DecodeWorkspace, Range},
    embedding_table::{EmbeddingTable, HELD_ROWS, ROW_BYTES, SLOT_BYTES},
    gguf::{Directory, Tensor},
    metal::Slice,
    qwen35::{self, Mixer},
    recurrent_dispatch as recurrent,
    weights::WeightPlan,
};
use std::io;

pub struct Upload {
    pub destination: Slice,
    pub source_offset: u64,
    pub byte_len: usize,
    pub split_ffn: bool,
    #[cfg(feature = "ffn-down-tile")]
    pub(crate) tile_down: bool,
}

pub enum BoundMixer {
    Recurrent {
        weights: recurrent::Weights,
        work: recurrent::Workspace,
    },
    Attention {
        weights: attention::Weights,
        work: attention::Workspace,
    },
}

pub struct BoundLayer {
    pub norm: Slice,
    pub post_attention_norm: Slice,
    pub ffn_gate: Slice,
    pub ffn_up: Slice,
    pub ffn_down: Slice,
    pub mixer: BoundMixer,
}

pub struct Bindings {
    pub workspace: DecodeWorkspace,
    pub embedding: EmbeddingTable,
    pub output_norm: Slice,
    pub output: Slice,
    #[cfg(feature = "vocab-prune")]
    pub(crate) vocab_prune: Option<Slice>,
    layers: Vec<BoundLayer>,
    lengths: Vec<usize>,
    uploads: Vec<Upload>,
}

impl Bindings {
    /// Build one table: workspace buffers first, resident weights after them.
    /// No allocations of GPU resources or reads of tensor payload occur here.
    pub fn new(directory: &Directory, capacity: usize, device_limit: usize) -> io::Result<Self> {
        Self::with_sequences(directory, capacity, device_limit, 1)
    }

    /// The same table over a workspace of `sequences` sequences
    /// (`DecodeWorkspace::with_sequences`); the layers start bound to
    /// sequence 0. One sequence gives `new`'s table.
    pub fn with_sequences(
        directory: &Directory,
        capacity: usize,
        device_limit: usize,
        sequences: usize,
    ) -> io::Result<Self> {
        Self::build(directory, capacity, device_limit, sequences, None)
    }

    /// The same table with the token table left in the file: its binding
    /// starts `offset` bytes into the buffer after the ones that
    /// `buffer_lengths` lists, and two of those hold its resident rows.
    pub fn with_mapped_table(
        directory: &Directory,
        capacity: usize,
        device_limit: usize,
        sequences: usize,
        offset: usize,
    ) -> io::Result<Self> {
        Self::build(directory, capacity, device_limit, sequences, Some(offset))
    }

    fn build(
        directory: &Directory,
        capacity: usize,
        device_limit: usize,
        sequences: usize,
        mapped: Option<usize>,
    ) -> io::Result<Self> {
        let layout = qwen35::bind(directory)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let workspace = DecodeWorkspace::with_sequences(capacity, device_limit, sequences)?;
        // Order recurrent and attention weights by their first use. Buffer
        // placement never inserts padding inside a tensor.
        let mut ordered = Vec::with_capacity(directory.tensors.len());
        if mapped.is_none() {
            ordered.push(layout.embedding);
        }
        for layer in &layout.layers {
            ordered.push(layer.common.norm);
            match layer.mixer {
                Mixer::Recurrent {
                    qkv,
                    gate,
                    convolution,
                    dt_bias,
                    a,
                    alpha,
                    beta,
                    norm,
                    output,
                } => ordered.extend([
                    qkv,
                    gate,
                    alpha,
                    beta,
                    convolution,
                    dt_bias,
                    a,
                    norm,
                    output,
                ]),
                Mixer::Attention {
                    q,
                    k,
                    v,
                    output,
                    q_norm,
                    k_norm,
                } => ordered.extend([q, k, v, q_norm, k_norm, output]),
            }
            ordered.extend([
                layer.common.post_attention_norm,
                layer.common.ffn_gate,
                layer.common.ffn_up,
                layer.common.ffn_down,
            ]);
        }
        ordered.extend([layout.output_norm, layout.output]);

        let limit = u64::try_from(device_limit).map_err(|_| invalid_binding())?;
        let plan = WeightPlan::new(ordered.iter().copied(), limit)?;
        let base = workspace.buffer_lengths().len();
        let mut lengths = workspace.buffer_lengths().to_vec();
        for &len in plan.buffer_lengths() {
            lengths.push(usize::try_from(len).map_err(|_| invalid_binding())?);
        }
        #[cfg(feature = "vocab-prune")]
        let vocab_prune = if crate::vocab_prune::ENABLED {
            let len = crate::vocab_prune::BYTES;
            if len > device_limit {
                return Err(invalid_binding());
            }
            let buffer = lengths.len();
            lengths.push(len);
            Some(Slice {
                buffer,
                byte_offset: 0,
            })
        } else {
            None
        };
        let mut place = |len: usize| {
            lengths.push(len);
            Slice {
                buffer: lengths.len() - 1,
                byte_offset: 0,
            }
        };
        let mapped = mapped.map(|offset| {
            let (rows, slots) = (place(HELD_ROWS * ROW_BYTES), place(SLOT_BYTES));
            EmbeddingTable::mapped(
                Slice {
                    buffer: slots.buffer + 1,
                    byte_offset: offset,
                },
                rows,
                slots,
            )
        });
        let upload = |tensor: &Tensor| -> io::Result<Upload> {
            let item = plan.placement(&tensor.name).ok_or_else(invalid_binding)?;
            let buffer = base.checked_add(item.buffer).ok_or_else(invalid_binding)?;
            let byte_offset = usize::try_from(item.offset).map_err(|_| invalid_binding())?;
            let byte_len = usize::try_from(item.len).map_err(|_| invalid_binding())?;
            let split_ffn = cfg!(feature = "split-ffn")
                && (tensor.name.ends_with(".ffn_gate.weight")
                    || tensor.name.ends_with(".ffn_up.weight"));
            Ok(Upload {
                destination: Slice {
                    buffer,
                    byte_offset,
                },
                source_offset: item.source,
                byte_len,
                split_ffn,
                #[cfg(feature = "ffn-down-tile")]
                tile_down: crate::ffn::TILE_DOWN && tensor.name.ends_with(".ffn_down.weight"),
            })
        };
        let resolve = |tensor: &Tensor| upload(tensor).map(|p| p.destination);
        let uploads = ordered
            .iter()
            .map(|&tensor| upload(tensor))
            .collect::<io::Result<_>>()?;

        let mut layers = Vec::with_capacity(layout.layers.len());
        for (index, layer) in layout.layers.iter().enumerate() {
            let mixer = match layer.mixer {
                Mixer::Recurrent {
                    qkv,
                    gate,
                    convolution,
                    dt_bias,
                    a,
                    alpha,
                    beta,
                    norm,
                    output,
                } => BoundMixer::Recurrent {
                    weights: recurrent::Weights {
                        qkv: resolve(qkv)?,
                        z: resolve(gate)?,
                        convolution: resolve(convolution)?,
                        dt_bias: resolve(dt_bias)?,
                        a: resolve(a)?,
                        alpha: resolve(alpha)?,
                        beta: resolve(beta)?,
                        norm: resolve(norm)?,
                        output: resolve(output)?,
                    },
                    work: workspace.recurrent(index).ok_or_else(invalid_binding)?,
                },
                Mixer::Attention {
                    q,
                    k,
                    v,
                    output,
                    q_norm,
                    k_norm,
                } => BoundMixer::Attention {
                    weights: attention::Weights {
                        query_gate: resolve(q)?,
                        key: resolve(k)?,
                        value: resolve(v)?,
                        query_norm: resolve(q_norm)?,
                        key_norm: resolve(k_norm)?,
                        output: resolve(output)?,
                    },
                    work: workspace.attention(index).ok_or_else(invalid_binding)?,
                },
            };
            let common = &layer.common;
            layers.push(BoundLayer {
                norm: resolve(common.norm)?,
                post_attention_norm: resolve(common.post_attention_norm)?,
                ffn_gate: resolve(common.ffn_gate)?,
                ffn_up: resolve(common.ffn_up)?,
                ffn_down: resolve(common.ffn_down)?,
                mixer,
            });
        }
        Ok(Self {
            embedding: match mapped {
                Some(table) => table,
                None => EmbeddingTable::resident(resolve(layout.embedding)?),
            },
            output_norm: resolve(layout.output_norm)?,
            output: resolve(layout.output)?,
            layers,
            workspace,
            lengths,
            uploads,
            #[cfg(feature = "vocab-prune")]
            vocab_prune,
        })
    }

    pub fn layers(&self) -> &[BoundLayer] {
        &self.layers
    }

    /// Bind every layer to sequence `s`'s recurrent states, rings and K/V
    /// caches. Every path that reads the persistent state through the layers
    /// or through the workspace's single-sequence accessors then acts on `s`.
    pub fn select(&mut self, s: usize) -> io::Result<()> {
        self.workspace.select(s)?;
        for (index, layer) in self.layers.iter_mut().enumerate() {
            match &mut layer.mixer {
                BoundMixer::Recurrent { work, .. } => {
                    *work = self
                        .workspace
                        .recurrent(index)
                        .ok_or_else(invalid_binding)?
                }
                BoundMixer::Attention { work, .. } => {
                    *work = self
                        .workspace
                        .attention(index)
                        .ok_or_else(invalid_binding)?
                }
            }
        }
        Ok(())
    }
    pub fn buffer_lengths(&self) -> &[usize] {
        &self.lengths
    }
    pub fn uploads(&self) -> &[Upload] {
        &self.uploads
    }
    pub fn reset_ranges(&self) -> impl Iterator<Item = Range> + '_ {
        self.workspace.reset_ranges()
    }
}

fn invalid_binding() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Invalid resident decode binding",
    )
}
