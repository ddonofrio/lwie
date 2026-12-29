//! The trunk's weights that stay in device memory: every tensor but the routed
//! experts and the n-gram table, in the bytes of the file.

use crate::gguf::Tensor;
use crate::qwen4::{Experts, Mix, Mixer, Trunk};
use crate::token_rows;

/// Tensors that share one device buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Embedding,
    Blocks,
    /// The dense tensors of the n-gram embedding.
    Ngram,
    /// The output mix and the head.
    Output,
}

impl Part {
    pub const ALL: [Self; 4] = [Self::Embedding, Self::Blocks, Self::Ngram, Self::Output];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Blocks => "blocks",
            Self::Ngram => "ngram",
            Self::Output => "output",
        }
    }
}

/// Every tensor starts at a multiple of this in its buffer.
pub const ALIGNMENT: u64 = 256;

#[derive(Debug, Clone, Copy)]
pub struct Placement<'a> {
    pub tensor: &'a Tensor,
    pub part: Part,
    /// From the start of the part's buffer.
    pub offset: u64,
}

/// Where each dense tensor goes. Blocks are in the order in which a pass reads them.
#[derive(Debug)]
pub struct Layout<'a> {
    pub placements: Vec<Placement<'a>>,
    /// The size of each buffer, in the order of `Part::ALL`.
    pub bytes: [u64; Part::ALL.len()],
    /// The embedding, if its rows come from the file. Then no buffer holds it.
    pub streamed: Option<&'a Tensor>,
}

impl<'a> Layout<'a> {
    pub fn new(trunk: &Trunk<'a>) -> Self {
        Self::with(trunk, false)
    }

    /// With `streams` the embedding stays in the file.
    pub fn with(trunk: &Trunk<'a>, streams: bool) -> Self {
        let mut layout = Self {
            placements: Vec::new(),
            bytes: [0; Part::ALL.len()],
            streamed: streams.then_some(trunk.embedding),
        };
        if !streams {
            layout.add(Part::Embedding, &[trunk.embedding]);
        }
        for layer in &trunk.layers {
            layout.mix(Part::Blocks, &layer.mixer_mix);
            match &layer.mixer {
                Mixer::Recurrent(own) => layout.add(
                    Part::Blocks,
                    &[
                        own.qkv_gate,
                        own.beta_alpha,
                        own.convolution,
                        own.a,
                        own.dt_bias,
                        own.norm,
                        own.output,
                    ],
                ),
                Mixer::Attention(own) => layout.add(
                    Part::Blocks,
                    &[
                        own.q,
                        own.k,
                        own.v,
                        own.q_norm,
                        own.k_norm,
                        own.indexer_q,
                        own.indexer_k,
                        own.indexer_q_norm,
                        own.indexer_k_norm,
                        own.output,
                    ],
                ),
            }
            layout.mix(Part::Blocks, &layer.expert_mix);
            // The routed experts, `gate`, `up` and `down`, belong to the expert store.
            let Experts {
                router,
                shared_router,
                shared_gate,
                shared_up,
                shared_down,
                gate: _,
                up: _,
                down: _,
            } = layer.experts;
            layout.add(
                Part::Blocks,
                &[router, shared_router, shared_gate, shared_up, shared_down],
            );
        }
        let ngram = &trunk.ngram;
        layout.add(
            Part::Ngram,
            &[
                ngram.key,
                ngram.key_norm,
                ngram.query_norm,
                ngram.value,
                ngram.convolution_norm,
                ngram.convolution,
            ],
        );
        layout.mix(Part::Output, &trunk.output_mix);
        layout.add(Part::Output, &[trunk.output]);
        layout
    }

    fn mix(&mut self, part: Part, mix: &Mix<'a>) {
        self.add(part, &[mix.norm, mix.down, mix.up]);
    }

    fn add(&mut self, part: Part, tensors: &[&'a Tensor]) {
        let end = &mut self.bytes[part as usize];
        for &tensor in tensors {
            let offset = end.next_multiple_of(ALIGNMENT);
            self.placements.push(Placement {
                tensor,
                part,
                offset,
            });
            *end = offset + tensor.bytes;
        }
    }

    /// With the rows of a streamed embedding that stay in memory.
    pub fn total(&self) -> u64 {
        self.bytes.iter().sum::<u64>() + self.streamed.map_or(0, |_| token_rows::BYTES)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use resident::Weights;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod resident {
    use super::{Layout, Part};
    use crate::files::ModelFiles;
    use crate::gguf::Tensor;
    use crate::metal::{Buffer, Device, View};
    use std::collections::HashMap;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const READERS: usize = 8;
    const PIECE: usize = 8 << 20;

    /// The dense weights in device buffers. Resolve each view once, before the
    /// commands that use it.
    #[derive(Debug)]
    pub struct Weights {
        /// None for a part without tensors.
        buffers: Vec<Option<Buffer>>,
        views: HashMap<String, View>,
    }

    impl Weights {
        pub fn load(device: &Device, files: &ModelFiles, layout: &Layout<'_>) -> io::Result<Self> {
            let buffers = layout
                .bytes
                .iter()
                .map(|&bytes| {
                    (bytes > 0)
                        .then(|| device.buffer(bytes as usize))
                        .transpose()
                })
                .collect::<io::Result<Vec<_>>>()?;
            let views = layout
                .placements
                .iter()
                .map(|place| {
                    let buffer = buffers[place.part as usize]
                        .as_ref()
                        .expect("a part with a tensor has a buffer");
                    let view = buffer
                        .view(place.offset as usize, place.tensor.bytes as usize)?
                        .in_file_order();
                    Ok((place.tensor.name.clone(), view))
                })
                .collect::<io::Result<HashMap<_, _>>>()?;

            let pieces: Vec<_> = layout
                .placements
                .iter()
                .flat_map(|place| {
                    (0..place.tensor.bytes as usize)
                        .step_by(PIECE)
                        .map(move |start| (place.tensor, start))
                })
                .collect();
            let next = AtomicUsize::new(0);
            let read = || {
                while let Some(&(tensor, start)) = pieces.get(next.fetch_add(1, Ordering::Relaxed))
                {
                    let length = PIECE.min(tensor.bytes as usize - start);
                    let target = views[&tensor.name].part(start, length)?;
                    // SAFETY: the pieces do not overlap, each goes to one thread, and
                    // no command uses the new buffers yet.
                    files.read(tensor, start as u64, unsafe { target.bytes_mut() })?;
                }
                io::Result::Ok(())
            };
            std::thread::scope(|scope| {
                let readers: Vec<_> = (0..READERS).map(|_| scope.spawn(read)).collect();
                readers
                    .into_iter()
                    .try_for_each(|reader| reader.join().expect("a reader does not panic"))
            })?;
            Ok(Self { buffers, views })
        }

        /// The bytes of a dense tensor of the model.
        pub fn view(&self, tensor: &Tensor) -> io::Result<&View> {
            self.views.get(&tensor.name).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("Tensor {} is not among the dense weights", tensor.name),
                )
            })
        }

        pub fn buffer(&self, part: Part) -> &Buffer {
            self.buffers[part as usize]
                .as_ref()
                .expect("the part has tensors")
        }
    }
}
