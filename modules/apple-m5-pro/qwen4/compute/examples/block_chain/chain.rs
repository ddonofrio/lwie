//! The dense part of the blocks as a chain of dispatches.

use lwie_qwen4_metal::dense::Weights;
use lwie_qwen4_metal::dense_product::{DenseProducts, Rows, Shape, MOST_ROWS};
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::metal::{Command, Device, Pipeline, Running, View};
use lwie_qwen4_metal::qwen4::{Mix, Mixer, Trunk, STREAMS, STREAM_WIDTH, WIDTH};
use lwie_qwen4_metal::stream_mix::{MixWeights, Norm, Scratch, StreamMixes};
use std::io;

const PARTS: &str = include_str!("parts.metal");
/// Threads of a group of `parts.metal`.
const THREADS: usize = 256;
const WIDE: usize = WIDTH as usize;
/// What a mixer's input products write for each row, at most.
const MIXER_VALUES: usize = 12_288 + 64;
/// What the output matrix of a mixer reads.
const MIXER_OUT: usize = 4096;

/// How the work of a block is cut into dispatches that wait for each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    /// The chain of issue #54: two dispatches for a mix, and no other for adds.
    Fused,
    /// The same, with the scales of the streams computed once in a mix.
    Once,
    /// A mix as Splash cuts it: the norm, which adds the output of the block
    /// before, then the two products with the arithmetic around them.
    Splash,
    /// As Splash cuts it, but the dispatch that adds leaves the scales alone, and
    /// the first product norms.
    Given,
    /// Adds, norms, activations, gates and products apart.
    Split,
}

/// What a chain runs of its work. Without a piece the results mean nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Work {
    pub mixes: bool,
    /// The dispatches between the mixes.
    pub rest: bool,
    /// Writes the streams again before every mix, as the end of a block does.
    pub rewrites: bool,
}

impl Work {
    pub const ALL: Self = Self {
        mixes: true,
        rest: true,
        rewrites: false,
    };
}

/// Commits each half of a mix and each piece between two mixes as a command of its own.
pub struct Split {
    device: Device,
    /// Whether each command holds half a mix.
    pub running: Vec<(bool, Running)>,
}

impl Split {
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            running: Vec::new(),
        }
    }

    fn end(&mut self, command: &mut Command, mix: bool) {
        let next = self.device.command().expect("Metal gives another command");
        self.running
            .push((mix, std::mem::replace(command, next).commit()));
    }
}

/// A matrix of the model, ready to bind.
struct Matrix {
    shape: Shape,
    view: View,
}

struct Block {
    mixer_mix: MixWeights,
    /// The products of the mixer's input. They run at the same time.
    mixer_in: Vec<Matrix>,
    /// The values that each step between them and the output reads.
    steps: Vec<usize>,
    mixer_out: Matrix,
    expert_mix: MixWeights,
    router: Matrix,
    shared_in: [Matrix; 2],
    shared_out: Matrix,
}

struct Parts {
    norm: Pipeline,
    low: Pipeline,
    gate: Pipeline,
    add: Pipeline,
    copy: Pipeline,
}

struct Memory {
    streams: View,
    normed: View,
    low_product: View,
    gates: View,
    mixed: View,
    mixer: View,
    step: View,
    branch: View,
    router: View,
    shared: View,
    scratch: Scratch,
}

pub struct Chain {
    blocks: Vec<Block>,
    output_mix: MixWeights,
    products: DenseProducts,
    mixes: StreamMixes,
    once: StreamMixes,
    given: StreamMixes,
    normed: StreamMixes,
    parts: Parts,
    memory: Memory,
    /// The streams that each pass starts from.
    start: Vec<f32>,
}

/// One pass as it is encoded.
struct Pass<'a> {
    chain: &'a Chain,
    command: &'a mut Command,
    cut: Cut,
    waits: bool,
    rows: usize,
    dispatches: usize,
    links: usize,
    /// An output that the next norm adds.
    branch: bool,
    work: Work,
    split: Option<&'a mut Split>,
    /// The dispatches of the commands before this one.
    ended: usize,
}

/// What a pass encoded.
#[derive(Debug, Clone, Copy)]
pub struct Count {
    pub dispatches: usize,
    /// Dispatches, or groups of them, that wait for the one before.
    pub links: usize,
}

impl Chain {
    pub fn new(
        device: &Device,
        weights: &Weights,
        trunk: &Trunk<'_>,
        start: Vec<f32>,
    ) -> io::Result<Self> {
        let matrix = |tensor: &Tensor| {
            io::Result::Ok(Matrix {
                shape: Shape::of(tensor),
                view: weights.view(tensor)?.clone(),
            })
        };
        let blocks = trunk
            .layers
            .iter()
            .map(|layer| {
                let (inputs, steps, output) = match &layer.mixer {
                    Mixer::Recurrent(own) => {
                        (vec![own.qkv_gate, own.beta_alpha], vec![12_288], own.output)
                    }
                    // The queries stand for all that the store of keys and values reads.
                    Mixer::Attention(own) => (
                        vec![own.q, own.k, own.v, own.indexer_q, own.indexer_k],
                        vec![8192, MIXER_OUT],
                        own.output,
                    ),
                };
                let experts = &layer.experts;
                Ok(Block {
                    mixer_mix: MixWeights::new(weights, &layer.mixer_mix)?,
                    mixer_in: inputs.into_iter().map(matrix).collect::<io::Result<_>>()?,
                    steps,
                    mixer_out: matrix(output)?,
                    expert_mix: MixWeights::new(weights, &layer.expert_mix)?,
                    router: matrix(experts.router)?,
                    shared_in: [matrix(experts.shared_gate)?, matrix(experts.shared_up)?],
                    shared_out: matrix(experts.shared_down)?,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;

        let mut shapes = Vec::new();
        for (layer, block) in trunk.layers.iter().zip(&blocks) {
            let mixes = [&layer.mixer_mix, &layer.expert_mix]
                .into_iter()
                .flat_map(|mix: &Mix<'_>| [mix.down, mix.up]);
            shapes.extend(mixes.map(|tensor| (Shape::of(tensor), false)));
            shapes.extend(
                block
                    .mixer_in
                    .iter()
                    .chain(&block.shared_in)
                    .chain([&block.router])
                    .map(|matrix| (matrix.shape, false)),
            );
            shapes.extend(
                [&block.mixer_out, &block.shared_out]
                    .into_iter()
                    .flat_map(|matrix| [(matrix.shape, false), (matrix.shape, true)]),
            );
        }
        shapes.extend(
            [trunk.output_mix.down, trunk.output_mix.up].map(|tensor| (Shape::of(tensor), false)),
        );

        let plain = device.library(PARTS, &[])?;
        let rows = |values: usize| {
            io::Result::Ok(
                device
                    .buffer(MOST_ROWS * values * size_of::<f32>())?
                    .whole(),
            )
        };
        let wide = STREAM_WIDTH as usize;
        assert_eq!(start.len(), MOST_ROWS * wide);
        Ok(Self {
            blocks,
            output_mix: MixWeights::new(weights, &trunk.output_mix)?,
            products: DenseProducts::new(device, &shapes)?,
            // The machine is the one that the choices are for.
            mixes: StreamMixes::with(
                device,
                |half, norm, rows| half.choice(norm, rows),
                |_| Norm::Each,
            )?,
            once: StreamMixes::with(
                device,
                |half, norm, rows| half.choice(norm, rows),
                |_| Norm::Once,
            )?,
            given: StreamMixes::with(
                device,
                |half, norm, rows| half.choice(norm, rows),
                |_| Norm::Given,
            )?,
            normed: StreamMixes::with(
                device,
                |half, norm, rows| half.choice(norm, rows),
                |_| Norm::Before,
            )?,
            parts: Parts {
                norm: plain.pipeline("part_norm", THREADS)?,
                low: plain.pipeline("part_low", THREADS)?,
                gate: plain.pipeline("part_gate", THREADS)?,
                add: plain.pipeline("part_add", THREADS)?,
                copy: plain.pipeline("part_copy", THREADS)?,
            },
            memory: Memory {
                streams: rows(wide)?,
                normed: rows(wide)?,
                low_product: rows(260)?,
                gates: rows(wide)?,
                mixed: rows(WIDE)?,
                mixer: rows(MIXER_VALUES)?,
                step: rows(MIXER_OUT)?,
                branch: rows(WIDE)?,
                router: rows(256)?,
                shared: rows(2 * 512)?,
                scratch: Scratch::new(device)?,
            },
            start,
        })
    }

    /// Encodes the 40 blocks and the output mix. Without `waits` the dispatches
    /// may run at once, and their results mean nothing.
    pub fn encode(&self, command: &mut Command, cut: Cut, waits: bool, rows: usize) -> Count {
        self.encode_work(command, cut, waits, rows, Work::ALL, None)
    }

    /// `encode` for some of the work, in many commands if there is a `split`.
    pub fn encode_work(
        &self,
        command: &mut Command,
        cut: Cut,
        waits: bool,
        rows: usize,
        work: Work,
        split: Option<&mut Split>,
    ) -> Count {
        let mut pass = Pass {
            chain: self,
            command,
            cut,
            waits,
            rows,
            dispatches: 0,
            links: 0,
            branch: false,
            work,
            split,
            ended: 0,
        };
        for block in &self.blocks {
            pass.block(block);
        }
        pass.mix(&self.output_mix);
        Count {
            dispatches: pass.dispatches,
            links: pass.links,
        }
    }

    /// Puts the streams back.
    ///
    /// # Safety
    /// No command uses the chain.
    pub unsafe fn reset(&self) {
        // SAFETY: the caller leaves the streams to this call.
        unsafe { self.memory.streams.write(0, &self.start) }
    }

    /// The row that the output mix of the last pass gave.
    ///
    /// # Safety
    /// No command uses the chain.
    pub unsafe fn mixed(&self, rows: usize) -> Vec<f32> {
        // SAFETY: as above.
        unsafe { self.memory.mixed.read(0, rows * WIDE) }
    }
}

impl<'a> Pass<'a> {
    /// What follows waits for what came before.
    fn link(&mut self) {
        if self.dispatches > 0 {
            self.links += 1;
            if self.waits {
                self.command.barrier();
            }
        }
    }

    /// Ends a command, if the pass has more than one.
    fn end(&mut self, mix: bool) {
        if self.dispatches == self.ended {
            return;
        }
        if let Some(split) = &mut self.split {
            split.end(self.command, mix);
            self.ended = self.dispatches;
        }
    }

    fn part(&mut self, pipeline: &Pipeline, views: &[&View], constants: &[u32], groups: usize) {
        self.command.dispatch(pipeline, views, constants, groups);
        self.dispatches += 1;
    }

    fn product(&mut self, matrix: &Matrix, input: &View, output: &View) {
        let (input, output) = (
            Rows {
                view: input,
                stride: matrix.shape.inputs,
            },
            Rows {
                view: output,
                stride: matrix.shape.outputs,
            },
        );
        self.chain.products.encode(
            self.command,
            matrix.shape,
            &matrix.view,
            input,
            output,
            self.rows,
        );
        self.dispatches += 1;
    }

    fn mix(&mut self, mix: &MixWeights) {
        let (chain, rows) = (self.chain, self.rows);
        let Memory {
            streams,
            normed,
            low_product,
            gates,
            mixed,
            branch,
            scratch,
            ..
        } = &chain.memory;
        if self.work.rewrites {
            self.link();
            self.part(
                &chain.parts.add,
                &[streams, branch, &scratch.weights],
                &[],
                rows * WIDE / THREADS,
            );
        }
        if !self.work.mixes {
            return;
        }
        self.end(false);
        self.link();
        if let Cut::Fused | Cut::Once = self.cut {
            let mixes = if self.cut == Cut::Once {
                &chain.once
            } else {
                &chain.mixes
            };
            mixes.encode_down(self.command, mix, streams, None, scratch, rows);
            self.dispatches += 1;
            self.end(true);
            self.link();
            mixes.encode_up(
                self.command,
                mix,
                streams,
                scratch,
                Rows {
                    view: mixed,
                    stride: mix.up_shape.outputs / STREAMS as usize,
                },
                rows,
            );
            self.dispatches += 1;
            self.end(true);
            return;
        }
        if let Cut::Given | Cut::Splash = self.cut {
            let mixes = if self.cut == Cut::Given {
                &chain.given
            } else {
                &chain.normed
            };
            let added = std::mem::take(&mut self.branch).then_some(branch);
            // It waits for a dispatch of its own that norms.
            mixes.encode_down(self.command, mix, streams, added, scratch, rows);
            self.dispatches += 2;
            self.links += 1;
            self.link();
            mixes.encode_up(
                self.command,
                mix,
                streams,
                scratch,
                Rows {
                    view: mixed,
                    stride: mix.up_shape.outputs / STREAMS as usize,
                },
                rows,
            );
            self.dispatches += 1;
            return;
        }
        self.part(
            &chain.parts.norm,
            &[streams, &mix.norm, normed],
            &[],
            rows * STREAMS as usize,
        );
        self.link();
        let (down, up) = (
            Matrix {
                shape: mix.down_shape,
                view: mix.down.clone(),
            },
            Matrix {
                shape: mix.up_shape,
                view: mix.up.clone(),
            },
        );
        self.product(&down, normed, low_product);
        self.link();
        self.part(
            &chain.parts.low,
            &[low_product, &scratch.low, &scratch.weights],
            &[down.shape.outputs as u32],
            rows,
        );
        self.link();
        self.product(&up, &scratch.low, gates);
        self.link();
        self.part(
            &chain.parts.gate,
            &[normed, gates, mixed],
            &[],
            rows * WIDE / THREADS,
        );
    }

    /// The product that ends a mixer or the experts, and its add into the streams.
    fn output(&mut self, matrix: &Matrix, input: &View) {
        let chain = self.chain;
        let Memory {
            streams,
            branch,
            scratch,
            ..
        } = &chain.memory;
        self.link();
        if let Cut::Fused | Cut::Once = self.cut {
            let input = Rows {
                view: input,
                stride: matrix.shape.inputs,
            };
            chain.products.encode_add(
                self.command,
                matrix.shape,
                &matrix.view,
                input,
                streams,
                &scratch.weights,
                self.rows,
            );
            self.dispatches += 1;
            return;
        }
        self.product(matrix, input, branch);
        if let Cut::Splash | Cut::Given = self.cut {
            self.branch = true;
            return;
        }
        self.link();
        self.part(
            &chain.parts.add,
            &[streams, branch, &scratch.weights],
            &[],
            self.rows * WIDE / THREADS,
        );
    }

    fn block(&mut self, block: &Block) {
        let chain = self.chain;
        let Memory {
            mixed,
            mixer,
            step,
            router,
            shared,
            ..
        } = &chain.memory;
        let span = |view: &View, first: usize, matrix: &Matrix| {
            view.part(
                first * size_of::<f32>(),
                self.rows * matrix.shape.outputs * size_of::<f32>(),
            )
            .expect("the memory holds every output")
        };
        let mut first = 0;
        let mixer_outputs: Vec<_> = block
            .mixer_in
            .iter()
            .map(|matrix| {
                let view = span(mixer, first, matrix);
                first += self.rows * matrix.shape.outputs;
                view
            })
            .collect();
        let shared_outputs = [
            span(shared, 0, &block.shared_in[0]),
            span(shared, self.rows * 512, &block.shared_in[1]),
        ];

        self.mix(&block.mixer_mix);
        if !self.work.rest {
            self.mix(&block.expert_mix);
            return;
        }
        self.link();
        for (matrix, output) in block.mixer_in.iter().zip(&mixer_outputs) {
            self.product(matrix, mixed, output);
        }
        for (index, &inputs) in block.steps.iter().enumerate() {
            self.link();
            // The second step of an attention block writes over what the first left.
            let (from, to) = if index == 0 {
                (mixer, step)
            } else {
                (step, mixer)
            };
            self.part(
                &chain.parts.copy,
                &[from, to],
                &[inputs as u32, MIXER_OUT as u32],
                self.rows * MIXER_OUT / THREADS,
            );
        }
        self.output(
            &block.mixer_out,
            if block.steps.len() == 1 { step } else { mixer },
        );

        self.mix(&block.expert_mix);
        self.link();
        self.product(&block.router, mixed, router);
        self.link();
        for (matrix, output) in block.shared_in.iter().zip(&shared_outputs) {
            self.product(matrix, mixed, output);
        }
        // The kernel of the experts multiplies gate and up as it reads them. Here
        // the last product reads one of the two.
        self.output(&block.shared_out, &shared_outputs[1]);
    }
}
