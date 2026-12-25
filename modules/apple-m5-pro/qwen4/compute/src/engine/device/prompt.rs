//! Reads a prompt, block after block over the chunks of a group.
//!
//! Three threads work at once. One prepares what a group needs from the host: its
//! tokens, its rotations and its n-gram rows. One reads the absent experts of the
//! next blocks into rooms. The caller's encodes, and waits only for those two.
//! `../../../../prompt-pass.md` lists the commands of a block.

use super::{invalid, Engine, Matrix, Mix, Session, FLOAT, ROW};
use crate::attention::choice::{Scoring, Seen};
use crate::attention::{
    self, ATTENDED, INDEX_QUERY_WIDTH, INDEX_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH,
};
use crate::decode::Format;
use crate::dense_product::{self, Choice, Decode, Rows, MOST_ROWS};
use crate::embedding::ROW_BYTES;
use crate::expert_step::Matrices;
use crate::expert_store::{self, Placed, Slots, CHUNK, STAGE_BYTES};
use crate::memory::EXPERT_BYTES;
use crate::metal::{Buffer, Command, Device, Library, Pipeline, Running, Times, View};
use crate::ngram::history::REACH;
use crate::ngram::kernels::{State as NgramState, FACTORS};
use crate::ngram::store::{Window, TOKEN_BYTES};
use crate::prompt::experts::{Operands as ExpertOperands, PromptExperts, Stage};
use crate::prompt::attention::{self as prompt_attention, ring, Attention, Ends, Memory};
use crate::prompt::product::{Form, Operand, Products, Staged, Stored};
use crate::prompt::{self, chunks, Forms, Mixes, Options, Part, Tile, ATTENTION_BATCH, ROOM};
use crate::qwen4::{EXPERTS, EXPERT_WIDTH, MIX_RANK, NGRAM_BLOCK, STREAMS};
use crate::recurrent::{self, Recurrent};
use crate::routing::store::{Load, Use};
use crate::routing::USED;
use crate::stream_mix::{self, MixWeights};
use std::cell::RefCell;
use std::collections::hash_map::{Entry, HashMap};
use std::io;
use std::ops::Range;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

/// The test of issue 178.
pub mod beside;

const ROUNDED: usize = size_of::<u16>();
const WIDE: usize = ROW * STREAMS as usize;
const INNER: usize = EXPERT_WIDTH as usize;
const RANK: usize = MIX_RANK as usize;
const WEIGHTS: usize = STREAMS as usize * FLOAT;
const PROJECTED: usize = Recurrent::PROJECTED_BYTES / FLOAT;
/// Widths of a row in recurrent.metal: the queries or keys, the values, and the factors.
const STATE_KEYS: usize = 2048;
const STATE_VALUES: usize = 4096;
const STATE_FACTORS: usize = 80;
/// Rows of a block in recurrent_blocks.metal, the heads, and the bytes of a block
/// solved for a value head.
const STATE_BLOCK: usize = prompt::state::BLOCK;
const STATE_HEADS: usize = STATE_VALUES / prompt::state::HEAD;
const STATE_KEY_HEADS: usize = STATE_KEYS / prompt::state::HEAD;
/// Threads of a threadgroup of `StateForm::Sums`.
const STATE_GROUP: usize = 256;
const SOLVED_BYTES: usize = 2304;
/// Rotated values of a position.
const ROTATION: usize = 64;
const SCORES: usize = EXPERTS as usize + 1;
/// Host memory sets. While the device reads one, the host fills the other.
const SETS: usize = 2;

/// What reading a prompt took.
#[derive(Debug, Default, Clone)]
pub struct Prompt {
    pub tokens: usize,
    pub chunks: usize,
    pub total: Duration,
    /// Experts read from the SSD, and the time in which they were read.
    pub reads: usize,
    pub reading: Duration,
    /// Groups of n-gram rows read from the SSD, and the time of all the fetches.
    pub ngram_reads: usize,
    pub fetching: Duration,
    /// The time in which this thread had nothing to encode until experts, routes
    /// or n-gram rows came.
    pub waiting: Duration,
    /// The time from the first command to the last, and the part of it in which
    /// the device ran one.
    pub span: Duration,
    pub busy: Duration,
    /// The part of `busy` of each stage, and its commands, with `Options::apart`.
    pub stages: Vec<(&'static str, Duration, usize)>,
    /// The time before the pass, for the room and the memory, and after it.
    pub before: Duration,
    pub after: Duration,
    /// Rows whose experts are not those of sums in f64, and the rows that
    /// `Options::checks` compared.
    pub strays: usize,
    pub checked: usize,
    /// Experts that `Options::prime` brought into the store.
    pub primed: usize,
    /// Those of them that were read from the SSD after the prompt, and the time of
    /// that. The others were converted from the rooms of the pass.
    pub primed_apart: usize,
    pub priming: Duration,
    /// Memory taken for the time of the prompt.
    pub memory: usize,
    /// The captured rows of the last `Options::window` tokens, in f32. The rows
    /// of a token lie together, at its position modulo the window. The draft reads
    /// them and drops the view before the next pass, because that pass gives their
    /// memory back to the expert store.
    pub window: Option<View>,
    /// Sets of rows that shared a list of blocks, and the blocks of all those lists.
    pub joined: [usize; 2],
}

impl<'a> From<&'a Matrix> for Operand<'a> {
    fn from(matrix: &'a Matrix) -> Self {
        Self { shape: matrix.shape, view: &matrix.view, arranged: true }
    }
}

/// The products of the mixes, each with the small step after it, by the format of the
/// matrix. `up` also goes by whether it gates the streams in FP32.
struct MixProducts {
    down: HashMap<Format, Pipeline>,
    up: HashMap<(Format, bool), Pipeline>,
    form: Mixes,
}

/// What a mix is told beside its matrices.
#[derive(Clone, Copy)]
struct MixRows<'a> {
    /// The outputs that the streams still lack, with their weights, the oldest first.
    waiting: &'a [(&'a View, &'a View)],
    /// Whether the streams keep the sum.
    stores: bool,
    /// Where the weights for the output of the block go, and the mixed rows in BF16.
    weights: &'a View,
    mixed: &'a View,
    /// Whether `Scratch::exact` has to hold the mixed rows too.
    keeps: bool,
    /// Whether the gates multiply the streams in FP32.
    exact: bool,
}

impl MixProducts {
    fn library(device: &Device, format: Format, tile: Tile, hold: bool, exact: bool) -> io::Result<Library> {
        let choice = Choice {
            tiles: true, matrix: true, simds: tile.simds, parts: 1, spread: true, rounded: true, direct: true, ahead: 0, short: false,
            blocks: false, slim: true, decode: Decode::Mantissa,
        };
        let mut macros = choice.macros(format, MOST_ROWS, false).to_vec();
        macros.extend([("SETS", tile.sets as i64), ("HOLD", hold.into()), ("EXACT", exact.into())]);
        device.library(&format!("{}\n{}", stream_mix::source(), prompt::MIXES_SOURCE), &macros)
    }

    /// `lwie_prompt_product` with the small step of a mix after it.
    fn staged(device: &Device, format: Format, staged: Staged) -> io::Result<Library> {
        const BF16_RESULT: i64 = 2;
        let (source, mut macros) = Form::Staged(staged).source(format, true, staged.simds, BF16_RESULT);
        macros.push(("MIX", 1));
        device.library(&source, &macros)
    }

    fn new<'a>(device: &Device, form: Mixes, mixes: impl IntoIterator<Item = &'a MixWeights>) -> io::Result<Self> {
        let (mut down, mut up) = (HashMap::new(), HashMap::new());
        for mix in mixes {
            let (first, second) = (mix.down_shape.format, mix.up_shape.format);
            if let Entry::Vacant(place) = down.entry(first) {
                place.insert(match form.staged {
                    Some(staged) => Self::staged(device, first, staged)?.pipeline("lwie_prompt_product", staged.simds * 32)?,
                    None => Self::library(device, first, form.down, form.hold, false)?.pipeline("lwie_prompt_mix_down", form.down.simds * 32)?,
                });
            }
            for exact in [false, true] {
                if let Entry::Vacant(place) = up.entry((second, exact)) {
                    let library = Self::library(device, second, form.up, form.hold, exact)?;
                    place.insert(library.pipeline("lwie_prompt_mix_up", form.up.simds * 32)?);
                }
            }
        }
        Ok(Self { down, up, form })
    }

    /// Threadgroups for the tiles of `rows` rows and blocks of the outputs.
    fn groups(tile: Tile, rows: usize, outputs: usize) -> usize {
        rows.div_ceil(16 * tile.sets) * outputs.div_ceil(tile.simds * 32)
    }

    /// The first half over some rows of the chunk.
    fn encode_down(&self, command: &mut Command, mix: &MixWeights, own: &MixRows<'_>, scratch: &Scratch, rows: &Range<usize>) -> io::Result<()> {
        let shape = mix.down_shape;
        let views = [
            &mix.down, &of_rows(&scratch.normed, rows, WIDE * ROUNDED)?, &of_rows(&scratch.low, rows, RANK * ROUNDED)?,
            &of_rows(own.weights, rows, WEIGHTS)?,
        ];
        let constants = [shape.inputs, shape.outputs, rows.len(), shape.inputs, 0].map(|value| value as u32);
        let groups = match self.form.staged {
            Some(staged) => Form::Staged(staged).groups(shape, rows.len()),
            None => Self::groups(self.form.down, rows.len(), shape.outputs),
        };
        command.dispatch(&self.down[&shape.format], &views, &constants, groups);
        Ok(())
    }

    /// The second half over the same rows.
    fn encode_up(
        &self, command: &mut Command, mix: &MixWeights, own: &MixRows<'_>, streams: &View, scratch: &Scratch, rows: &Range<usize>,
    ) -> io::Result<()> {
        let shape = mix.up_shape;
        let views = [
            &mix.up, &of_rows(&scratch.low, rows, RANK * ROUNDED)?, &of_rows(&scratch.normed, rows, WIDE * ROUNDED)?,
            &of_rows(streams, rows, WIDE * FLOAT)?, &of_rows(&scratch.scales, rows, WEIGHTS)?, &mix.norm,
            &of_rows(own.mixed, rows, ROW * ROUNDED)?, &of_rows(&scratch.exact, rows, ROW * FLOAT)?,
        ];
        let constants = [shape.inputs, shape.outputs, rows.len(), shape.inputs, ROW, own.keeps.into()].map(|value| value as u32);
        command.dispatch(&self.up[&(shape.format, own.exact)], &views, &constants, Self::groups(self.form.up, rows.len(), ROW));
        Ok(())
    }
}

/// Some rows of a view with `bytes` bytes for each.
fn of_rows(view: &View, rows: &Range<usize>, bytes: usize) -> io::Result<View> {
    view.part(rows.start * bytes, rows.len() * bytes)
}

/// How the recurrent state goes through the rows of a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StateForm {
    /// One row after another, with the operations of a plain step.
    Rows,
    /// The same operations and bits, laid out so that a thread reads fewer keys and
    /// queries.
    Sums,
    /// The same with two value heads in a SIMD group, those that share their keys.
    Pairs,
    /// In blocks of 16 rows in the matrix units, with keys and queries as two FP16
    /// parts. The state differs from that of `Rows` by rounding.
    Blocks,
}

impl StateForm {
    /// The first of these forms that the set has.
    fn of(forms: Forms) -> Self {
        if forms.has(Forms::STATE_BLOCKS) {
            Self::Blocks
        } else if forms.has(Forms::STATE_PAIRS) {
            Self::Pairs
        } else if forms.has(Forms::STATE_SUMS) {
            Self::Sums
        } else {
            Self::Rows
        }
    }
}

/// The recurrent state over the rows of a chunk.
struct StateKernels {
    form: StateForm,
    inputs: Pipeline,
    /// Only for the forms in blocks.
    solve: Option<Pipeline>,
    scan: Pipeline,
    outputs: Pipeline,
    keep: Pipeline,
}

/// What the recurrent state of a chunk reads and writes.
#[derive(Clone, Copy)]
struct StateRows<'a> {
    state: &'a View,
    tape: &'a View,
    weights: &'a recurrent::Weights,
    projected: &'a View,
    gates: &'a View,
    pairs: &'a View,
    values: &'a View,
    factors: &'a View,
    solved: &'a View,
    output: &'a View,
}

impl StateKernels {
    fn new(device: &Device, form: StateForm) -> io::Result<Self> {
        let library = recurrent_library(device)?;
        let own = state_library(device, form)?;
        let own = own.as_ref().unwrap_or(&library);
        let ([inputs, scan, outputs], solve) = match form {
            StateForm::Rows => ([("lwie_prompt_recurrent_inputs", 32), ("lwie_prompt_recurrent_scan", 512), ("lwie_prompt_recurrent_outputs", 32)], None),
            StateForm::Sums | StateForm::Pairs => ([
                ("lwie_prompt_sums_inputs", STATE_GROUP), ("lwie_prompt_sums_scan", STATE_GROUP), ("lwie_prompt_sums_outputs", STATE_GROUP),
            ], None),
            StateForm::Blocks => (
                [("lwie_prompt_blocks_inputs", 32), ("lwie_prompt_blocks_scan", 256), ("lwie_prompt_recurrent_outputs", 32)],
                Some(own.pipeline("lwie_prompt_blocks_solve", 128)?),
            ),
        };
        let kernel = |(name, threads)| own.pipeline(name, threads);
        Ok(Self {
            form, inputs: kernel(inputs)?, solve, scan: kernel(scan)?, outputs: kernel(outputs)?,
            keep: library.pipeline("lwie_prompt_recurrent_keep", 256)?,
        })
    }

    /// Advances the state and gives the output rows, after a barrier.
    fn encode(&self, command: &mut Command, views: &StateRows<'_>, chunk: &[u32; 5], rows: usize, ends: &Ends<'_>) -> io::Result<()> {
        self.encode_inputs(command, views, chunk, rows, ends)?;
        self.encode_scan(command, views, chunk, rows)?;
        command.barrier();
        ends(command, "recurrent step, scan")?;
        self.encode_outputs(command, views, chunk, rows);
        command.barrier();
        ends(command, "recurrent step, outputs")
    }

    /// What the scan reads, and a barrier after it. The chunk before has left its last
    /// rows in the tape.
    fn encode_inputs(&self, command: &mut Command, views: &StateRows<'_>, chunk: &[u32; 5], rows: usize, ends: &Ends<'_>) -> io::Result<()> {
        let StateRows { tape, weights, projected, gates, pairs, values, factors, solved, .. } = *views;
        let products = [tape, projected, gates, &weights.convolution, &weights.a, &weights.bias];
        let mut inputs = |own: &[&View], groups| {
            command.dispatch(&self.inputs, &[&products[..], own].concat(), chunk, groups);
            command.barrier();
            ends(command, "recurrent step, inputs")
        };
        match self.form {
            StateForm::Rows => {
                let [queries, keys] = Self::halves(pairs, rows)?;
                inputs(&[&queries, &keys, values, factors], rows * STATE_KEY_HEADS)
            }
            StateForm::Sums | StateForm::Pairs => {
                // Eight parts to a threadgroup. A part is one key head of 16 rows, eight
                // rows of a state, and one value head of eight rows.
                inputs(&[pairs, values, factors], rows.div_ceil(16) * STATE_KEY_HEADS / 8)
            }
            StateForm::Blocks => {
                let blocks = rows.div_ceil(STATE_BLOCK);
                inputs(&[pairs, values, factors], blocks * STATE_BLOCK * STATE_KEY_HEADS)?;
                let solve = self.solve.as_ref().expect("the forms in blocks solve them");
                command.dispatch(solve, &[pairs, factors, solved], chunk, blocks * STATE_KEY_HEADS);
                command.barrier();
                ends(command, "recurrent step, solve")
            }
        }
    }

    /// Walks the state through the rows, and keeps the last ones in the tape.
    fn encode_scan(&self, command: &mut Command, views: &StateRows<'_>, chunk: &[u32; 5], rows: usize) -> io::Result<()> {
        let StateRows { state, tape, projected, pairs, values, factors, solved, .. } = *views;
        match self.form {
            StateForm::Rows => {
                let [queries, keys] = Self::halves(pairs, rows)?;
                command.dispatch(&self.scan, &[state, &queries, &keys, values, factors], chunk, STATE_HEADS);
            }
            StateForm::Sums | StateForm::Pairs => {
                let heads = if self.form == StateForm::Sums { STATE_HEADS } else { STATE_KEY_HEADS };
                command.dispatch(&self.scan, &[state, pairs, values, factors], chunk, heads * 16 / 8);
            }
            StateForm::Blocks => command.dispatch(&self.scan, &[state, pairs, solved, values], chunk, STATE_HEADS),
        }
        command.dispatch(&self.keep, &[tape, projected], chunk, 8);
        Ok(())
    }

    fn encode_outputs(&self, command: &mut Command, views: &StateRows<'_>, chunk: &[u32; 5], rows: usize) {
        let StateRows { weights, projected, values, output, .. } = *views;
        let groups = match self.form {
            StateForm::Rows | StateForm::Blocks => rows * STATE_HEADS,
            StateForm::Sums | StateForm::Pairs => rows.div_ceil(8) * STATE_HEADS / 8,
        };
        command.dispatch(&self.outputs, &[values, projected, &weights.norm, output], chunk, groups);
    }

    /// The queries and the keys of `rows` rows for the form row by row.
    fn halves(pairs: &View, rows: usize) -> io::Result<[View; 2]> {
        let bytes = rows * STATE_KEYS * FLOAT;
        Ok([pairs.part(0, bytes)?, pairs.part(bytes, bytes)?])
    }

    /// Bytes of the solved blocks of `rows` rows.
    fn solved_bytes(form: StateForm, rows: usize) -> usize {
        if form == StateForm::Blocks { rows.div_ceil(STATE_BLOCK) * STATE_HEADS * SOLVED_BYTES } else { 0 }
    }
}

struct Kernels {
    products: Products,
    /// With `Forms::MIXES`.
    mixes: Option<MixProducts>,
    norm: Pipeline,
    low: Pipeline,
    mix: Pipeline,
    route: Pipeline,
    /// Scores the routed experts, and then `route` only scores the shared one.
    route_tiles: Option<Pipeline>,
    /// For each block, the factors of that kernel: of the weights, of the rows, and back.
    scales: Vec<[f32; 3]>,
    choose: Pipeline,
    activate: Pipeline,
    round: Pipeline,
    capture: Pipeline,
    ngram_keep: Pipeline,
    tail: Pipeline,
    recurrent: StateKernels,
    experts: PromptExperts,
    attention: Attention,
}

/// The kernels of a prompt, for one width of the chunks.
pub(super) struct Reader {
    width: usize,
    forms: Forms,
    mixes: Mixes,
    kernels: Kernels,
}

/// The largest power of two that keeps values up to `most` in FP16.
fn power(most: f32) -> f32 {
    assert!(most > 0.0 && most.is_finite(), "The router has no weights");
    (32_768.0 / most).log2().floor().exp2()
}

/// The factors of a block's router. Before the gates, whose values are below one, a
/// normed row has values up to the root of its width, and the mean of the streams
/// none above the largest of them.
fn factors(router: &View, norm: &View) -> [f32; 3] {
    // SAFETY: no command writes the weights.
    let most = |view: &View| unsafe { view.read::<f32>(0, view.length() / FLOAT) }.iter().fold(0.0_f32, |most, value| most.max(value.abs()));
    let (weights, rows) = (power(most(router)), power(most(norm) * (ROW as f32).sqrt()));
    [weights, rows, 1.0 / (weights * rows)]
}

/// Rows of the first chunk of a group whose experts `Options::checks` compares.
const CHECKED: usize = 64;

/// How many rows do not have the best eight experts by sums in f64.
fn strays(router: &[f32], rows: &[f32], chosen: &[u16]) -> usize {
    rows.chunks(ROW).zip(chosen.chunks(USED)).filter(|(row, chosen)| {
        let mut scores: Vec<(f64, u16)> = router.chunks(ROW).zip(0..)
            .map(|(own, expert)| (row.iter().zip(own).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum(), expert)).collect();
        scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        !scores[..USED].iter().all(|(_, expert)| chosen.contains(expert))
    }).count()
}

/// Rounds `values` values to BF16.
fn round(kernel: &Pipeline, command: &mut Command, from: &View, to: &View, values: usize) {
    command.dispatch::<u32>(kernel, &[from, to], &[], values.div_ceil(4 * 256));
}

impl Reader {
    fn new(engine: &Engine, options: &Options) -> io::Result<Self> {
        let device = &engine.device;
        let own = &engine.kernels;
        let mut products = Vec::new();
        let mut add = |shape, arranged, stored| products.push((shape, arranged, stored));
        for block in &own.blocks {
            for mix in [&block.mixer_mix, &block.expert_mix, &own.output_mix] {
                add(mix.down_shape, true, Stored::Float);
                add(mix.up_shape, true, Stored::Half);
            }
            let (apart, last) = block.mixer.matrices();
            apart.into_iter().chain([last]).for_each(|matrix| add(matrix.shape, true, Stored::Float));
        }
        for shape in [ngram_shape(WIDE), ngram_shape(ROW), shared_shape(ROW, INNER), shared_shape(INNER, ROW)] {
            add(shape, false, Stored::Float);
        }

        let forms = options.forms;
        let rows = device.library(prompt::ROWS_SOURCE, &[])?;
        let units = forms.has(Forms::ROUTER);
        let scales = if units { own.blocks.iter().map(|block| factors(&block.experts.router, &block.expert_mix.norm)).collect() } else { Vec::new() };
        let kernels = Kernels {
            products: Products::new(device, options.products, products)?,
            mixes: options.forms.has(Forms::MIXES).then(|| {
                let mixes = own.blocks.iter().flat_map(|block| [&block.mixer_mix, &block.expert_mix]).chain([&own.output_mix]);
                MixProducts::new(device, options.mixes, mixes)
            }).transpose()?,
            norm: rows.pipeline(if options.forms.has(Forms::MIX_ALONE) { "lwie_prompt_norm_alone" } else { "lwie_prompt_norm" }, 256)?,
            low: rows.pipeline("lwie_prompt_low", 64)?,
            mix: rows.pipeline("lwie_prompt_mix", 128)?,
            route: rows.pipeline("lwie_prompt_route", 256)?,
            route_tiles: units.then(|| route_tiles(device)).transpose()?,
            scales,
            choose: rows.pipeline("lwie_prompt_choose", 256)?,
            activate: rows.pipeline("lwie_prompt_activate", 128)?,
            round: rows.pipeline("lwie_prompt_round", 256)?,
            capture: rows.pipeline("lwie_prompt_capture", 128)?,
            ngram_keep: rows.pipeline("lwie_prompt_ngram_keep", 32)?,
            tail: rows.pipeline("lwie_prompt_tail", 32)?,
            recurrent: StateKernels::new(device, StateForm::of(forms))?,
            experts: PromptExperts::new(device, options.expert_form(), forms.has(Forms::SORT))?,
            attention: Attention::new(device, options.width, options.forms.together())?,
        };
        Ok(Self { width: options.width, forms, mixes: options.mixes, kernels })
    }
}

/// The kernel of `router.metal`.
fn route_tiles(device: &Device) -> io::Result<Pipeline> {
    device.library(prompt::ROUTER_SOURCE, &[])?.pipeline("lwie_prompt_route_tiles", 256)
}

/// Scores the routed experts of `rows` rows. `views` has the weights, the rows and the scores.
fn encode_route_tiles(command: &mut Command, kernel: &Pipeline, scales: &[f32; 3], views: &[&View; 3], rows: usize) {
    let [weights, factor, back] = scales.map(f32::to_bits);
    command.dispatch(kernel, views, &[rows as u32, weights, factor, back], rows.div_ceil(64));
}

fn recurrent_library(device: &Device) -> io::Result<Library> {
    device.safe_library(
        &format!("{}\n{}", recurrent::SOURCE, prompt::RECURRENT_SOURCE), &[("ROWS", 8), ("SIMD_GROUPS", 16)],
    )
}

/// The kernels of a form that has its own.
fn state_library(device: &Device, form: StateForm) -> io::Result<Option<Library>> {
    let (source, own) = match form {
        StateForm::Rows => return Ok(None),
        StateForm::Sums => (prompt::RECURRENT_SUMS_SOURCE, ("PAIRED", 0)),
        StateForm::Pairs => (prompt::RECURRENT_SUMS_SOURCE, ("PAIRED", 1)),
        StateForm::Blocks => (prompt::RECURRENT_BLOCKS_SOURCE, ("PAIRED", 0)),
    };
    let source = [recurrent::SOURCE, prompt::RECURRENT_SOURCE, source].join("\n");
    device.safe_library(&source, &[("ROWS", 8), ("SIMD_GROUPS", 16), own]).map(Some)
}

/// The key and the value matrix of the n-gram stage, in the order of the file.
fn ngram_shape(outputs: usize) -> dense_product::Shape {
    dense_product::Shape { format: Format::BF16, inputs: ROW, outputs }
}

fn shared_shape(inputs: usize, outputs: usize) -> dense_product::Shape {
    dense_product::Shape { format: Format::Q8_0, inputs, outputs }
}

/// Takes views of one buffer, one after another.
struct Spans {
    next: usize,
    most: usize,
    views: Vec<Range<usize>>,
}

impl Spans {
    fn new() -> Self {
        Self { next: 0, most: 0, views: Vec::new() }
    }

    /// Views of these sizes from `start` on. Gives their numbers.
    fn take<const N: usize>(&mut self, start: usize, sizes: [usize; N]) -> [usize; N] {
        self.next = start;
        sizes.map(|size| {
            self.views.push(self.next..self.next + size);
            self.next = (self.next + size).next_multiple_of(256);
            self.most = self.most.max(self.next);
            self.views.len() - 1
        })
    }

    fn views(&self, device: &Device) -> io::Result<Vec<View>> {
        let buffer = device.buffer(self.most)?;
        self.views.iter().map(|span| buffer.view(span.start, span.len())).collect()
    }
}

/// What the host prepares for one chunk.
struct HostRows {
    tokens: View,
    rotations: View,
    packed: View,
}

/// What a chunk keeps from one block to the next.
struct Chunk {
    streams: View,
    /// The output of the experts, until the next mix adds it with `weights`.
    output: View,
    weights: View,
    /// The rows that the experts read.
    input: View,
    chosen: View,
    routed: View,
    firsts: View,
    routes: View,
    work: View,
}

impl Chunk {
    /// Memory for up to `rows` rows.
    fn new(device: &Device, options: &Options, rows: usize) -> io::Result<(Self, usize)> {
        let mut spans = Spans::new();
        spans.take(0, [
            rows * ROW_BYTES, rows * ROW * FLOAT, rows * WEIGHTS, rows * ROW * ROUNDED,
            rows * USED * 2, rows * (USED + 1) * FLOAT, SCORES * 4, rows * USED * 2, PromptExperts::work_bytes(options.expert_form(), rows),
        ]);
        let mut views = spans.views(device)?.into_iter();
        let mut next = || views.next().expect("each span has a view");
        Ok((Self {
            streams: next(), output: next(), weights: next(), input: next(),
            chosen: next(), routed: next(), firsts: next(), routes: next(), work: next(),
        }, spans.most))
    }

    /// `rows` rows from row `first` on. The lists of the experts are those of all the rows.
    fn part(&self, first: usize, rows: usize) -> io::Result<Self> {
        let part = |view: &View, bytes: usize| view.part(first * bytes, rows * bytes);
        Ok(Self {
            streams: part(&self.streams, ROW_BYTES)?, output: part(&self.output, ROW * FLOAT)?, weights: part(&self.weights, WEIGHTS)?,
            input: part(&self.input, ROW * ROUNDED)?, chosen: part(&self.chosen, USED * 2)?, routed: part(&self.routed, (USED + 1) * FLOAT)?,
            firsts: self.firsts.clone(), routes: self.routes.clone(), work: self.work.clone(),
        })
    }
}

/// Memory that all the chunks use, one after another. The parts below the first
/// share their bytes.
struct Scratch {
    /// The mixed rows in f32 and in BF16, the output of a mixer, and the weights
    /// and the scales of its streams.
    exact: View,
    mixed: View,
    added: View,
    weights: View,
    scales: View,
    /// The two halves of a mix.
    normed: View,
    down: View,
    low: View,
    gates: View,
    /// The n-gram stage.
    embedded: View,
    ngram_input: View,
    ngram_keys: View,
    /// The recurrent step.
    projected: View,
    state_gates: View,
    /// The queries and then the keys, or both in the order of the blocks.
    state_pairs: View,
    state_values: View,
    state_factors: View,
    state_output: View,
    state_solved: View,
    /// The attention.
    queries: View,
    keys: View,
    values: View,
    index_keys: View,
    index_queries: View,
    rotated: View,
    rounded: View,
    scores: View,
    entry_weights: View,
    attended: View,
    /// The router and the shared expert.
    router_scores: View,
    shared_gate: View,
    shared_up: View,
    shared_hidden: View,
    /// The routed experts.
    hidden: View,
    outputs: View,
}

impl Scratch {
    /// For chunks of up to `rows` rows, with the bytes that it takes. `expert_rows` rows
    /// go through their routed experts at once. Without them there is no memory for
    /// these and for an attention block.
    fn new(device: &Device, options: &Options, rows: usize, expert_rows: Option<usize>) -> io::Result<(Self, usize)> {
        let mut spans = Spans::new();
        let (float, rounded) = (rows * FLOAT, rows * ROUNDED);
        spans.take(0, [float * ROW, rounded * ROW, float * ROW, rows * WEIGHTS, rows * WEIGHTS]);
        let start = spans.next;
        spans.take(start, [rounded * WIDE, float * (RANK + STREAMS as usize), rounded * RANK, rounded * WIDE]);
        spans.take(start, [float * ROW, rounded * ROW, float * WIDE]);
        spans.take(start, [
            float * PROJECTED, rows * Recurrent::GATE_BYTES, 2 * float * STATE_KEYS, float * STATE_VALUES,
            float * STATE_FACTORS, rounded * STATE_VALUES, StateKernels::solved_bytes(StateForm::of(options.forms), rows).max(FLOAT),
        ]);
        let attention = [
            float * QUERY_WIDTH, float * KEY_WIDTH, float * KEY_WIDTH, float * INDEX_WIDTH, float * INDEX_QUERY_WIDTH,
            float * OUTPUT_WIDTH, rounded * OUTPUT_WIDTH, ATTENTION_BATCH / 3 * 2, ATTENTION_BATCH / 3, rounded * OUTPUT_WIDTH,
        ];
        // A view of nothing has a word.
        spans.take(start, if expert_rows.is_some() { attention } else { [FLOAT; 10] });
        spans.take(start, [float * SCORES, float * INNER, float * INNER, rounded * INNER]);
        let routes = expert_rows.unwrap_or(1) * USED;
        spans.take(start, [routes * INNER * ROUNDED, routes * ROW * options.expert_form().output_bytes()]);
        let mut views = spans.views(device)?.into_iter();
        let mut take = || views.next().expect("each span has a view");
        let scratch = Self {
            exact: take(), mixed: take(), added: take(), weights: take(), scales: take(),
            normed: take(), down: take(), low: take(), gates: take(),
            embedded: take(), ngram_input: take(), ngram_keys: take(),
            projected: take(), state_gates: take(), state_pairs: take(), state_values: take(),
            state_factors: take(), state_output: take(), state_solved: take(),
            queries: take(), keys: take(), values: take(), index_keys: take(),
            index_queries: take(), rotated: take(), rounded: take(), scores: take(), entry_weights: take(), attended: take(),
            router_scores: take(), shared_gate: take(), shared_up: take(), shared_hidden: take(),
            hidden: take(), outputs: take(),
        };
        Ok((scratch, spans.most))
    }

    fn attention(&self) -> Memory<'_> {
        let Self { queries, keys, values, index_keys, index_queries, rotated, rounded, scores, entry_weights, attended, .. } = self;
        Memory { queries, keys, values, index_keys, index_queries, rotated, rounded, scores, entry_weights, attended }
    }
}

struct Work {
    /// The most rows of a chunk.
    rows: usize,
    host: Vec<Vec<HostRows>>,
    chunks: Vec<Chunk>,
    /// The rows of all the chunks, one after another, with `Forms::GROUPED`.
    whole: Option<Chunk>,
    scratch: Scratch,
    /// For every other chunk of a recurrent block, with `Forms::OVERLAP`.
    second: Option<Scratch>,
    /// The value rows and factors of the last `REACH` tokens and of a chunk, and the
    /// places of the rows that each row reads.
    ngram_values: View,
    ngram_factors: View,
    ngram_slots: View,
    rooms: Vec<Buffer>,
    memory: usize,
}

impl Work {
    /// For groups of `count` chunks of up to `rows` rows, a multiple of 64.
    fn new(device: &Device, options: &Options, rows: usize, count: usize) -> io::Result<Self> {
        let (mut memory, mut chunk_memory) = (0, 0);
        let mut made = |spans: &Spans| {
            memory += spans.most;
            spans.views(device).map(Vec::into_iter)
        };
        let next = |views: &mut std::vec::IntoIter<View>| views.next().expect("each span has a view");

        let mut spans = Spans::new();
        spans.take(0, [rows * 4, ring(options.width) * ROTATION * FLOAT, rows * TOKEN_BYTES]);
        let host = (0..SETS).map(|_| (0..count).map(|_| {
            let mut views = made(&spans)?;
            Ok(HostRows { tokens: next(&mut views), rotations: next(&mut views), packed: next(&mut views) })
        }).collect::<io::Result<_>>()).collect::<io::Result<_>>()?;

        let grouped = options.grouped();
        let (chunks, whole) = if grouped {
            let (whole, bytes) = Chunk::new(device, options, rows * count)?;
            chunk_memory += bytes;
            ((0..count).map(|index| whole.part(index * rows, rows)).collect::<io::Result<_>>()?, Some(whole))
        } else {
            let chunks = (0..count).map(|_| {
                let (chunk, bytes) = Chunk::new(device, options, rows)?;
                chunk_memory += bytes;
                Ok(chunk)
            }).collect::<io::Result<_>>()?;
            (chunks, None)
        };
        let (scratch, bytes) = Scratch::new(device, options, rows, Some(Self::expert_rows(options, rows, count)))?;
        let second = Self::overlaps(options, count).then(|| Scratch::new(device, options, rows, None)).transpose()?;
        let (second, more) = second.map_or((None, 0), |(second, bytes)| (Some(second), bytes));

        let mut spans = Spans::new();
        spans.take(0, [(REACH + rows) * ROW * FLOAT, (REACH + rows) * FACTORS * FLOAT, rows * 16]);
        let mut views = made(&spans)?;
        let [ngram_values, ngram_factors, ngram_slots] = [next(&mut views), next(&mut views), next(&mut views)];
        // A tap reads the row and those 3, 6 and 9 tokens before it.
        let slots: Vec<u32> = (0..rows as u32).flat_map(|row| [row, row + 3, row + 6, row + 9]).collect();
        // SAFETY: nothing else has the new memory.
        unsafe { ngram_slots.write(0, &slots) };

        let rooms = (0..options.rooms).map(|_| device.buffer(ROOM * STAGE_BYTES)).collect::<io::Result<Vec<_>>>()?;
        memory += chunk_memory + bytes + more + rooms.iter().map(Buffer::length).sum::<usize>();
        Ok(Self { rows, host, chunks, whole, scratch, second, ngram_values, ngram_factors, ngram_slots, rooms, memory })
    }

    /// Whether the chunks of a group overlap in the recurrent blocks. The stages cannot be
    /// told apart then, and the checks read the scratch rows of one chunk.
    fn overlaps(options: &Options, count: usize) -> bool {
        options.forms.has(Forms::OVERLAP) && count > 1 && !options.apart && !options.checks
    }

    /// The most rows whose routed experts run at once.
    fn expert_rows(options: &Options, rows: usize, count: usize) -> usize {
        if options.grouped() { rows * count } else { rows }
    }

    /// The bytes that `new` takes, within 1%.
    fn bytes(options: &Options, rows: usize, count: usize) -> usize {
        let routes = Self::expert_rows(options, rows, count) * USED;
        let host = ring(options.width) * ROTATION * FLOAT + rows * (TOKEN_BYTES + 4);
        let chunk = rows * (ROW_BYTES + ROW * FLOAT + ROW * ROUNDED + 128);
        let shared = rows * (2 * ROW * FLOAT + ROW * ROUNDED + 2 * WEIGHTS);
        let recurrent = rows * (Recurrent::PROJECTED_BYTES + Recurrent::GATE_BYTES
            + (2 * STATE_KEYS + STATE_VALUES + STATE_FACTORS) * FLOAT + STATE_VALUES * ROUNDED)
            + StateKernels::solved_bytes(StateForm::of(options.forms), rows);
        let router = rows * ((SCORES + 2 * INNER) * FLOAT + INNER * ROUNDED);
        let experts = routes * (INNER * ROUNDED + ROW * options.expert_form().output_bytes());
        let attention = rows * ((QUERY_WIDTH + 2 * KEY_WIDTH + INDEX_WIDTH + INDEX_QUERY_WIDTH + OUTPUT_WIDTH) * FLOAT
            + 2 * OUTPUT_WIDTH * ROUNDED) + ATTENTION_BATCH;
        let ngram = (REACH + rows) * (ROW + FACTORS) * FLOAT + rows * 16;
        let second = if Self::overlaps(options, count) { shared + recurrent.max(router) } else { 0 };
        SETS * count * host + count * chunk + shared + recurrent.max(experts).max(attention).max(router) + second + ngram
            + options.rooms * ROOM * STAGE_BYTES
    }
}

/// Whether the output of the block before waits in the chunk. The n-gram block adds it first.
fn waits(block: usize) -> bool {
    block > 0 && block != NGRAM_BLOCK
}

/// Rows of one chunk of the text.
struct Span {
    /// In the prompt.
    rows: Range<usize>,
    /// The position of the first row in the session.
    position: usize,
}

/// Experts of one block to read into the next room.
struct Job(Vec<u32>);

/// What the thread that prepares the groups has done.
enum Prepared {
    /// The tokens of the group are in this set.
    Tokens(usize),
    /// And so is everything else.
    All,
}

/// What each thread measured.
#[derive(Default)]
struct Measured {
    count: usize,
    time: Duration,
    times: Vec<Times>,
}

/// What `Engine::score_prompt` shows for a row of the prompt: its index, the row
/// that the head reads, and the scores.
pub type See<'a> = dyn FnMut(usize, &[f32], &[f32]) + 'a;

impl Engine {
    /// Compiles the kernels that read prompts, so that the first prompt does not.
    pub fn prepare_prompt(&mut self, options: &Options) -> io::Result<()> {
        if let Some(problem) = options.problem() {
            return Err(invalid(problem.into()));
        }
        let same = |reader: &Reader| reader.width == options.width && (reader.forms, reader.mixes) == (options.forms, options.mixes) && reader.kernels.products.form() == options.products
            && reader.kernels.experts.form() == options.expert_form();
        if !self.reader.as_ref().is_some_and(same) {
            self.reader = Some(Reader::new(self, options)?);
        }
        Ok(())
    }

    /// Reads tokens as if each had been a step, without the scores of any. The
    /// session goes on with a step or with another prompt.
    pub fn prompt(&mut self, session: &mut Session, tokens: &[u32], options: &Options) -> io::Result<Prompt> {
        self.read_prompt(session, tokens, options, None)
    }

    /// As `prompt`, and shows the scores after each row from `first` on.
    pub fn score_prompt(
        &mut self, session: &mut Session, tokens: &[u32], options: &Options, first: usize, see: &mut See<'_>,
    ) -> io::Result<Prompt> {
        self.read_prompt(session, tokens, options, Some((first, see)))
    }

    fn read_prompt(
        &mut self, session: &mut Session, tokens: &[u32], options: &Options, see: Option<(usize, &mut See<'_>)>,
    ) -> io::Result<Prompt> {
        let start = Instant::now();
        if session.broken || session.open.is_some() {
            return Err(invalid("An earlier pass of this session failed or has not said which rows it keeps".into()));
        }
        if tokens.is_empty() || tokens.iter().any(|&token| token as usize >= self.kernels.vocabulary) {
            return Err(invalid("A prompt has at least one token, and each is in the vocabulary".into()));
        }
        let end = session.tokens as usize + tokens.len();
        self.prepare_prompt(options)?;
        self.make_room(session, end as u64)?;
        self.settle(session)?;

        let spans: Vec<_> = chunks(tokens.len(), options.width).into_iter()
            .map(|rows| Span { position: session.tokens as usize + rows.start, rows }).collect();
        let count = options.group.min(spans.len());
        let rows = spans.iter().map(|span| span.rows.len()).max().unwrap_or(0).next_multiple_of(64);
        let slots = self.store.slots();
        let window = self.window_bytes(options, end);
        self.kernels.choice.set_scoring(if options.forms.has(Forms::NEAR_BLOCKS) { Scoring::Near } else { Scoring::Exact });
        let borrowed = match options.borrow {
            // SAFETY: no command of this engine is running.
            true => unsafe { self.borrow(self.needed(options, rows, count, tokens.len(), end)) },
            false => Ok(()),
        };
        let mut begun = Duration::ZERO;
        let read = borrowed.and_then(|()| {
            session.broken = true;
            begun = start.elapsed();
            self.read_groups(session, tokens, options, &spans, rows, count, see)
        });
        let ended = start.elapsed();
        self.kernels.choice.set_scoring(Scoring::Exact);
        // The caller has the window until the next pass, whose `make_room` takes
        // these slots back. A store without a plan does not wait for that.
        let lent = match (&read, &self.room) {
            (Ok(_), Some(_)) if options.borrow => window.div_ceil(CHUNK * EXPERT_BYTES as usize) * CHUNK,
            _ => 0,
        };
        // SAFETY: `read_groups` waits for its commands, also after an error.
        let grown = unsafe { self.store.grow(slots.saturating_sub(lent).max(self.store.slots())) };
        let (mut read, tail) = read?;
        grown?;
        self.prime(session.tokens as usize, &tail, &mut read)?;
        for &token in tokens {
            session.window = session.window.then(token);
        }
        session.tokens = end as u32;
        session.broken = false;
        (read.tokens, read.chunks, read.total) = (tokens.len(), spans.len(), start.elapsed());
        (read.before, read.after) = (begun, read.total - ended);
        Ok(read)
    }

    /// Bytes of the captured rows that `Prompt::window` holds after `end` tokens.
    fn window_bytes(&self, options: &Options, end: usize) -> usize {
        options.window.min(end).max(1) * self.settings.captures.len() * ROW * FLOAT
    }

    /// Bytes of the experts of the last tokens, block after block. The last block
    /// has none for rows without scores.
    fn tail_bytes(&self, options: &Options, tokens: usize) -> usize {
        (self.kernels.blocks.len() - 1) * options.prime.min(tokens) * USED * size_of::<u16>()
    }

    /// The most bytes that `read_groups` takes for a prompt of `tokens` tokens.
    fn needed(&self, options: &Options, rows: usize, count: usize, tokens: usize, end: usize) -> usize {
        let chosen = if end > ATTENDED as usize { self.kernels.choice.prompt_bytes(end) } else { 0 };
        // The last page has the addresses of the extents.
        Work::bytes(options, rows, count) + self.window_bytes(options, end) + self.tail_bytes(options, tokens) + chosen
            + expert_store::PAGE
    }

    /// Takes `needed` bytes or a few more from the store.
    ///
    /// # Safety
    /// No command uses the store.
    unsafe fn borrow(&mut self, needed: usize) -> io::Result<()> {
        let mut freed = 0;
        while freed < needed {
            // SAFETY: the caller's promise.
            freed += unsafe { self.store.release_chunk()? };
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)] // One call, apart so that its memory goes back before the store grows.
    fn read_groups(
        &mut self, session: &mut Session, tokens: &[u32], options: &Options, spans: &[Span], rows: usize, count: usize,
        see: Option<(usize, &mut See<'_>)>,
    ) -> io::Result<(Prompt, Vec<Vec<u16>>)> {
        let end = session.tokens as usize + tokens.len();
        let work = Work::new(&self.device, options, rows, count)?;
        // SAFETY: no command of this session is running, and the work is new.
        unsafe {
            let [values, factors] = session.ngram.committed();
            work.ngram_values.write(0, &values);
            work.ngram_factors.write(0, &factors);
        }
        let extents = session.cache.reserve(&self.device, end as u64)?;
        let addresses = extents.iter().map(View::address).collect::<io::Result<Vec<_>>>()?;
        let window = options.window.min(end).max(1);
        let made = |bytes| Ok::<_, io::Error>(if bytes == 0 { None } else { Some(self.device.buffer(bytes)?.whole()) });
        let kept = made(self.window_bytes(options, end))?;
        let prime = options.prime.min(tokens.len());
        let blocks = self.kernels.blocks.len() - 1;
        let tail = made(self.tail_bytes(options, tokens.len()))?;
        let start = session.window;
        let Self { rows: table, kernels: own, reader, store, device, settings, .. } = self;
        let reader = reader.as_mut().expect("prepare_prompt makes it");
        if end > ATTENDED as usize {
            // Any rows that end where the prompt does take the most room.
            let rotations = &work.host[0][0].rotations;
            own.choice.prepare(device, Seen::Prompt { first: end as u32 - 1, rows: 1, rotations })?;
        }
        // SAFETY: no command of a prompt is running.
        let earlier = unsafe { reader.kernels.attention.joined() };
        let files = store.files();
        let groups: Vec<_> = spans.chunks(count).collect();
        let pass = Pass {
            own, kernels: &reader.kernels, store: RefCell::new(store), device, settings, session,
            claimed: RefCell::default(), converted: RefCell::default(), waited: RefCell::default(), split: RefCell::default(),
            options, work: &work, addresses: device.buffer_of(&addresses)?.whole(), extents, end,
            kept: kept.as_ref().map(|view| (view, window)), tail: tail.as_ref().map(|view| (view, prime)),
        };

        let views = [&kept, &tail].into_iter().flatten().map(View::length).sum::<usize>();
        let mut read = Prompt { memory: work.memory + views, ..Prompt::default() };
        let (outcome, prepared, loaded) = std::thread::scope(|scope| {
            let (freed, free) = channel();
            let (prepare, preparations) = channel();
            let (ask, jobs) = channel();
            let (done, used) = channel();
            let (arrive, arrivals) = channel();
            let (host, rooms, groups) = (&work.host, &work.rooms, &groups);
            let fetch = |windows: &[Window], rows: &mut [u8]| table.fetch(windows, rows).map(|fetched| fetched.read);
            let preparing = scope.spawn(move || prepare_groups(fetch, tokens, start, groups, host, options.width, &free, prepare));
            let files = &files;
            let load = |keys: &[u32], room: &Buffer| {
                // SAFETY: the room has `ROOM` places, starts on a page, and no command reads it now.
                unsafe { files.read(keys, room.whole().bytes_mut().as_mut_ptr()) }.map(drop)
            };
            let loading = scope.spawn(move || load_experts(load, rooms, &jobs, &used, arrive));
            // This drops the ends of the channels, and then the threads end too.
            let outcome = pass.run(groups, Links { freed, preparations, ask, done, arrivals }, see, &mut read);
            (outcome, preparing.join().expect("the preparation does not panic"), loading.join().expect("the reads do not panic"))
        });
        let Pass { store, converted, .. } = pass;
        let (store, converted) = (store.into_inner(), converted.into_inner());
        read.memory += own.choice.bytes();
        // SAFETY: every command has ended.
        let joined = unsafe { reader.kernels.attention.joined() };
        read.joined = std::array::from_fn(|count| joined[count].wrapping_sub(earlier[count]) as usize);
        if prepared.is_ok() && loaded.is_ok() && outcome.is_ok() {
            // SAFETY: every command has ended, and no kernel of a prompt reads the table.
            unsafe { store.publish(&converted) };
            read.primed = converted.len();
        } else {
            store.give_up(converted.len());
        }
        own.choice.release();
        // An error of a thread is the cause of the one that the pass saw.
        let (prepared, loaded) = (prepared?, loaded?);
        let mut times = outcome?;
        (read.ngram_reads, read.fetching) = (prepared.count, prepared.time);
        (read.reads, read.reading) = (loaded.count, loaded.time);
        times.extend(prepared.times);
        times.extend(loaded.times);
        read.stages = stages(&mut times);
        (read.span, read.busy) = busy(times);
        read.window = kept;

        session.tape.restart();
        let last = spans.last().expect("a prompt has a chunk").rows.len();
        debug_assert!(last > 0);
        // SAFETY: every command has ended. The last chunk moved its last rows to the front.
        unsafe {
            let rows = [work.ngram_values.read(0, REACH * ROW), work.ngram_factors.read(0, REACH * FACTORS)];
            session.ngram.restart(&rows);
        }
        // SAFETY: as above.
        let tail = tail.map(|view| unsafe { view.read::<u16>(0, blocks * prime * USED) });
        Ok((read, tail.map_or(Vec::new(), |all| all.chunks(prime * USED).map(<[u16]>::to_vec).collect())))
    }

    /// Brings the experts of the last tokens into the store. `tail` has those of each block.
    fn prime(&mut self, token: usize, tail: &[Vec<u16>], read: &mut Prompt) -> io::Result<()> {
        let start = Instant::now();
        let before = self.store.counters().read;
        for (block, chosen) in tail.iter().enumerate() {
            let (load, uses) = tail_load(token, block, chosen);
            // SAFETY: no command is running.
            unsafe { self.store.serve(&load, &uses)? };
        }
        read.primed_apart = (self.store.counters().read - before) as usize;
        read.primed += read.primed_apart;
        // Again token by token, so that the experts leave in the order of plain steps.
        for row in 0..tail.first().map_or(0, |chosen| chosen.len() / USED) {
            for (block, chosen) in tail.iter().enumerate() {
                let (load, uses) = tail_load(token, block, &chosen[row * USED..][..USED]);
                // SAFETY: as above.
                unsafe { self.store.serve(&load, &uses)? };
            }
        }
        read.priming = start.elapsed();
        Ok(())
    }
}

/// What the last rows of a prompt used of one block. `chosen` has the experts of
/// each row. The counts of the replies leave a prompt out.
fn tail_load(token: usize, block: usize, chosen: &[u16]) -> (Load, Vec<Use>) {
    let mut counts = [0; EXPERTS as usize];
    chosen.iter().for_each(|&expert| counts[usize::from(expert)] += 1);
    let first = block as u32 * EXPERTS as u32;
    let uses: Vec<_> = (first..).zip(counts).filter(|&(_, rows)| rows > 0).map(|(key, rows)| Use { key, rows }).collect();
    (Load { uses: 0..uses.len(), session: 0, token, rows: chosen.len() / USED, block, counted: false, clock: 0 }, uses)
}

/// The time from the first start to the last end, and the part covered by commands.
fn busy(mut times: Vec<Times>) -> (Duration, Duration) {
    times.sort_by(|a, b| a.start.total_cmp(&b.start));
    let (mut covered, mut end) = (0.0, f64::NEG_INFINITY);
    for one in &times {
        covered += (one.end - one.start.max(end)).max(0.0);
        end = end.max(one.end);
    }
    let span = times.first().map_or(0.0, |first| end - first.start);
    (Duration::from_secs_f64(span.max(0.0)), Duration::from_secs_f64(covered))
}

/// The time that each stage adds to the part covered by commands, and its commands.
fn stages(times: &mut [Times]) -> Vec<(&'static str, Duration, usize)> {
    times.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut found: Vec<(&'static str, Duration, usize)> = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for one in times.iter().filter(|one| !one.stage.is_empty()) {
        let place = found.iter().position(|(stage, ..)| *stage == one.stage).unwrap_or_else(|| {
            found.push((one.stage, Duration::ZERO, 0));
            found.len() - 1
        });
        found[place].1 += Duration::from_secs_f64((one.end - one.start.max(end)).max(0.0));
        found[place].2 += 1;
        end = end.max(one.end);
    }
    found
}

/// Waits for every command, also after one that failed, and returns the first error.
fn finish(commands: impl IntoIterator<Item = Running>, times: &mut Vec<Times>) -> io::Result<()> {
    let mut outcome = Ok(());
    for command in commands {
        outcome = outcome.and(command.wait().map(|ended| times.push(ended)));
    }
    outcome
}

/// Fills a set for each group, once the commands that read it have ended. `fetch`
/// reads the n-gram rows of some tokens, and returns how many reads that took.
/// Every command that comes through `free` has ended when this returns.
#[allow(clippy::too_many_arguments)] // The operands of one thread.
fn prepare_groups(
    fetch: impl FnMut(&[Window], &mut [u8]) -> io::Result<usize>, tokens: &[u32], window: Window, groups: &[&[Span]],
    host: &[Vec<HostRows>], width: usize, free: &Receiver<Vec<Running>>, prepared: Sender<Prepared>,
) -> io::Result<Measured> {
    let mut measured = Measured::default();
    // This drops `prepared`, so after an error the pass ends and sends no more.
    let outcome = fill_sets(fetch, tokens, window, groups, host, ring(width), free, prepared, &mut measured);
    let ended = finish(free.iter().flatten(), &mut measured.times);
    outcome.and(ended).map(|()| measured)
}

#[allow(clippy::too_many_arguments)] // As above.
fn fill_sets(
    mut fetch: impl FnMut(&[Window], &mut [u8]) -> io::Result<usize>, tokens: &[u32], mut window: Window, groups: &[&[Span]],
    host: &[Vec<HostRows>], ring: usize, free: &Receiver<Vec<Running>>, prepared: Sender<Prepared>, measured: &mut Measured,
) -> io::Result<()> {
    for (index, group) in groups.iter().enumerate() {
        if index >= host.len() {
            let Ok(commands) = free.recv() else { return Ok(()) };
            finish(commands, &mut measured.times)?;
        }
        let set = index % host.len();
        for (span, rows) in group.iter().zip(&host[set]) {
            // SAFETY: the commands that read the set have ended, here and below.
            unsafe { rows.tokens.write(0, &tokens[span.rows.clone()]) };
        }
        if prepared.send(Prepared::Tokens(set)).is_err() {
            return Ok(());
        }
        let start = Instant::now();
        for (span, rows) in group.iter().zip(&host[set]) {
            let windows: Vec<_> = tokens[span.rows.clone()].iter().map(|&token| {
                window = window.then(token);
                window
            }).collect();
            let packed = rows.packed.part(0, windows.len() * TOKEN_BYTES)?;
            // SAFETY: as above.
            measured.count += fetch(&windows, unsafe { packed.bytes_mut() })?;
        }
        measured.time += start.elapsed();
        for (span, rows) in group.iter().zip(&host[set]) {
            // A block of four that ends in the chunk rotates by its first position.
            for position in span.position.saturating_sub(3)..span.position + span.rows.len() {
                // SAFETY: as above.
                unsafe { rows.rotations.write(position % ring * ROTATION, &attention::rotation(position as u32)) };
            }
        }
        if prepared.send(Prepared::All).is_err() {
            return Ok(());
        }
    }
    Ok(())
}

/// Reads the experts of each job into the next room, once the commands that read
/// that room have ended. Every command that comes through `used` has ended when
/// this returns.
fn load_experts(
    read: impl FnMut(&[u32], &Buffer) -> io::Result<()>, rooms: &[Buffer], jobs: &Receiver<Job>, used: &Receiver<Running>,
    arrived: Sender<()>,
) -> io::Result<Measured> {
    let mut measured = Measured::default();
    // This drops `arrived`, so after an error the pass ends and sends no more.
    let outcome = fill_rooms(read, rooms, jobs, used, arrived, &mut measured);
    let ended = finish(used, &mut measured.times);
    outcome.and(ended).map(|()| measured)
}

fn fill_rooms(
    mut read: impl FnMut(&[u32], &Buffer) -> io::Result<()>, rooms: &[Buffer], jobs: &Receiver<Job>, used: &Receiver<Running>,
    arrived: Sender<()>, measured: &mut Measured,
) -> io::Result<()> {
    for (index, Job(keys)) in jobs.iter().enumerate() {
        if index >= rooms.len() {
            let Ok(command) = used.recv() else { return Ok(()) };
            finish([command], &mut measured.times)?;
        }
        let start = Instant::now();
        read(&keys, &rooms[index % rooms.len()])?;
        measured.time += start.elapsed();
        measured.count += keys.len();
        if arrived.send(()).is_err() {
            break;
        }
    }
    Ok(())
}

/// The pass's ends of the channels.
struct Links {
    freed: Sender<Vec<Running>>,
    preparations: Receiver<Prepared>,
    ask: Sender<Job>,
    done: Sender<Running>,
    arrivals: Receiver<()>,
}

/// Waits for another thread, and counts the time.
fn wait_for<T>(channel: &Receiver<T>, waiting: &mut Duration) -> io::Result<T> {
    let start = Instant::now();
    let found = channel.recv().map_err(|_| io::Error::other("A thread of the prompt ended early"));
    *waiting += start.elapsed();
    found
}

struct Pass<'a> {
    own: &'a super::Kernels,
    kernels: &'a Kernels,
    store: RefCell<&'a mut Slots>,
    /// The slots of the last rows' absent experts of the present block.
    claimed: RefCell<Vec<Placed>>,
    /// The experts that a command brings from a room into their slots.
    converted: RefCell<Vec<Placed>>,
    /// The commands that `group` has waited for.
    waited: RefCell<Vec<Times>>,
    /// The commands that `ends` has committed.
    split: RefCell<Vec<Running>>,
    device: &'a Device,
    settings: &'a super::Settings,
    session: &'a Session,
    options: &'a Options,
    work: &'a Work,
    /// Where each extent of keys and values lies.
    addresses: View,
    extents: Vec<View>,
    /// Tokens of the session after the prompt.
    end: usize,
    /// Memory for the captured rows of the last tokens, and how many it holds.
    kept: Option<(&'a View, usize)>,
    /// Memory for the experts of the last tokens, and how many tokens it holds.
    tail: Option<(&'a View, usize)>,
}

impl Pass<'_> {
    /// Returns once every command has ended, also after an error. Those that a
    /// thread waits for have ended when it joins.
    fn run(
        &self, groups: &[&[Span]], links: Links, mut see: Option<(usize, &mut See<'_>)>, read: &mut Prompt,
    ) -> io::Result<Vec<Times>> {
        let mut commands = Vec::new();
        let encoded = groups.iter().enumerate().try_for_each(|(index, group)| {
            // The device keeps few commands, and those that ended hold memory.
            self.group(group, index + 1 == groups.len(), &links, &mut see, &mut commands, read)
        });
        drop(links);
        let mut times = self.waited.take();
        commands.extend(self.split.take());
        let ended = finish(commands, &mut times);
        encoded.and(ended).map(|()| times)
    }

    /// Names what the command has done since the last call. With `Options::apart` it
    /// commits that. The command that goes on reads what this one writes, so it also
    /// ends later.
    fn ends(&self, command: &mut Command, stage: &'static str) -> io::Result<()> {
        command.name(stage);
        if self.options.apart {
            let done = std::mem::replace(command, self.device.command()?);
            self.split.borrow_mut().push(done.commit());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)] // Both ends of the channels, and what the caller collects.
    fn group(
        &self, group: &[Span], last: bool, links: &Links, see: &mut Option<(usize, &mut See<'_>)>, commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<()> {
        let Prepared::Tokens(set) = wait_for(&links.preparations, &mut read.waiting)? else {
            unreachable!("the tokens of a group come first")
        };
        let host = &self.work.host[set];
        let blocks = self.own.blocks.len();
        // The rows after the last mixer serve only the scores.
        let scored = see.as_ref().is_some_and(|(from, _)| group.last().is_some_and(|span| *from < span.rows.end));
        let routed_blocks = if scored { blocks } else { blocks - 1 };
        let ahead = group.iter().map(|span| span.rows.len()).sum::<usize>() >= self.options.ahead_from;
        if ahead {
            for block in 0..routed_blocks {
                self.ask(block, None, &links.ask);
            }
        }
        for block in 0..blocks {
            if block == NGRAM_BLOCK {
                wait_for(&links.preparations, &mut read.waiting)?;
            }
            let routes = block < routed_blocks;
            let mut first = commands.len();
            let recurrent = matches!(self.own.blocks[block].mixer, Mix::Recurrent { .. });
            let overlaps = routes && recurrent && group.len() > 1 && self.work.second.is_some();
            if overlaps {
                let mut command = self.device.command()?;
                self.recurrent_group(&mut command, block, group, host)?;
                commands.push(command.commit());
            }
            for (index, span) in group.iter().enumerate().filter(|_| !overlaps) {
                let mut command = self.device.command()?;
                self.mixer(&mut command, block, span, &self.work.chunks[index], &host[index], routes)?;
                commands.push(command.commit());
                if self.options.checks && routes && index == 0 {
                    commands.extend(self.split.take());
                    finish(commands.drain(..), &mut self.waited.borrow_mut())?;
                    let (count, router) = (CHECKED.min(span.rows.len()), &self.own.blocks[block].experts.router);
                    // SAFETY: every command that writes these has ended.
                    read.strays += unsafe {
                        strays(
                            &router.read(0, router.length() / FLOAT), &self.work.scratch.exact.read(0, count * ROW),
                            &self.work.chunks[0].chosen.read(0, count * USED),
                        )
                    };
                    read.checked += count;
                    first = commands.len();
                }
            }
            if let (true, Some(whole)) = (routes, &self.work.whole) {
                let mut command = self.device.command()?;
                let rows = group.iter().map(|span| span.rows.len()).sum();
                self.kernels.experts.encode_sort(&mut command, &whole.chosen, &whole.firsts, &whole.routes, rows);
                command.name("sort by expert");
                commands.push(command.commit());
            }
            if !routes {
                // The last commands that read this set.
                let _ = links.freed.send(commands.split_off(first));
                break;
            }
            let claims = last && self.options.hand_over && self.tail.is_some() && block + 1 < blocks;
            if ahead {
                if claims {
                    let start = Instant::now();
                    finish(commands.split_off(first), &mut self.waited.borrow_mut())?;
                    read.waiting += start.elapsed();
                    self.claim(block);
                }
                self.experts(block, group, None, links, commands, read)?;
            } else {
                let start = Instant::now();
                let routed = commands.split_off(first);
                // The residents run while the host waits for the routes and reads. The
                // outputs of every expert then need memory until the last one is there.
                let together = self.work.whole.is_some() || group.iter().map(|span| span.rows.len()).sum::<usize>() <= self.work.rows;
                if together {
                    self.part(block, group, 0..EXPERTS as usize, None, false, commands)?;
                }
                // All of them end, also when one fails.
                finish(routed, &mut self.waited.borrow_mut())?;
                let mut used = [false; EXPERTS as usize];
                for (chunk, span) in self.work.chunks.iter().zip(group) {
                    // SAFETY: the commands that write the routes have ended.
                    let chosen = unsafe { chunk.chosen.read::<u16>(0, span.rows.len() * USED) };
                    chosen.into_iter().for_each(|expert| used[usize::from(expert)] = true);
                }
                read.waiting += start.elapsed();
                self.ask(block, Some(&used), &links.ask);
                if claims {
                    self.claim(block);
                }
                if together {
                    self.experts_apart(block, group, &used, links, commands, read)?;
                } else {
                    self.experts(block, group, Some(&used), links, commands, read)?;
                }
            }
        }
        if let (true, Some((from, see))) = (scored, see) {
            let first = commands.len();
            for (span, chunk) in group.iter().zip(&self.work.chunks) {
                self.scores(span, chunk, *from, *see)?;
            }
            let _ = links.freed.send(commands.split_off(first));
        }
        Ok(())
    }

    /// Gives slots to the absent experts that the last rows of the prompt use in this
    /// block, once the commands that choose them have ended. The blocks before it have
    /// run for every row, so only their experts leave.
    fn claim(&self, block: usize) {
        let (tail, held) = self.tail.expect("the caller has looked");
        // SAFETY: the commands that write the part of this block have ended.
        let chosen = unsafe { tail.read::<u16>(block * held * USED, held * USED) };
        let (load, uses) = tail_load(self.end - held, block, &chosen);
        let first = block as u32 * EXPERTS as u32;
        // SAFETY: a prompt reads no table. The commands that write the slots start after
        // those of the blocks before, whose rows they need.
        let change = unsafe { self.store.borrow_mut().begin_among(&load, &uses, &|key| key < first) };
        self.claimed.replace(change.reads);
    }

    /// The absent experts of a block, a room after another. `used` leaves out the others.
    fn absent(&self, block: usize, used: Option<&[bool; EXPERTS as usize]>) -> Vec<Vec<u32>> {
        let first = block as u32 * EXPERTS as u32;
        let store = self.store.borrow();
        let absent: Vec<_> = (0..EXPERTS as u32)
            .filter(|&expert| used.is_none_or(|used| used[expert as usize]) && store.slot_of(first + expert).is_none())
            .map(|expert| first + expert).collect();
        absent.chunks(ROOM).map(<[u32]>::to_vec).collect()
    }

    fn ask(&self, block: usize, used: Option<&[bool; EXPERTS as usize]>, jobs: &Sender<Job>) {
        for keys in self.absent(block, used) {
            // If the thread is gone, the arrival that never comes tells it.
            let _ = jobs.send(Job(keys));
        }
    }

    /// Runs the experts of a block in the order of their numbers, up to the last one
    /// of each room as it arrives. `used` leaves out absent ones that no row uses.
    fn experts(
        &self, block: usize, group: &[Span], used: Option<&[bool; EXPERTS as usize]>, links: &Links,
        commands: &mut Vec<Running>, read: &mut Prompt,
    ) -> io::Result<()> {
        // The experts before this one have run.
        let mut next = 0;
        for keys in &self.absent(block, used) {
            let number = |key: &u32| *key as usize % EXPERTS as usize;
            let [first, last] = [keys.first(), keys.last()].map(|key| number(key.expect("a room has an expert")));
            let arrived = match links.arrivals.try_recv() {
                Ok(()) => true,
                Err(TryRecvError::Empty) => false,
                Err(TryRecvError::Disconnected) => return Err(io::Error::other("The reads of the experts ended early")),
            };
            if !arrived {
                if next < first {
                    self.part(block, group, next..first, None, true, commands)?;
                    next = first;
                }
                wait_for(&links.arrivals, &mut read.waiting)?;
            }
            self.room(block, group, next..last + 1, keys, true, links, commands, read)?;
            next = last + 1;
        }
        if next < EXPERTS as usize {
            self.part(block, group, next..EXPERTS as usize, None, true, commands)?;
        }
        Ok(())
    }

    /// Runs the rooms of a block after the experts of the store, and then adds all.
    fn experts_apart(
        &self, block: usize, group: &[Span], used: &[bool; EXPERTS as usize], links: &Links, commands: &mut Vec<Running>, read: &mut Prompt,
    ) -> io::Result<()> {
        for keys in &self.absent(block, Some(used)) {
            wait_for(&links.arrivals, &mut read.waiting)?;
            self.room(block, group, 0..0, keys, false, links, commands, read)?;
        }
        // The sum asks only whether an expert is in the part.
        let all = Part::new(true, &[Some(0); EXPERTS as usize], &[]);
        let mut command = self.device.command()?;
        for (chunk, rows, outputs) in self.outputs(group, false)? {
            self.kernels.experts.encode_sum(&mut command, &all, &self.expert_operands(chunk, &outputs, rows));
        }
        commands.push(command.commit());
        Ok(())
    }

    /// Runs the next room. Its command goes to the thread that fills the room again.
    #[allow(clippy::too_many_arguments)] // Those of `part`, and both ends of the channels.
    fn room(
        &self, block: usize, group: &[Span], stored: Range<usize>, keys: &Vec<u32>, sums: bool, links: &Links,
        commands: &mut Vec<Running>, read: &mut Prompt,
    ) -> io::Result<()> {
        let room = read.reads % self.work.rooms.len();
        read.reads += 1;
        self.part(block, group, stored, Some((room, keys)), sums, commands)?;
        let _ = links.done.send(commands.pop().expect("the part is the last command"));
        Ok(())
    }

    /// The rows whose experts run at once, those of a chunk or of the whole group, and
    /// the memory for the outputs of their experts. The chunks share it if each adds its
    /// experts before the next one starts.
    fn outputs(&self, group: &[Span], shared: bool) -> io::Result<Vec<(&Chunk, usize, View)>> {
        let own = group.iter().map(|span| span.rows.len());
        let sets: Vec<_> = match &self.work.whole {
            Some(whole) => vec![(whole, own.sum())],
            None => self.work.chunks.iter().zip(own).collect(),
        };
        let bytes = USED * ROW * self.options.expert_form().output_bytes();
        let mut first = 0;
        sets.into_iter().map(|(chunk, rows)| {
            let view = self.work.scratch.outputs.part(first * bytes, rows * bytes)?;
            first += if shared { 0 } else { rows };
            Ok((chunk, rows, view))
        }).collect()
    }

    fn expert_operands<'b>(&'b self, chunk: &'b Chunk, outputs: &'b View, rows: usize) -> ExpertOperands<'b> {
        ExpertOperands {
            rows, input: &chunk.input, chosen: &chunk.chosen, weights: &chunk.routed, firsts: &chunk.firsts,
            routes: &chunk.routes, work: &chunk.work, hidden: &self.work.scratch.hidden, outputs, output: &chunk.output,
        }
    }

    /// Commits the experts of the store with the numbers `stored`, those of a room,
    /// or both, for every chunk. With `sums` it adds them, and no expert with a
    /// smaller number may be left.
    fn part(
        &self, block: usize, group: &[Span], stored: Range<usize>, room: Option<(usize, &Vec<u32>)>, sums: bool,
        commands: &mut Vec<Running>,
    ) -> io::Result<()> {
        let first = block as u32 * EXPERTS as u32;
        let store = self.store.borrow();
        let slots = std::array::from_fn(|expert| stored.contains(&expert).then(|| store.slot_of(first + expert as u32)).flatten());
        let placed: Vec<_> = room.iter().flat_map(|(_, keys)| *keys)
            .map(|&key| ((key - first) as usize, store.place(key))).collect();
        let part = Part::new(stored.start == 0, &slots, &placed);
        let staged = self.work.rooms[room.map_or(0, |(room, _)| room)].whole();
        let chunks = store.chunks();
        let mut command = self.device.command()?;
        let outputs = self.outputs(group, sums)?;
        let from = room.map(|_| &staged);
        for (index, (chunk, rows, outputs)) in outputs.into_iter().enumerate() {
            if index > 0 {
                command.barrier();
            }
            let operands = self.expert_operands(chunk, &outputs, rows);
            for (stage, name) in [(Stage::Tiles, None), (Stage::Inputs, Some("experts in")), (Stage::Outputs, Some("experts out"))] {
                self.kernels.experts.encode_stage(&mut command, stage, &part, &chunks, from, &operands)?;
                if stage != Stage::Outputs || sums {
                    command.barrier();
                }
                name.map_or(Ok(()), |name| self.ends(&mut command, name))?;
            }
            if sums {
                self.kernels.experts.encode_sum(&mut command, &part, &operands);
            }
            command.name("experts sum");
        }
        // They can run beside the passes, which only read the room and no slot that these write.
        for (place, key) in room.iter().flat_map(|(_, keys)| *keys).enumerate() {
            if let Some(expert) = self.claimed.borrow().iter().find(|one| one.key == *key) {
                store.encode_from(&mut command, *expert, &staged.part(place * STAGE_BYTES, STAGE_BYTES)?)?;
                self.converted.borrow_mut().push(*expert);
            }
        }
        commands.push(command.commit());
        Ok(())
    }

    /// Everything of a block before its routed experts, for one chunk.
    fn mixer(&self, command: &mut Command, block: usize, span: &Span, chunk: &Chunk, host: &HostRows, routes: bool) -> io::Result<()> {
        let rows = span.rows.len();
        let own = &self.own.blocks[block];
        let scratch = &self.work.scratch;
        self.mixed_rows(command, block, span, chunk, host, scratch)?;
        match &own.mixer {
            Mix::Recurrent { index, projection, gates, weights, output } => {
                self.product(command, projection.into(), &scratch.mixed, &scratch.projected, rows);
                self.product(command, gates.into(), &scratch.mixed, &scratch.state_gates, rows);
                command.barrier();
                self.ends(command, "recurrent products")?;
                self.recurrent(command, *index, weights, span)?;
                self.product(command, output.into(), &scratch.state_output, &scratch.added, rows);
                self.ends(command, "recurrent products")?;
            }
            Mix::Attention { index, queries, keys, values, index_keys, index_queries, norms, index_query_norm, output } => {
                for (matrix, output) in [
                    (queries, &scratch.queries), (keys, &scratch.keys), (values, &scratch.values), (index_keys, &scratch.index_keys),
                ] {
                    self.product(command, matrix.into(), &scratch.mixed, output, rows);
                }
                if routes && span.position + rows > ATTENDED as usize {
                    self.product(command, index_queries.into(), &scratch.mixed, &scratch.index_queries, rows);
                }
                command.barrier();
                self.ends(command, "attention products")?;
                let chunk = prompt_attention::Chunk {
                    cache: &self.session.cache, choice: &self.own.choice, extents: &self.extents, addresses: &self.addresses, rotations: &host.rotations,
                    memory: scratch.attention(), block: *index, position: span.position, rows, norms, index_query_norm,
                };
                self.kernels.attention.encode(command, &chunk, routes, &|command, stage| self.ends(command, stage))?;
                if !routes {
                    command.name("attention store");
                    return Ok(());
                }
                self.product(command, output.into(), &scratch.attended, &scratch.added, rows);
                self.ends(command, "attention products")?;
            }
        }
        if !routes {
            return Ok(());
        }
        command.barrier();
        self.expert_input(command, block, span, chunk, scratch)
    }

    /// The first mix, whose rows the mixer reads, after a barrier.
    fn mixed_rows(
        &self, command: &mut Command, block: usize, span: &Span, chunk: &Chunk, host: &HostRows, scratch: &Scratch,
    ) -> io::Result<()> {
        let rows = span.rows.len();
        if block == 0 {
            self.own.embedding.encode(command, &self.own.embedding_matrix, &host.tokens, &chunk.streams, rows);
            command.barrier();
            self.ends(command, "embedding")?;
        }
        if block == NGRAM_BLOCK {
            self.norm(command, None, chunk, scratch, &[(&chunk.output, &chunk.weights)], true, &(0..rows))?;
            command.barrier();
            self.ngram(command, chunk, host, scratch, rows)?;
            self.ends(command, "n-gram")?;
        }
        let capture = self.settings.captures.iter().position(|&before| before + 1 == block);
        let own_rows = MixRows {
            waiting: if waits(block) { &[(&chunk.output, &chunk.weights)] } else { &[] }, stores: !self.stores_once(), weights: &scratch.weights,
            mixed: &scratch.mixed, keeps: capture.is_some(), exact: false,
        };
        self.mix(command, &self.own.blocks[block].mixer_mix, chunk, scratch, &own_rows, rows)?;
        if let Some(capture) = capture {
            self.capture(command, capture, span, scratch);
        }
        Ok(())
    }

    /// Whether the second mix of a block adds both outputs that wait, and the first stores none.
    fn stores_once(&self) -> bool {
        self.options.forms.has(Forms::MIXES | Forms::MIX_ONCE)
    }

    /// From the output of the mixer on, after a barrier: the second mix, the routes and
    /// the shared expert.
    fn expert_input(&self, command: &mut Command, block: usize, span: &Span, chunk: &Chunk, scratch: &Scratch) -> io::Result<()> {
        let (own, rows) = (&self.own.blocks[block], span.rows.len());
        // The shared expert writes over the first output only after this.
        let outputs = [(&chunk.output, &chunk.weights), (&scratch.added, &scratch.weights)];
        let own_rows = MixRows {
            waiting: &outputs[usize::from(!(self.stores_once() && waits(block)))..], stores: true, weights: &chunk.weights, mixed: &chunk.input,
            keeps: true, exact: !self.options.forms.has(Forms::MIXES | Forms::MIX_NORMED),
        };
        self.mix(command, &own.expert_mix, chunk, scratch, &own_rows, rows)?;
        self.route(command, block, &own.experts, chunk, scratch, rows)?;
        self.keep_tail(command, block, chunk, span)
    }

    /// As `mixer` for a recurrent block and each chunk of a group, with the same bits, in
    /// one command. The scan of a chunk leaves cores free in its last part, so another
    /// product follows it without a barrier: the input products of the next chunk, or
    /// after the last scan the output product of the chunk before. Two chunks at a time
    /// have scratch rows of their own.
    fn recurrent_group(&self, command: &mut Command, block: usize, group: &[Span], hosts: &[HostRows]) -> io::Result<()> {
        let Mix::Recurrent { index, projection, gates, weights, output } = &self.own.blocks[block].mixer else {
            unreachable!("the caller has looked")
        };
        let sets = [&self.work.scratch, self.work.second.as_ref().expect("Forms::OVERLAP has two")];
        let kernels = &self.kernels.recurrent;
        let quiet = |_: &mut Command, _: &'static str| Ok(());
        let rows = |chunk: usize| group[chunk].rows.len();
        let scratch = |chunk: usize| sets[chunk % 2];
        let multiply = |command: &mut Command, chunk: usize| {
            let scratch = scratch(chunk);
            self.product(command, projection.into(), &scratch.mixed, &scratch.projected, rows(chunk));
            self.product(command, gates.into(), &scratch.mixed, &scratch.state_gates, rows(chunk));
        };
        let give = |command: &mut Command, chunk: usize| {
            self.product(command, output.into(), &scratch(chunk).state_output, &scratch(chunk).added, rows(chunk));
        };
        let mix = |command: &mut Command, chunk: usize| {
            self.mixed_rows(command, block, &group[chunk], &self.work.chunks[chunk], &hosts[chunk], scratch(chunk))?;
            command.barrier();
            io::Result::Ok(())
        };
        let finish = |command: &mut Command, chunk: usize| {
            self.expert_input(command, block, &group[chunk], &self.work.chunks[chunk], scratch(chunk))?;
            command.barrier();
            io::Result::Ok(())
        };
        let state = (self.session.memory.state(*index), self.session.memory.tape(*index));
        let views = |chunk| self.state_rows(&state, weights, scratch(chunk));
        let constants = |chunk: usize| self.state_constants(&group[chunk]);

        mix(command, 0)?;
        multiply(command, 0);
        command.barrier();
        kernels.encode_inputs(command, &views(0), &constants(0), rows(0), &quiet)?;
        let last = group.len() - 1;
        for chunk in 0..=last {
            if chunk < last {
                // The rows of the chunk before the last one are no longer needed there.
                mix(command, chunk + 1)?;
            }
            kernels.encode_scan(command, &views(chunk), &constants(chunk), rows(chunk))?;
            if chunk < last {
                multiply(command, chunk + 1);
            } else if chunk > 0 {
                give(command, chunk - 1);
            }
            command.barrier();
            kernels.encode_outputs(command, &views(chunk), &constants(chunk), rows(chunk));
            if chunk < last {
                kernels.encode_inputs(command, &views(chunk + 1), &constants(chunk + 1), rows(chunk + 1), &quiet)?;
            }
            command.barrier();
            if chunk == last {
                if chunk > 0 {
                    finish(command, chunk - 1)?;
                }
                give(command, chunk);
                command.barrier();
                finish(command, chunk)?;
            } else if chunk + 1 < last {
                give(command, chunk);
                command.barrier();
                finish(command, chunk)?;
            }
        }
        command.name("recurrent blocks");
        Ok(())
    }

    fn product(&self, command: &mut Command, matrix: Operand<'_>, input: &View, output: &View, rows: usize) {
        self.kernels.products.encode(command, matrix, input, output, Stored::Float, rows);
    }

    /// Adds waiting outputs to the streams of some rows, and norms them if `norm` has
    /// weights. Only with `stores` do the streams keep the sum.
    #[allow(clippy::too_many_arguments)] // The operands of one kernel.
    fn norm(
        &self, command: &mut Command, norm: Option<&View>, chunk: &Chunk, scratch: &Scratch, waiting: &[(&View, &View)], stores: bool, rows: &Range<usize>,
    ) -> io::Result<()> {
        assert!(waiting.len() <= 2);
        let outputs = [0, 1].map(|index| waiting.get(index).copied().unwrap_or((&chunk.output, &chunk.weights)));
        let [first, second] = outputs.map(|(output, weights)| Ok::<_, io::Error>((of_rows(output, rows, ROW * FLOAT)?, of_rows(weights, rows, WEIGHTS)?)));
        let (first, second) = (first?, second?);
        let streams = of_rows(&chunk.streams, rows, WIDE * FLOAT)?;
        let views = [
            &streams, &first.0, &first.1, norm.unwrap_or(&chunk.streams), &of_rows(&scratch.normed, rows, WIDE * ROUNDED)?,
            &of_rows(&scratch.scales, rows, WEIGHTS)?, &second.0, &second.1,
        ];
        let streams_of_rows = rows.len() * STREAMS as usize;
        let constants = [waiting.len() as u32, (stores && !waiting.is_empty()).into(), norm.is_some().into(), streams_of_rows as u32];
        // A group of 256 threads has eight SIMD groups.
        let groups = if self.options.forms.has(Forms::MIX_ALONE) { streams_of_rows.div_ceil(8) } else { streams_of_rows };
        command.dispatch(&self.kernels.norm, &views, &constants, groups);
        Ok(())
    }

    /// Mixes the streams with the outputs that wait.
    fn mix(&self, command: &mut Command, mix: &MixWeights, chunk: &Chunk, scratch: &Scratch, own: &MixRows<'_>, rows: usize) -> io::Result<()> {
        let kernels = self.kernels;
        if let Some(products) = &kernels.mixes {
            let sliced = self.options.forms.has(Forms::MIX_SLICES);
            let slice = if sliced { self.options.mixes.slice } else { rows };
            let slices: Vec<_> = (0..rows).step_by(slice).map(|first| first..rows.min(first + slice)).collect();
            // One slice in the norm and the two before it in the products.
            for turn in 0..slices.len() + 2 {
                if let Some(rows) = slices.get(turn) {
                    self.norm(command, Some(&mix.norm), chunk, scratch, own.waiting, own.stores, rows)?;
                }
                if let Some(rows) = turn.checked_sub(1).and_then(|turn| slices.get(turn)) {
                    products.encode_down(command, mix, own, scratch, rows)?;
                }
                if let Some(rows) = turn.checked_sub(2).and_then(|turn| slices.get(turn)) {
                    products.encode_up(command, mix, own, &chunk.streams, scratch, rows)?;
                }
                command.barrier();
                let stage = ["mixes, norm", "mixes, down product with low rows", "mixes, up product with streams"];
                self.ends(command, if slices.len() > 1 { "mixes, in slices" } else { stage[turn] })?;
            }
            return Ok(());
        }
        let operand = |shape, view| Operand { shape, view, arranged: true };
        self.norm(command, Some(&mix.norm), chunk, scratch, own.waiting, own.stores, &(0..rows))?;
        command.barrier();
        self.ends(command, "mixes, norm")?;
        self.product(command, operand(mix.down_shape, &mix.down), &scratch.normed, &scratch.down, rows);
        command.barrier();
        self.ends(command, "mixes, down product")?;
        command.dispatch(&kernels.low, &[&scratch.down, &scratch.low, own.weights], &[mix.down_shape.outputs as u32], rows);
        command.barrier();
        self.ends(command, "mixes, low rows")?;
        kernels.products.encode(command, operand(mix.up_shape, &mix.up), &scratch.low, &scratch.gates, Stored::Half, rows);
        command.barrier();
        self.ends(command, "mixes, up product")?;
        let views = [&chunk.streams, &scratch.scales, &mix.norm, &scratch.gates, &scratch.exact, own.mixed];
        command.dispatch::<u32>(&kernels.mix, &views, &[], rows);
        command.barrier();
        self.ends(command, "mixes, streams")
    }

    /// Keeps the rows that the draft reads, for a step and for its window.
    fn capture(&self, command: &mut Command, capture: usize, span: &Span, scratch: &Scratch) {
        let rows = span.rows.len();
        let session = (&self.session.captures, MOST_ROWS);
        for (view, held) in [Some(session), self.kept].into_iter().flatten() {
            let skipped = (self.end - held.min(self.end)).saturating_sub(span.position);
            if skipped >= rows {
                continue;
            }
            let constants = [span.position, skipped, self.settings.captures.len(), capture, held].map(|value| value as u32);
            command.dispatch(&self.kernels.capture, &[&scratch.exact, view], &constants, rows - skipped);
        }
    }

    fn ngram(&self, command: &mut Command, chunk: &Chunk, host: &HostRows, scratch: &Scratch, rows: usize) -> io::Result<()> {
        let Work { ngram_values, ngram_factors, ngram_slots, .. } = self.work;
        let (stage, tensors) = (&self.own.ngram, &self.own.ngram_tensors);
        let state = NgramState::chunk(
            [&host.packed, ngram_slots, &scratch.embedded, &scratch.ngram_keys, ngram_values, ngram_factors], rows,
        );
        stage.decode(command, &state, rows);
        command.barrier();
        round(&self.kernels.round, command, &scratch.embedded, &scratch.ngram_input, rows * ROW);
        command.barrier();
        let own = REACH * ROW * FLOAT;
        let values = ngram_values.part(own, ngram_values.length() - own)?;
        for (matrix, shape, output) in [
            (&tensors.key, ngram_shape(WIDE), &scratch.ngram_keys), (&tensors.value, ngram_shape(ROW), &values),
        ] {
            self.product(command, Operand { shape, view: matrix, arranged: false }, &scratch.ngram_input, output, rows);
        }
        command.barrier();
        stage.gate(command, tensors, &state, &chunk.streams, rows);
        command.barrier();
        stage.add(command, tensors, &state, &chunk.streams, rows);
        command.barrier();
        // A thread for each four channels, and one for each four factors.
        let threads = ROW / 4 + FACTORS / 4;
        command.dispatch(&self.kernels.ngram_keep, &[ngram_values, ngram_factors], &[rows as u32], threads.div_ceil(32));
        Ok(())
    }

    fn recurrent(&self, command: &mut Command, index: usize, weights: &recurrent::Weights, span: &Span) -> io::Result<()> {
        let state = (self.session.memory.state(index), self.session.memory.tape(index));
        self.kernels.recurrent.encode(
            command, &self.state_rows(&state, weights, &self.work.scratch), &self.state_constants(span), span.rows.len(),
            &|command, stage| self.ends(command, stage),
        )
    }

    /// `state` has the state of a block and its tape.
    fn state_rows<'b>(&self, state: &'b (View, View), weights: &'b recurrent::Weights, scratch: &'b Scratch) -> StateRows<'b> {
        let Scratch { projected, state_gates, state_pairs, state_values, state_factors, state_output, state_solved, .. } = scratch;
        StateRows {
            state: &state.0, tape: &state.1, weights, projected, gates: state_gates, pairs: state_pairs, values: state_values,
            factors: state_factors, solved: state_solved, output: state_output,
        }
    }

    fn state_constants(&self, span: &Span) -> [u32; 5] {
        // Each chunk leaves its last rows in the first places.
        let (last, empty) = if span.rows.start == 0 { self.session.tape.last() } else { ([0, 1, 2], false) };
        [span.rows.len() as u32, empty.into(), last[0].into(), last[1].into(), last[2].into()]
    }

    /// Chooses the experts of each row, sorts them, and runs the shared expert.
    fn route(&self, command: &mut Command, block: usize, experts: &Matrices, chunk: &Chunk, scratch: &Scratch, rows: usize) -> io::Result<()> {
        let kernels = self.kernels;
        let Scratch { exact, router_scores, shared_gate, shared_up, shared_hidden, .. } = scratch;
        let count = [rows as u32];
        let shared = |view, inputs, outputs| Operand { shape: shared_shape(inputs, outputs), view, arranged: false };
        let (first, scored) = if kernels.route_tiles.is_some() { (EXPERTS as usize, 1) } else { (0, SCORES) };
        let tiles = rows.div_ceil(8) * scored;
        command.dispatch(
            &kernels.route, &[&experts.router, &experts.shared_router, exact, router_scores],
            &[rows, first, scored].map(|value| value as u32), tiles.div_ceil(8),
        );
        if let Some((kernel, scales)) = kernels.route_tiles.as_ref().zip(kernels.scales.get(block)) {
            encode_route_tiles(command, kernel, scales, &[&experts.router, exact, router_scores], rows);
        }
        self.ends(command, "router")?;
        self.product(command, shared(&experts.shared_gate, ROW, INNER), &chunk.input, shared_gate, rows);
        self.product(command, shared(&experts.shared_up, ROW, INNER), &chunk.input, shared_up, rows);
        command.barrier();
        self.ends(command, "shared expert, gate and up")?;
        command.dispatch(&kernels.choose, &[router_scores, &chunk.chosen, &chunk.routed], &count, rows.div_ceil(8));
        command.dispatch::<u32>(&kernels.activate, &[shared_gate, shared_up, shared_hidden], &[], rows);
        command.barrier();
        self.ends(command, "choice of experts")?;
        // The rows of a whole group are sorted once the last chunk has chosen.
        if self.work.whole.is_none() {
            kernels.experts.encode_sort(command, &chunk.chosen, &chunk.firsts, &chunk.routes, rows);
            self.ends(command, "sort by expert")?;
        }
        self.product(command, shared(&experts.shared_down, INNER, ROW), shared_hidden, &chunk.output, rows);
        command.name("shared expert, down");
        Ok(())
    }

    /// Keeps the experts of the rows that `Options::prime` counts.
    fn keep_tail(&self, command: &mut Command, block: usize, chunk: &Chunk, span: &Span) -> io::Result<()> {
        let Some((tail, held)) = self.tail else { return Ok(()) };
        let (rows, from) = (span.rows.len(), self.end - held);
        let skipped = from.saturating_sub(span.position);
        if skipped < rows && block + 1 < self.own.blocks.len() {
            let place = (block * held + span.position + skipped - from) * USED;
            let count = (rows - skipped) * USED;
            let constants = [skipped * USED, count, place, 0].map(|value| value as u32);
            command.dispatch(&self.kernels.tail, &[&chunk.chosen, tail], &constants, count.div_ceil(32));
        }
        Ok(())
    }

    /// Shows the scores of the rows of a chunk from row `from` of the prompt on.
    fn scores(&self, span: &Span, chunk: &Chunk, from: usize, see: &mut See<'_>) -> io::Result<()> {
        let rows = span.rows.len();
        let skipped = from.saturating_sub(span.rows.start);
        if skipped >= rows {
            return Ok(());
        }
        let scratch = &self.work.scratch;
        let mut command = self.device.command()?;
        // The output mix has no weights for the streams, and writes none.
        let own_rows = MixRows {
            waiting: &[(&chunk.output, &chunk.weights)], stores: true, weights: &scratch.weights, mixed: &scratch.mixed, keeps: true, exact: true,
        };
        self.mix(&mut command, &self.own.output_mix, chunk, scratch, &own_rows, rows)?;
        command.commit().wait()?;
        for first in (skipped..rows).step_by(MOST_ROWS) {
            let count = MOST_ROWS.min(rows - first);
            let hidden = scratch.exact.part(first * ROW * FLOAT, count * ROW * FLOAT)?;
            let mut command = self.device.command()?;
            let input = Rows { view: &hidden, stride: ROW };
            self.own.head.encode_scores(&mut command, &self.own.exact.head, &self.own.head_matrix, input, count);
            command.commit().wait()?;
            for row in 0..count {
                // SAFETY: the commands have ended.
                let (hidden, scores) = unsafe { (hidden.read(row * ROW, ROW), self.own.head.scores(row)) };
                see(span.rows.start + first + row, &hidden, &scores);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::choice::{Choice as BlockChoice, LIST};
    use crate::attention::{Cache, Kernels as StepKernels, Products as StepProducts, Rows as StepRows, Step};
    use crate::check::Report;
    use crate::metal::{Event, HARDWARE};

    const BLOCK: usize = 7;
    /// Complete blocks that a row chooses.
    const BUDGET: usize = 512;
    const WIDTHS: [usize; 5] = [QUERY_WIDTH, KEY_WIDTH, KEY_WIDTH, INDEX_WIDTH, INDEX_QUERY_WIDTH];

    /// Values around zero, the same ones for the same token.
    fn noise(token: usize, count: usize) -> Vec<f32> {
        let mut state = (token as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (0..count).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1 << 23) as f32 - 1.0
        }).collect()
    }

    /// The products of some tokens, each kind apart. A token's come from one row of
    /// noise, so that its key and its query have to do with each other.
    fn products(tokens: Range<usize>) -> [Vec<f32>; 5] {
        let mut all: [Vec<f32>; 5] = Default::default();
        for token in tokens {
            let own = noise(token, QUERY_WIDTH);
            all.iter_mut().zip(WIDTHS).for_each(|(all, width)| all.extend(&own[..width]));
        }
        all
    }

    /// Reads tokens in passes of 16 rows, and gives the outputs of attention.
    fn steps(device: &Device, cache: &mut Cache, norm: &View, tokens: Range<usize>) -> Vec<f32> {
        let kernels = StepKernels::new(device).unwrap();
        let mut choice = BlockChoice::new(device).unwrap();
        let mut found = Vec::new();
        for first in tokens.clone().step_by(16) {
            let rows = StepRows::chain(first as u32, (tokens.end - first).min(16));
            cache.prepare(device, &rows).unwrap();
            let all = products(first..first + rows.count());
            // SAFETY: every earlier command has ended.
            unsafe { cache.index_rows(BLOCK).unwrap().write(0, &all[3]) };
            let [queries_in, keys, values, _, index_queries] = all.each_ref().map(|part| device.buffer_of(part).unwrap().whole());
            let [queries, output] = [(); 2].map(|()| device.buffer(16 * OUTPUT_WIDTH * FLOAT).unwrap().whole());
            let step = Step {
                cache, block: BLOCK, rows: &rows, queries: &queries,
                products: StepProducts { queries: &queries_in, keys: &keys, values: &values },
            };
            let mut command = device.command().unwrap();
            kernels.store(&mut command, &step, [norm; 3]).unwrap();
            command.barrier();
            if rows.longest() > ATTENDED {
                let seen = Seen::Pass(&rows);
                choice.prepare(device, seen).unwrap();
                choice.score(&mut command, cache, BLOCK, seen, &index_queries, [norm; 2]).unwrap();
                command.barrier();
                choice.select(&mut command, cache, BLOCK, seen);
                command.barrier();
                choice.attend(&kernels, &mut command, &step, &output);
            } else {
                kernels.attend(&mut command, &step, &output);
            }
            command.barrier();
            kernels.keep(&mut command, cache, &rows, rows.count() - 1);
            command.commit().wait().unwrap();
            // SAFETY: the command has ended.
            found.extend(unsafe { output.read::<f32>(0, rows.count() * OUTPUT_WIDTH) });
        }
        found
    }

    /// A machine without the matrix units runs no prompt, but it can tell whether
    /// the kernels are valid.
    #[test]
    fn every_source_compiles() {
        let device = Device::open().unwrap();
        device.library(prompt::ROWS_SOURCE, &[]).unwrap();
        for sets in 1..=4 {
            for (format, hold, exact) in [(Format::Q8_0, true, false), (Format::Q6_K, true, true), (Format::Q6_K, false, false)] {
                MixProducts::library(&device, format, Tile { sets, simds: 2 }, hold, exact).unwrap();
            }
        }
        for staged in [Staged::new(48), Staged { batch: 32, ..Staged::new(32) }] {
            MixProducts::staged(&device, Format::Q8_0, staged).unwrap();
        }
        for layout in [4, 0] {
            PromptExperts::library(&device, prompt::ExpertForm::BEST, layout).unwrap();
        }
        recurrent_library(&device).unwrap();
        for form in [StateForm::Sums, StateForm::Pairs, StateForm::Blocks] {
            state_library(&device, form).unwrap();
        }
        for chosen in [0, 1] {
            device.library(prompt::ATTENTION_SOURCE, &[("CHOSEN", chosen)]).unwrap();
        }
        for together in [1, 2, 4] {
            device.library(&format!("{}\n{}", prompt::ATTENTION_SOURCE, prompt::SHARED_SOURCE), &[("TOGETHER", together)]).unwrap();
        }
        device.safe_library(attention::SOURCE, &[("CHAIN", 1), ("RING", 4096)]).unwrap();
    }

    /// The state after chunks of several lengths, and what every row read of it, against
    /// the recurrence in f64 from the same keys, queries, values and gates.
    #[test]
    fn every_form_of_the_state_is_as_near_to_f64_as_row_by_row() {
        use prompt::state::{exact, Rows, HEAD};
        const CHUNKS: [usize; 5] = [130, 64, 16, 1, 5];
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            println!("{} has no matrix units, so no prompt pass", device.name());
            return;
        }
        let rows: usize = CHUNKS.iter().sum();
        // Neighbours are alike, so that a key reads much of what the ones before it wrote.
        let mut projected = noise(0, rows * PROJECTED);
        for at in PROJECTED..projected.len() {
            projected[at] = 0.8 * projected[at - PROJECTED] + 0.6 * projected[at];
        }
        let gates: Vec<f32> = noise(1, rows * 2 * STATE_HEADS).iter().map(|gate| 2.0 * gate).collect();
        let made = |values: Vec<f32>| device.buffer_of(&values).unwrap().whole();
        let near = |token: usize, count: usize, base: f32, scale: f32| made(noise(token, count).iter().map(|value| base + scale * value).collect());
        let weights = recurrent::Weights {
            // From decays near one to fast ones.
            convolution: near(2, 4 * (2 * STATE_KEYS + STATE_VALUES), 0.2, 0.5), a: near(3, STATE_HEADS, -0.5, 0.4),
            bias: near(4, STATE_HEADS, -4.0, 4.0), norm: near(5, HEAD, 1.0, 0.25),
        };
        let view = |bytes: usize| device.buffer(bytes).unwrap().whole();

        let run = |form: StateForm| {
            let kernels = StateKernels::new(&device, form).unwrap();
            let usual = StateKernels::new(&device, StateForm::Rows).unwrap();
            let (state, tape) = (view(Recurrent::STATE_BYTES), view(32 * 2 * STATE_VALUES * FLOAT));
            let (mut first, mut lines, mut outputs) = (0, Vec::new(), Vec::new());
            let mut read = [const { Vec::<f32>::new() }; 4];
            for count in CHUNKS {
                let padded = count.next_multiple_of(64);
                let [pairs, own_pairs] = [(); 2].map(|()| view(2 * padded * STATE_KEYS * FLOAT));
                // Memory may hold anything, so a block that is short has to say so.
                // SAFETY: no command uses the new memory.
                unsafe { pairs.write(0, &vec![f32::NAN; 2 * padded * STATE_KEYS]) };
                let [values, own_values] = [(); 2].map(|()| view(padded * STATE_VALUES * FLOAT));
                let [factors, own_factors] = [(); 2].map(|()| view(padded * STATE_FACTORS * FLOAT));
                let (solved, output) = (view(StateKernels::solved_bytes(StateForm::Blocks, padded)), view(padded * STATE_VALUES * ROUNDED));
                let inputs = made(projected[first * PROJECTED..][..count * PROJECTED].to_vec());
                let gates = made(gates[first * 2 * STATE_HEADS..][..count * 2 * STATE_HEADS].to_vec());
                let last = if first == 0 { [u32::from(u8::MAX); 3] } else { [0, 1, 2] };
                let chunk = [count as u32, u32::from(first == 0), last[0], last[1], last[2]];
                let [queries, keys] = StateKernels::halves(&own_pairs, count).unwrap();
                let mut command = device.command().unwrap();
                command.dispatch(&usual.inputs, &[
                    &tape, &inputs, &gates, &weights.convolution, &weights.a, &weights.bias, &queries, &keys, &own_values, &own_factors,
                ], &chunk, count * STATE_KEY_HEADS);
                command.barrier();
                kernels.encode(&mut command, &StateRows {
                    state: &state, tape: &tape, weights: &weights, projected: &inputs, gates: &gates, pairs: &pairs, values: &values,
                    factors: &factors, solved: &solved, output: &output,
                }, &chunk, count, &|_, _| Ok(())).unwrap();
                command.commit().wait().unwrap();
                // SAFETY: the command has ended.
                unsafe {
                    for (read, (view, width)) in read.iter_mut().zip([
                        (&queries, STATE_KEYS), (&keys, STATE_KEYS), (&own_values, STATE_VALUES), (&own_factors, STATE_FACTORS),
                    ]) {
                        read.extend(view.read::<f32>(0, count * width));
                    }
                    lines.extend(values.read::<f32>(0, count * STATE_VALUES));
                    outputs.extend(output.read::<u16>(0, count * STATE_VALUES));
                }
                first += count;
            }
            // SAFETY: as above.
            let state = unsafe { state.read::<f32>(0, STATE_HEADS * HEAD * HEAD) };
            (state, lines, outputs, read)
        };

        let pick = |all: &[f32], width: usize, from: usize, count: usize| -> Vec<f32> {
            all.chunks(width).flat_map(|row| &row[from..from + count]).copied().collect()
        };
        let forms = [StateForm::Rows, StateForm::Blocks].map(|form| (form, run(form)));
        let mut worst = [[0.0_f64; 2]; 2];
        for ((form, (state, lines, outputs, read)), worst) in forms.iter().zip(&mut worst) {
            assert!(state.iter().chain(lines).all(|value| value.is_finite()));
            assert!(outputs.len() == rows * STATE_VALUES);
            let [queries, keys, values, factors] = read;
            for head in 0..STATE_HEADS {
                let key_head = head % STATE_KEY_HEADS;
                let [keys, queries] = [keys, queries].map(|all| pick(all, STATE_KEYS, key_head * HEAD, HEAD));
                let own = pick(values, STATE_VALUES, head * HEAD, HEAD);
                let [decays, betas] = [STATE_KEY_HEADS + head, STATE_KEY_HEADS + STATE_HEADS + head].map(|at| pick(factors, STATE_FACTORS, at, 1));
                let mut expected = vec![0.0; HEAD * HEAD];
                let expected_lines = exact(&Rows { keys: &keys, queries: &queries, values: &own, decays: &decays, betas: &betas }, &mut expected);
                let found = pick(lines, STATE_VALUES, head * HEAD, HEAD);
                worst[0] = worst[0].max(prompt::state::distance(&expected, &state[head * HEAD * HEAD..][..HEAD * HEAD]));
                worst[1] = worst[1].max(prompt::state::distance(&expected_lines, &found));
            }
            println!("{form:?}: the worst head is {:.1} of 2^-24 off, its rows {:.1}", worst[0], worst[1]);
        }
        for at in 0..2 {
            assert!(worst[1][at] <= (2.0 * worst[0][at]).max(24.0));
        }
        // The other layouts of the same operations leave the same bits.
        let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let expected = &forms[0].1;
        for form in [StateForm::Sums, StateForm::Pairs] {
            let found = run(form);
            assert!(bits(&found.0) == bits(&expected.0), "{form:?} leaves another state");
            assert!(bits(&found.1) == bits(&expected.1), "{form:?} reads other rows");
            assert!(found.2 == expected.2, "{form:?} gives other output rows");
        }
        let near = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        println!("{} of {} output values have other bits", near(&forms[0].1.2, &forms[1].1.2), rows * STATE_VALUES);
        assert!(near(&forms[0].1.2, &forms[1].1.2) * 100 <= rows * STATE_VALUES);
    }

    /// Commands that take a while, and the event that counts those that ended.
    struct Slow {
        device: Device,
        kernel: Pipeline,
        memory: View,
        ended: Event,
        sent: u64,
    }

    impl Slow {
        fn new() -> Self {
            const SPIN: &str = "#include <metal_stdlib>
                using namespace metal;
                kernel void spin(device atomic_uint *value [[buffer(0)]], uint thread_index [[thread_index_in_threadgroup]]) {
                    for (uint i = 0; i < 200000; ++i) atomic_fetch_add_explicit(value, thread_index, memory_order_relaxed);
                }";
            let device = Device::open().unwrap();
            let kernel = device.library(SPIN, &[]).unwrap().pipeline("spin", 32).unwrap();
            let (memory, ended) = (device.buffer(4).unwrap().whole(), device.event().unwrap());
            Self { device, kernel, memory, ended, sent: 0 }
        }

        fn command(&mut self) -> Running {
            let mut command = self.device.command().unwrap();
            command.dispatch::<u32>(&self.kernel, &[&self.memory], &[], 1);
            self.sent += 1;
            command.commit_and_signal(&self.ended, self.sent)
        }
    }

    /// The error comes back only when no command runs any more, because the store
    /// then takes back the memory that they use.
    #[test]
    fn a_failed_read_waits_for_the_commands_that_were_sent() {
        let mut slow = Slow::new();
        let rooms = [(); 2].map(|()| slow.device.buffer(64).unwrap());
        for fails in 0..4 {
            let ((ask, jobs), (done, used), (arrive, arrivals)) = (channel(), channel(), channel());
            (0..4).for_each(|key| ask.send(Job(vec![key])).unwrap());
            drop(ask);
            let read = |keys: &[u32], _: &Buffer| if keys == [fails] { Err(io::Error::other("a failed read")) } else { Ok(()) };
            let error = std::thread::scope(|scope| {
                let rooms = &rooms;
                let loading = scope.spawn(move || load_experts(read, rooms, &jobs, &used, arrive));
                // The pass sends a command for each room that arrives, and stops when none comes.
                while arrivals.recv().is_ok() {
                    done.send(slow.command()).unwrap();
                }
                done.send(slow.command()).unwrap();
                drop(done);
                loading.join().unwrap().err().unwrap()
            });
            assert_eq!((error.to_string().as_str(), slow.ended.value()), ("a failed read", slow.sent));
        }
    }

    #[test]
    fn a_failed_fetch_waits_for_the_commands_that_were_sent() {
        let mut slow = Slow::new();
        let spans: Vec<_> = (0..4).map(|chunk| Span { rows: chunk * 64..(chunk + 1) * 64, position: chunk * 64 }).collect();
        let groups: Vec<_> = spans.chunks(1).collect();
        let view = |bytes| slow.device.buffer(bytes).unwrap().whole();
        let host: Vec<_> = (0..SETS).map(|_| vec![HostRows {
            tokens: view(64 * 4), rotations: view(ring(64) * ROTATION * FLOAT), packed: view(64 * TOKEN_BYTES),
        }]).collect();
        for fails in 0..4 {
            let ((freed, free), (prepare, preparations)) = (channel(), channel());
            let mut fetches = 0;
            let fetch = |_: &[Window], _: &mut [u8]| {
                fetches += 1;
                if fetches > fails { Err(io::Error::other("a failed fetch")) } else { Ok(1) }
            };
            let error = std::thread::scope(|scope| {
                let (groups, host) = (&groups, &host);
                let window = Window::START;
                let preparing = scope.spawn(move || prepare_groups(fetch, &[1; 256], window, groups, host, 64, &free, prepare));
                while let Ok(prepared) = preparations.recv() {
                    if matches!(prepared, Prepared::All) {
                        freed.send(vec![slow.command(), slow.command()]).unwrap();
                    }
                }
                freed.send(vec![slow.command()]).unwrap();
                drop(freed);
                preparing.join().unwrap().err().unwrap()
            });
            assert_eq!((error.to_string().as_str(), slow.ended.value()), ("a failed fetch", slow.sent));
        }
    }

    /// Every form sums the exact products with the rounding of FP32. On average none may
    /// err by more than that of one sum, and none by more than 16 of them.
    #[test]
    fn every_router_scores_as_exactly_as_the_first() {
        const ROWS: usize = 130;
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            println!("{} has no matrix units, so no prompt pass", device.name());
            return;
        }
        // Weights of different sizes, and one channel far above the others.
        let mut weights: Vec<f32> = (0..EXPERTS as usize).flat_map(|expert| noise(expert, ROW)).collect();
        weights.iter_mut().zip(noise(900, 7919).iter().cycle()).for_each(|(value, other)| *value *= 0.03 * other.powi(4));
        let mut inputs: Vec<f32> = (0..ROWS).flat_map(|row| noise(1000 + row, ROW)).collect();
        inputs.iter_mut().zip(noise(901, 6007).iter().cycle()).for_each(|(value, other)| *value *= 3.0 * other * other);
        inputs.chunks_mut(ROW).for_each(|row| row[77] *= 40.0);
        let shared = noise(3, ROW);
        let products = |row: usize, expert: usize| {
            let own = &weights[expert * ROW..][..ROW];
            inputs[row * ROW..][..ROW].iter().zip(own).map(|(a, b)| f64::from(*a) * f64::from(*b))
        };
        let exact: Vec<(f64, f64)> = (0..ROWS * EXPERTS as usize)
            .map(|at| products(at / EXPERTS as usize, at % EXPERTS as usize).fold((0.0, 0.0), |sum, one| (sum.0 + one, sum.1 + one.abs()))).collect();

        inputs.resize(ROWS.next_multiple_of(64) * ROW, 0.0);
        let views = [&weights, &shared, &inputs].map(|values| device.buffer_of(values).unwrap().whole());
        let [router, shared, rows] = &views;
        let bound = inputs.iter().fold(0.0_f32, |most, value| most.max(value.abs()));
        let largest = weights.iter().fold(0.0_f32, |most, value| most.max(value.abs()));
        let scales = [power(largest), power(bound), 1.0 / (power(largest) * power(bound))];
        let first = device.library(prompt::ROWS_SOURCE, &[]).unwrap().pipeline("lwie_prompt_route", 256).unwrap();
        let mut errors = Vec::new();
        for tiled in [false, true] {
            let scores = device.buffer(ROWS.next_multiple_of(64) * SCORES * FLOAT).unwrap().whole();
            let mut command = device.command().unwrap();
            if tiled {
                encode_route_tiles(&mut command, &route_tiles(&device).unwrap(), &scales, &[router, rows, &scores], ROWS);
            } else {
                command.dispatch(&first, &[router, shared, rows, &scores], &[ROWS as u32, 0, SCORES as u32], (ROWS.div_ceil(8) * SCORES).div_ceil(8));
            }
            command.commit().wait().unwrap();
            // SAFETY: the command has ended.
            let found = unsafe { scores.read::<f32>(0, ROWS * SCORES) };
            let error = |at: usize| (f64::from(found[at / EXPERTS as usize * SCORES + at % EXPERTS as usize]) - exact[at].0).abs() / exact[at].1;
            let all: Vec<f64> = (0..exact.len()).map(error).collect();
            let (mean, most) = (all.iter().sum::<f64>() / all.len() as f64, all.iter().copied().fold(0.0, f64::max));
            println!("{}: mean error {mean:.2e} of the sum of sizes, largest {most:.2e}", if tiled { "The router in tiles" } else { "The first router" });
            errors.push((mean, most));
        }
        // Each form has 32 short chains of sums. One chain over all inputs loses more.
        for (mean, most) in &errors {
            assert!(*mean <= 2.0_f64.powi(-24) && *most <= 2.0_f64.powi(-20));
        }
    }

    /// The spread sort gives the lists of the first one, whatever the experts.
    #[test]
    fn both_sorts_give_the_same_lists() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            println!("{} has no matrix units, so no prompt pass", device.name());
            return;
        }
        let sorts = [false, true].map(|spread| PromptExperts::new(&device, prompt::ExpertForm::COPIED, spread).unwrap());
        for (rows, few) in [(1, false), (7, false), (33, true), (64, false), (100, true), (2048, false), (2048, true), (8192, false)] {
            let chosen: Vec<u16> = (0..rows).flat_map(|row| {
                let first = (noise(row, 1)[0].abs() * if few { 9.0 } else { 256.0 }) as u16;
                (0..USED as u16).map(move |k| (first + k * if few { 1 } else { 31 }) % EXPERTS as u16)
            }).collect();
            let chosen_view = device.buffer_of(&chosen).unwrap().whole();
            let found = [&sorts[0], &sorts[1]].map(|sort| {
                let (firsts, routes) = (device.buffer(SCORES * 4).unwrap().whole(), device.buffer(rows * USED * 2).unwrap().whole());
                let mut command = device.command().unwrap();
                sort.encode_sort(&mut command, &chosen_view, &firsts, &routes, rows);
                command.commit().wait().unwrap();
                // SAFETY: the command has ended.
                unsafe { (firsts.read::<u32>(0, SCORES), routes.read::<u16>(0, rows * USED)) }
            });
            assert!(found[0] == found[1], "{rows} rows");
            assert!(found[1].1.windows(2).all(|two| {
                let key = |route: u16| (chosen[usize::from(route)], route);
                key(two[0]) < key(two[1])
            }));
        }
    }

    /// The store gives this memory up before the pass takes it.
    #[test]
    fn the_work_takes_the_bytes_that_the_store_gives() {
        let device = Device::open().unwrap();
        for (width, count, rooms, forms) in [(64, 1, 2, Forms::BEST), (512, 2, 3, Forms::BEST), (512, 2, 3, Forms::BEST | Forms::OVERLAP)] {
            let options = Options { width, rooms, forms, ..Options::default() };
            let (taken, planned) = (Work::new(&device, &options, width, count).unwrap().memory, Work::bytes(&options, width, count));
            assert!(taken.abs_diff(planned) * 100 <= taken, "{taken} bytes, and {planned} in the plan");
        }
        let mut choice = BlockChoice::new(&device).unwrap();
        let (lists, rotations) = (choice.bytes(), device.buffer(4).unwrap().whole());
        for end in [2052, 8192, 40_000] {
            choice.prepare(&device, Seen::Prompt { first: end - 1, rows: 1, rotations: &rotations }).unwrap();
            assert_eq!(choice.bytes() - lists, choice.prompt_bytes(end as usize));
        }
    }

    /// The rows of a chunk stand before and after the point where they choose, and
    /// their rotations go around the ring.
    #[test]
    fn the_rows_of_a_chunk_attend_as_those_of_steps_do() {
        const FIRST: usize = 2030;
        const ROWS: usize = 64;
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            println!("{} has no matrix units, so no prompt pass", device.name());
            return;
        }
        let options = Options { width: ROWS, rooms: 2, ..Options::default() };
        let norm = device.buffer_of(&noise(3, 256).iter().map(|value| 1.0 + value / 4.0).collect::<Vec<_>>()).unwrap().whole();
        let mut plain = Cache::new(&device).unwrap();
        let expected = steps(&device, &mut plain, &norm, 0..FIRST + ROWS).split_off(FIRST * OUTPUT_WIDTH);

        // Near scores or not, and the rows that share a list. The first arm gives the
        // lists that all the others have to choose too.
        let mut listed: Option<Vec<Vec<u16>>> = None;
        for (scoring, together) in [
            (Scoring::Exact, 0), (Scoring::Near, 0), (Scoring::Exact, 1), (Scoring::Exact, 2), (Scoring::Exact, 4), (Scoring::Near, 4),
        ] {
            let mut cache = Cache::new(&device).unwrap();
            steps(&device, &mut cache, &norm, 0..FIRST);
            let extents = cache.reserve(&device, (FIRST + ROWS) as u64).unwrap();
            let addresses: Vec<_> = extents.iter().map(|extent| extent.address().unwrap()).collect();
            let addresses = device.buffer_of(&addresses).unwrap().whole();
            let work = Work::new(&device, &options, ROWS, 1).unwrap();
            let (scratch, rotations) = (&work.scratch, &work.host[0][0].rotations);
            let kernels = Attention::new(&device, ROWS, together).unwrap();
            let mut choice = BlockChoice::new(&device).unwrap().always(scoring);
            choice.prepare(&device, Seen::Prompt { first: (FIRST + ROWS - 1) as u32, rows: 1, rotations }).unwrap();
            // SAFETY: no command uses the work yet.
            unsafe {
                for position in FIRST - 3..FIRST + ROWS {
                    rotations.write(position % kernels.ring() * ROTATION, &attention::rotation(position as u32));
                }
                let views = [&scratch.queries, &scratch.keys, &scratch.values, &scratch.index_keys, &scratch.index_queries];
                views.into_iter().zip(products(FIRST..FIRST + ROWS)).for_each(|(view, values)| view.write(0, &values));
            }
            let mut command = device.command().unwrap();
            let norms = [(); 3].map(|()| norm.clone());
            let chunk = prompt_attention::Chunk {
                cache: &cache, choice: &choice, extents: &extents, addresses: &addresses, rotations, memory: scratch.attention(), block: BLOCK,
                position: FIRST, rows: ROWS, norms: &norms, index_query_norm: &norm,
            };
            kernels.encode(&mut command, &chunk, true, &|_, _| Ok(())).unwrap();
            command.commit().wait().unwrap();
            // SAFETY: every command has ended.
            let (found, [expected_cache, found_cache]) = unsafe {
                let found = scratch.attended.read::<u16>(0, ROWS * OUTPUT_WIDTH);
                (found, [&plain, &cache].map(|cache| cache.read(BLOCK, FIRST + ROWS).unwrap()))
            };
            assert!(expected_cache.keys == found_cache.keys && expected_cache.values == found_cache.values);
            assert!(expected_cache.block_keys == found_cache.block_keys);

            let all = ATTENDED as usize - FIRST;
            let lists: Vec<Vec<u16>> = (all..ROWS).map(|row| {
                let seen = FIRST + row + 1;
                let count = BUDGET + usize::from(!seen.is_multiple_of(4));
                // SAFETY: as above.
                unsafe {
                    if together == 0 {
                        return choice.lists().read((row - all) * LIST, count);
                    }
                    let joined: Vec<u32> = scratch.scores.read((row - all) / together * together * LIST, together * LIST);
                    let own = |place: &&u32| **place >> ((row - all) % together) & 1 == 1;
                    joined[1..][..joined[0] as usize].iter().filter(own).map(|place| (place >> 4) as u16).collect()
                }
            }).collect();
            assert!(*listed.get_or_insert_with(|| lists.clone()) == lists, "{scoring:?}, {together} rows with a list");

            let found: Vec<_> = found.into_iter().map(|bits| f32::from_bits(u32::from(bits) << 16)).collect();
            let mut report = Report::default();
            for (name, rows) in [("every token", 0..all), ("chosen blocks", all..ROWS)] {
                let part = rows.start * OUTPUT_WIDTH..rows.end * OUTPUT_WIDTH;
                report.compare_rounded(name, 1e-2, &expected[part.clone()], &found[part]);
            }
            println!("{scoring:?}, {together} rows with a list\n{report}");
            assert!(report.passed(), "{report}");
        }
    }
}
