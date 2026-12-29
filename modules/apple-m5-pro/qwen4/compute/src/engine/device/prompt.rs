//! Reads a prompt, block after block over the chunks of a group.
//!
//! Three threads work at once. One prepares what a group needs from the host: its
//! tokens, its rotations and its n-gram rows. One reads the absent experts of the
//! next blocks into rooms. The caller's encodes, and waits only for those two.
//! `../../../../prompt-pass.md` lists the commands of a block.

use super::{invalid, needs_every_score, Copy, Engine, Matrix, Mix, Session, FLOAT, ROW};
use crate::attention::choice::{Scoring, Seen};
use crate::attention::{
    self, ATTENDED, INDEX_QUERY_WIDTH, INDEX_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH,
};
use crate::decode::{from_bf16, Format};
use crate::dense_product::{self, Choice, Rows, Shape, MOST_ROWS};
use crate::embedding::{Table, ROW_BYTES};
use crate::expert_step::Matrices;
use crate::expert_store::{self, Placed, Slots, CHUNK, STAGE_BYTES};
use crate::memory::EXPERT_BYTES;
use crate::metal::{Command, Device, Library, Pipeline, Pool, Running, Times, View};
use crate::ngram::history::REACH;
use crate::ngram::kernels::{State as NgramState, FACTORS};
use crate::ngram::store::{RowStore, Window, TOKEN_BYTES};
use crate::output::{Candidate, Scored, Selection};
use crate::prompt::attention::{self as prompt_attention, ring, Attention, Memory};
use crate::prompt::experts::{Operands as ExpertOperands, PromptExperts, Stage};
use crate::prompt::product::{Form, Operand, Products, Staged, Stored, ROOM_ROWS};
use crate::prompt::recurrent::{PromptState, StateForm, StateRows};
use crate::prompt::{self, chunks, Forms, Options, Part, ATTENTION_BATCH, READERS_FROM};
use crate::qwen4::{EXPERTS, EXPERT_WIDTH, MIX_RANK, NGRAM_BLOCK, STREAMS};
use crate::recurrent::{self, Recurrent};
use crate::routing::store::{Load, Use};
use crate::routing::USED;
use crate::stream_mix::MixWeights;
use std::cell::RefCell;
use std::collections::hash_map::{Entry, HashMap};
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const ROUNDED: usize = size_of::<u16>();
const WIDE: usize = ROW * STREAMS as usize;
const INNER: usize = EXPERT_WIDTH as usize;
const RANK: usize = MIX_RANK as usize;
const WEIGHTS: usize = STREAMS as usize * FLOAT;
const PROJECTED: usize = Recurrent::PROJECTED_BYTES / FLOAT;
/// Values of an output row of the recurrent step.
const STATE_VALUES: usize = Recurrent::OUTPUT_BYTES / FLOAT;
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
    /// Blocks whose absent experts were all asked for before their routes were known.
    pub ahead: usize,
    /// Experts read before the routes of their block were known, and those of them that
    /// it used (`Options::guess`).
    pub guesses: usize,
    pub guessed: usize,
    /// What the last group that decided by `Options::probe` saw: the absent experts of its
    /// later blocks, and those that its first blocks used.
    pub probed: [usize; 2],
    /// Groups of n-gram rows read from the SSD, and the time of all the fetches.
    pub ngram_reads: usize,
    pub fetching: Duration,
    /// The time in which this thread had nothing to encode until experts, routes
    /// or n-gram rows came.
    pub waiting: Duration,
    /// The part of it for n-gram rows.
    pub rows_waiting: Duration,
    /// The time from the first command to the last, and the part of it in which
    /// the device ran one.
    pub span: Duration,
    pub busy: Duration,
    /// The part of `busy` of each stage, and its commands, with `Options::apart`.
    pub stages: Vec<(&'static str, Duration, usize)>,
    /// The time before the pass, for the room and the memory, and after it.
    pub before: Duration,
    /// Then the time until the threads start, for the working memory.
    pub made: Duration,
    pub after: Duration,
    /// Rows whose experts are not those of sums in f64, and the rows that
    /// `Options::checks` compared.
    pub strays: usize,
    pub checked: usize,
    /// With `Options::checks`, the experts of each row for each block that routes.
    pub chosen: Vec<Vec<u32>>,
    /// With them, the rows of the prompt that took an expert from a room and not from
    /// the store, with its key.
    pub roomed: Vec<(Range<usize>, u32)>,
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
    /// memory back to the expert store. A caller that keeps the view through a pass calls
    /// `Engine::lend` before, or experts can take its bytes.
    pub window: Option<View>,
    /// Sets of rows that shared a list of blocks, and the blocks of all those lists.
    pub joined: [usize; 2],
    /// The best tokens after the last one, of `Engine::prompt_with_answer`.
    pub best: Vec<Candidate>,
}

impl<'a> From<&'a Matrix> for Operand<'a> {
    fn from(matrix: &'a Matrix) -> Self {
        Self {
            shape: matrix.shape,
            view: &matrix.view,
            arranged: true,
        }
    }
}

/// The products of the mixes, each with the small step after it, by the format of the
/// matrix. `down` also goes by its parts, and `up` by whether it gates the streams in FP32.
struct MixProducts {
    down: HashMap<(Format, usize), Pipeline>,
    up: HashMap<(Format, bool), Pipeline>,
    /// With `Forms::MIX_INJECT`, the norm that gives the weights of the streams.
    inject: Option<HashMap<Format, Pipeline>>,
    form: Staged,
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

/// What `staged.metal` makes of its sums for a mix.
const FIRST_HALF: [(&str, i64); 2] = [("MIX", 1), ("INJECTED", 0)];
/// The same without the weights of the streams.
const LOW_ROWS: [(&str, i64); 2] = [("MIX", 1), ("INJECTED", 1)];

fn second_half(exact: bool) -> [(&'static str, i64); 2] {
    [("MIX", 2), ("EXACT", exact.into())]
}

impl MixProducts {
    /// `lwie_prompt_product` with the small step of a mix after it.
    fn library(
        device: &Device,
        format: Format,
        form: Form,
        half: [(&'static str, i64); 2],
    ) -> io::Result<Library> {
        const BF16_RESULT: i64 = 2;
        let simds = match form {
            Form::Staged(own) => own.simds,
            Form::Held(own) => own.simds,
            Form::Sets(_) => return Err(invalid("A mix has staged and held products".into())),
        };
        let (source, mut macros) = form.source(format, true, simds, BF16_RESULT);
        macros.extend(half);
        device.library(&source, &macros)
    }

    fn inject_library(device: &Device, format: Format) -> io::Result<Library> {
        // The kernel decodes in lanes, and no choice of a product matters.
        let macros = Choice::lanes(1, 1).macros(format, 1, false);
        device.library(
            &format!("{}\n{}", dense_product::SOURCE, prompt::MIX_NORM_SOURCE),
            &macros,
        )
    }

    /// The form of the first product. Held weights win for 256 outputs, and a chunk of few
    /// rows needs the parts.
    fn first(&self, parts: usize) -> Form {
        Self::first_of(self.form, parts, self.inject.is_some())
    }

    fn first_of(form: Staged, parts: usize, inject: bool) -> Form {
        if inject && parts == 1 {
            Form::NARROW
        } else {
            Form::Staged(Staged { parts, ..form })
        }
    }

    fn new<'a>(
        device: &Device,
        form: Staged,
        parts: [usize; 2],
        inject: bool,
        mixes: impl IntoIterator<Item = &'a MixWeights>,
    ) -> io::Result<Self> {
        let (mut down, mut up, mut norms) = (HashMap::new(), HashMap::new(), HashMap::new());
        let half = if inject { LOW_ROWS } else { FIRST_HALF };
        for mix in mixes {
            let (first, second) = (mix.down_shape.format, mix.up_shape.format);
            for parts in parts {
                let form = Self::first_of(form, parts, inject);
                if let Some(problem) = form.problem_with(mix.down_shape) {
                    return Err(invalid(problem.into()));
                }
                if let Entry::Vacant(place) = down.entry((first, parts)) {
                    place.insert(
                        Self::library(device, first, form, half)?
                            .pipeline("lwie_prompt_product", form.threads(mix.down_shape))?,
                    );
                }
            }
            if inject {
                if let Entry::Vacant(place) = norms.entry(first) {
                    place.insert(
                        Self::inject_library(device, first)?
                            .pipeline("lwie_prompt_norm_inject", 256)?,
                    );
                }
            }
            for exact in [false, true] {
                if let Entry::Vacant(place) = up.entry((second, exact)) {
                    let form = Form::Staged(Staged { parts: 1, ..form });
                    place.insert(
                        Self::library(device, second, form, second_half(exact))?
                            .pipeline("lwie_prompt_product", form.threads(mix.up_shape))?,
                    );
                }
            }
        }
        Ok(Self {
            down,
            up,
            inject: inject.then_some(norms),
            form,
        })
    }

    fn encode_down(
        &self,
        command: &mut Command,
        mix: &MixWeights,
        own: &MixRows<'_>,
        scratch: &Scratch,
        parts: usize,
        rows: usize,
    ) {
        let shape = mix.down_shape;
        let form = self.first(parts);
        let outputs = if self.inject.is_some() {
            RANK
        } else {
            shape.outputs
        };
        let constants =
            [shape.inputs, shape.outputs, rows, shape.inputs, RANK].map(|value| value as u32);
        let views = [&mix.down, &scratch.normed, &scratch.low, own.weights];
        // A held product gives no weights of the streams.
        let views = if matches!(form, Form::Held(_)) {
            &views[..3]
        } else {
            &views[..]
        };
        command.dispatch(
            &self.down[&(shape.format, parts)],
            views,
            &constants,
            form.groups(Shape { outputs, ..shape }, rows),
        );
    }

    fn encode_up(
        &self,
        command: &mut Command,
        mix: &MixWeights,
        own: &MixRows<'_>,
        streams: &View,
        scratch: &Scratch,
        rows: usize,
    ) {
        let shape = mix.up_shape;
        let views = [
            &mix.up,
            &scratch.low,
            &scratch.normed,
            streams,
            &scratch.scales,
            &mix.norm,
            own.mixed,
            &scratch.exact,
        ];
        let constants = [
            shape.inputs,
            shape.outputs,
            rows,
            shape.inputs,
            ROW,
            own.keeps.into(),
        ]
        .map(|value| value as u32);
        // A threadgroup takes the same columns of every stream.
        let groups = Form::Staged(self.form).groups(
            Shape {
                outputs: ROW,
                ..shape
            },
            rows,
        );
        command.dispatch(
            &self.up[&(shape.format, own.exact)],
            &views,
            &constants,
            groups,
        );
    }
}

pub(super) struct Kernels {
    products: Products,
    /// With `Forms::MIXES`.
    mixes: Option<MixProducts>,
    norm: Pipeline,
    low: Pipeline,
    mix: Pipeline,
    route: Pipeline,
    /// Scores the routed experts, and then `route` only scores the shared one.
    route_tiles: Option<RouteTiles>,
    /// For each block, the factors of that kernel: of the weights, of the rows, and back.
    scales: Vec<[f32; 3]>,
    choose: Pipeline,
    activate: Pipeline,
    round: Pipeline,
    capture: Pipeline,
    ngram_keep: Pipeline,
    tail: Pipeline,
    pub(super) recurrent: PromptState,
    experts: PromptExperts,
    attention: Attention,
}

/// The kernels of a prompt, for one width of the chunks.
pub(super) struct Reader {
    width: usize,
    forms: Forms,
    mixes: [Staged; 2],
    pub(super) kernels: Kernels,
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
    let most = |view: &View| {
        unsafe { view.read::<f32>(0, view.length() / FLOAT) }
            .iter()
            .fold(0.0_f32, |most, value| most.max(value.abs()))
    };
    let (weights, rows) = (power(most(router)), power(most(norm) * (ROW as f32).sqrt()));
    [weights, rows, 1.0 / (weights * rows)]
}

/// Rows of the first chunk of a group whose experts `Options::checks` compares.
const CHECKED: usize = 64;
/// Views that `read_groups` takes from its pool, and a few more.
const POOL_VIEWS: usize = 32;
/// Chunks of the expert store that hold what the pass takes for any prompt with the
/// default options.
pub(super) const FRONT: usize = 20;

/// How many rows do not have the best eight experts by sums in f64.
fn strays(router: &[f32], rows: &[f32], chosen: &[u16]) -> usize {
    rows.chunks(ROW)
        .zip(chosen.chunks(USED))
        .filter(|(row, chosen)| {
            let mut scores: Vec<(f64, u16)> = router
                .chunks(ROW)
                .zip(0..)
                .map(|(own, expert)| {
                    (
                        row.iter()
                            .zip(own)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum(),
                        expert,
                    )
                })
                .collect();
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            !scores[..USED]
                .iter()
                .all(|(_, expert)| chosen.contains(expert))
        })
        .count()
}

/// Rounds `values` values to BF16.
fn round(kernel: &Pipeline, command: &mut Command, from: &View, to: &View, values: usize) {
    command.dispatch::<u32>(kernel, &[from, to], &[], values.div_ceil(4 * 256));
}

/// What the mixer of each block reads and gives for the first rows of a prompt.
pub struct MixerTrace {
    copy: Pipeline,
    inputs: View,
    outputs: View,
    rows: usize,
}

const COPY: &str = "
#include <metal_stdlib>
kernel void lwie_trace_mixer(device const uint4 *from [[buffer(0)]], device uint4 *to [[buffer(1)]],
                             uint at [[thread_position_in_grid]]) { to[at] = from[at]; }";
const COPY_THREADS: usize = 256;

impl MixerTrace {
    fn new(device: &Device, blocks: usize, rows: usize) -> io::Result<Self> {
        let view = |value: usize| {
            device
                .buffer(blocks * rows * ROW * value)
                .map(|buffer| buffer.whole())
        };
        let copy = device
            .library(COPY, &[])?
            .pipeline("lwie_trace_mixer", COPY_THREADS)?;
        Ok(Self {
            copy,
            inputs: view(ROUNDED)?,
            outputs: view(FLOAT)?,
            rows,
        })
    }

    fn encode(
        &self,
        command: &mut Command,
        from: &View,
        to: &View,
        block: usize,
        span: &Span,
        value: usize,
    ) -> io::Result<()> {
        let rows = span
            .rows
            .len()
            .min(self.rows.saturating_sub(span.rows.start));
        if rows > 0 {
            let bytes = rows * ROW * value;
            let to = to.part((block * self.rows + span.rows.start) * ROW * value, bytes)?;
            command.dispatch::<u32>(&self.copy, &[from, &to], &[], bytes / 16 / COPY_THREADS);
        }
        Ok(())
    }
}

/// How the recurrent state takes the products of its rows.
fn projected_in(forms: Forms) -> Stored {
    if StateForm::of(forms).rounds() {
        Stored::Bfloat
    } else {
        Stored::Float
    }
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
            apart
                .into_iter()
                .chain([last])
                .for_each(|matrix| add(matrix.shape, true, Stored::Float));
            if let Mix::Recurrent { projection, .. } = &block.mixer {
                add(projection.shape, true, projected_in(options.forms));
            }
        }
        for shape in [
            ngram_shape(WIDE),
            ngram_shape(ROW),
            shared_shape(ROW, INNER),
            shared_shape(INNER, ROW),
        ] {
            add(shape, false, Stored::Float);
        }

        let forms = options.forms;
        let rows = device.library(prompt::ROWS_SOURCE, &[])?;
        let units = forms.has(Forms::ROUTER);
        let scales = if units {
            own.blocks
                .iter()
                .map(|block| factors(&block.experts.router, &block.expert_mix.norm))
                .collect()
        } else {
            Vec::new()
        };
        let kernels = Kernels {
            products: Products::new(device, options.products, products)?,
            mixes: forms
                .has(Forms::MIXES)
                .then(|| {
                    let mixes = own
                        .blocks
                        .iter()
                        .flat_map(|block| [&block.mixer_mix, &block.expert_mix])
                        .chain([&own.output_mix]);
                    let parts = [options.mixes, options.at(0).mixes].map(|form| form.parts);
                    MixProducts::new(
                        device,
                        options.mixes,
                        parts,
                        forms.has(Forms::MIX_INJECT),
                        mixes,
                    )
                })
                .transpose()?,
            norm: rows.pipeline("lwie_prompt_norm", 256)?,
            low: rows.pipeline("lwie_prompt_low", 64)?,
            mix: rows.pipeline("lwie_prompt_mix", 128)?,
            route: rows.pipeline("lwie_prompt_route", 256)?,
            route_tiles: units
                .then(|| RouteTiles::new(device, RouterForm::of(forms)))
                .transpose()?,
            scales,
            choose: rows.pipeline("lwie_prompt_choose", 256)?,
            activate: rows.pipeline("lwie_prompt_activate", 128)?,
            round: rows.pipeline("lwie_prompt_round", 256)?,
            capture: rows.pipeline("lwie_prompt_capture", 128)?,
            ngram_keep: rows.pipeline("lwie_prompt_ngram_keep", 32)?,
            tail: rows.pipeline("lwie_prompt_tail", 32)?,
            recurrent: PromptState::new(device, StateForm::of(forms))?,
            experts: PromptExperts::new(device, options.expert_form(), forms.has(Forms::SORT))?,
            attention: {
                let attention = Attention::new(device, options.width)?;
                match forms.listed() {
                    Some(rows) => attention.with_tiles(device, rows)?,
                    None => attention,
                }
            },
        };
        Ok(Self {
            width: options.width,
            forms,
            mixes: [options.mixes, options.at(0).mixes],
            kernels,
        })
    }
}

/// How the router keeps its weights beside the matrix units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RouterForm {
    /// In their operands, for that many sets of 16 rows. With 0 each set writes its own.
    Held(usize),
    /// In threadgroup memory, where four SIMD groups share them.
    Shared,
}

impl RouterForm {
    fn of(forms: Forms) -> Self {
        if forms.has(Forms::ROUTER_SHARED) {
            Self::Shared
        } else if forms.has(Forms::ROUTER_TWO) {
            Self::Held(2)
        } else {
            Self::Held(0)
        }
    }

    fn library(self, device: &Device) -> io::Result<Library> {
        match self {
            Self::Held(sets) => {
                device.library(prompt::ROUTER_SOURCE, &[("HELD_SETS", sets as i64)])
            }
            Self::Shared => device.library(prompt::ROUTER_SOURCE, &[("SHARED", 1)]),
        }
    }
}

/// The kernels of `router.metal`.
struct RouteTiles {
    form: RouterForm,
    scores: Pipeline,
}

impl RouteTiles {
    fn new(device: &Device, form: RouterForm) -> io::Result<Self> {
        let threads = match form {
            RouterForm::Held(_) => 256,
            RouterForm::Shared => 128,
        };
        Ok(Self {
            form,
            scores: form
                .library(device)?
                .pipeline("lwie_prompt_route_tiles", threads)?,
        })
    }

    /// Scores the routed experts of `rows` rows. `views` has the weights, the rows and the
    /// scores.
    fn encode(&self, command: &mut Command, scales: &[f32; 3], views: &[&View; 3], rows: usize) {
        let [weights, factor, back] = scales.map(f32::to_bits);
        let groups = match self.form {
            RouterForm::Held(0) => rows.div_ceil(64),
            RouterForm::Held(sets) => rows.div_ceil(16 * sets),
            RouterForm::Shared => rows.div_ceil(64) * EXPERTS as usize / 32,
        };
        command.dispatch(
            &self.scores,
            views,
            &[rows as u32, weights, factor, back],
            groups,
        );
    }
}

/// The key and the value matrix of the n-gram stage, in the order of the file.
fn ngram_shape(outputs: usize) -> dense_product::Shape {
    dense_product::Shape {
        format: Format::BF16,
        inputs: ROW,
        outputs,
    }
}

fn shared_shape(inputs: usize, outputs: usize) -> dense_product::Shape {
    dense_product::Shape {
        format: Format::Q8_0,
        inputs,
        outputs,
    }
}

/// Takes views of one buffer, one after another.
struct Spans {
    next: usize,
    most: usize,
    views: Vec<Range<usize>>,
}

impl Spans {
    fn new() -> Self {
        Self {
            next: 0,
            most: 0,
            views: Vec::new(),
        }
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

    fn views(&self, pool: &Pool<'_>) -> io::Result<Vec<View>> {
        let memory = pool.view(self.most)?;
        self.views
            .iter()
            .map(|span| memory.part(span.start, span.len()))
            .collect()
    }
}

/// What the host prepares for one chunk.
struct HostRows {
    tokens: View,
    /// The rows of the embedding, if they come from the file.
    embedded: Option<View>,
    rotations: View,
    packed: View,
}

/// What a chunk keeps from one block to the next.
struct Chunk {
    streams: View,
    /// The output of the experts, until the next mix adds it with `weights`.
    output: View,
    /// Those of the even and of the odd blocks. The norm of a mix reads the weights of the
    /// block before and can write its own, so they never share memory.
    weights: [View; 2],
    /// The rows that the experts read.
    input: View,
    chosen: View,
    routed: View,
    firsts: View,
    routes: View,
    work: View,
    /// The experts that the router of the next block chooses for `input` (`Options::guess`).
    next: View,
}

impl Chunk {
    /// Memory for up to `rows` rows.
    fn new(pool: &Pool<'_>, options: &Options, rows: usize) -> io::Result<(Self, usize)> {
        let mut spans = Spans::new();
        spans.take(
            0,
            [
                rows * ROW_BYTES,
                rows * ROW * FLOAT,
                rows * WEIGHTS,
                rows * WEIGHTS,
                rows * ROW * ROUNDED,
                rows * USED * 2,
                rows * (USED + 1) * FLOAT,
                SCORES * 4,
                rows * USED * 2,
                PromptExperts::work_bytes(options.expert_form(), rows),
                rows * USED * 2,
            ],
        );
        let mut views = spans.views(pool)?.into_iter();
        let mut next = || views.next().expect("each span has a view");
        Ok((
            Self {
                streams: next(),
                output: next(),
                weights: [next(), next()],
                input: next(),
                chosen: next(),
                routed: next(),
                firsts: next(),
                routes: next(),
                work: next(),
                next: next(),
            },
            spans.most,
        ))
    }

    /// `rows` rows from row `first` on. The lists of the experts are those of all the rows.
    fn part(&self, first: usize, rows: usize) -> io::Result<Self> {
        let part = |view: &View, bytes: usize| view.part(first * bytes, rows * bytes);
        Ok(Self {
            streams: part(&self.streams, ROW_BYTES)?,
            output: part(&self.output, ROW * FLOAT)?,
            weights: [
                part(&self.weights[0], WEIGHTS)?,
                part(&self.weights[1], WEIGHTS)?,
            ],
            input: part(&self.input, ROW * ROUNDED)?,
            chosen: part(&self.chosen, USED * 2)?,
            routed: part(&self.routed, (USED + 1) * FLOAT)?,
            firsts: self.firsts.clone(),
            routes: self.routes.clone(),
            work: self.work.clone(),
            next: part(&self.next, USED * 2)?,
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
    /// Nobody reads these.
    next_weights: View,
    shared_gate: View,
    shared_up: View,
    shared_hidden: View,
    /// The routed experts.
    hidden: View,
    outputs: View,
}

impl Scratch {
    fn attention(&self) -> Memory<'_> {
        let Self {
            queries,
            keys,
            values,
            index_keys,
            index_queries,
            rotated,
            rounded,
            scores,
            entry_weights,
            attended,
            ..
        } = self;
        Memory {
            queries,
            keys,
            values,
            index_keys,
            index_queries,
            rotated,
            rounded,
            scores,
            entry_weights,
            attended,
        }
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
    /// The value rows and factors of the last `REACH` tokens and of a chunk, and the
    /// places of the rows that each row reads.
    ngram_values: View,
    ngram_factors: View,
    ngram_slots: View,
    rooms: Vec<View>,
    memory: usize,
}

impl Work {
    /// For groups of `count` chunks of up to `rows` rows, a multiple of 64. The host
    /// brings `embedded` bytes of the embedding for each row.
    fn new(
        pool: &Pool<'_>,
        options: &Options,
        rows: usize,
        count: usize,
        embedded: usize,
    ) -> io::Result<Self> {
        let (mut memory, mut chunk_memory) = (0, 0);
        let mut made = |spans: &Spans| {
            memory += spans.most;
            spans.views(pool).map(Vec::into_iter)
        };
        let next =
            |views: &mut std::vec::IntoIter<View>| views.next().expect("each span has a view");

        let mut spans = Spans::new();
        spans.take(
            0,
            [
                rows * 4,
                ring(options.width) * ROTATION * FLOAT,
                rows * TOKEN_BYTES,
            ],
        );
        if embedded > 0 {
            spans.take(spans.next, [rows * embedded]);
        }
        let host = (0..SETS)
            .map(|_| {
                (0..count)
                    .map(|_| {
                        let mut views = made(&spans)?;
                        Ok(HostRows {
                            tokens: next(&mut views),
                            rotations: next(&mut views),
                            packed: next(&mut views),
                            embedded: views.next(),
                        })
                    })
                    .collect::<io::Result<_>>()
            })
            .collect::<io::Result<_>>()?;

        let grouped = options.grouped();
        let (chunks, whole) = if grouped {
            let (whole, bytes) = Chunk::new(pool, options, rows * count)?;
            chunk_memory += bytes;
            (
                (0..count)
                    .map(|index| whole.part(index * rows, rows))
                    .collect::<io::Result<_>>()?,
                Some(whole),
            )
        } else {
            let chunks = (0..count)
                .map(|_| {
                    let (chunk, bytes) = Chunk::new(pool, options, rows)?;
                    chunk_memory += bytes;
                    Ok(chunk)
                })
                .collect::<io::Result<_>>()?;
            (chunks, None)
        };
        let routes = Self::expert_rows(options, rows, count) * USED;

        let mut spans = Spans::new();
        let (float, rounded) = (rows * FLOAT, rows * ROUNDED);
        spans.take(
            0,
            [
                float * ROW,
                rounded * ROW,
                float * ROW,
                rows * WEIGHTS,
                rows * WEIGHTS,
            ],
        );
        let start = spans.next;
        spans.take(
            start,
            [
                rounded * WIDE,
                float * (RANK + STREAMS as usize),
                rounded * RANK,
                rounded * WIDE,
            ],
        );
        spans.take(start, [float * ROW, rounded * ROW, float * WIDE]);
        let [pairs, values, factors, solved] =
            PromptState::bytes(StateForm::of(options.forms), rows);
        spans.take(
            start,
            [
                float * PROJECTED,
                rows * Recurrent::GATE_BYTES,
                rounded * STATE_VALUES,
                pairs,
                values,
                factors,
                solved.max(FLOAT),
            ],
        );
        spans.take(
            start,
            [
                float * QUERY_WIDTH,
                float * KEY_WIDTH,
                float * KEY_WIDTH,
                float * INDEX_WIDTH,
                float * INDEX_QUERY_WIDTH,
                float * OUTPUT_WIDTH,
                rounded * OUTPUT_WIDTH,
                ATTENTION_BATCH / 3 * 2,
                ATTENTION_BATCH / 3,
                rounded * OUTPUT_WIDTH,
            ],
        );
        spans.take(
            start,
            [
                float * SCORES,
                float * (USED + 1),
                float * INNER,
                float * INNER,
                rounded * INNER,
            ],
        );
        spans.take(
            start,
            [
                routes * INNER * ROUNDED,
                routes * ROW * options.expert_form().output_bytes(),
            ],
        );
        let mut views = made(&spans)?;
        let mut take = || next(&mut views);
        let scratch = Scratch {
            exact: take(),
            mixed: take(),
            added: take(),
            weights: take(),
            scales: take(),
            normed: take(),
            down: take(),
            low: take(),
            gates: take(),
            embedded: take(),
            ngram_input: take(),
            ngram_keys: take(),
            projected: take(),
            state_gates: take(),
            state_output: take(),
            state_pairs: take(),
            state_values: take(),
            state_factors: take(),
            state_solved: take(),
            queries: take(),
            keys: take(),
            values: take(),
            index_keys: take(),
            index_queries: take(),
            rotated: take(),
            rounded: take(),
            scores: take(),
            entry_weights: take(),
            attended: take(),
            router_scores: take(),
            next_weights: take(),
            shared_gate: take(),
            shared_up: take(),
            shared_hidden: take(),
            hidden: take(),
            outputs: take(),
        };

        let mut spans = Spans::new();
        spans.take(
            0,
            [
                (REACH + rows) * ROW * FLOAT,
                (REACH + rows) * FACTORS * FLOAT,
                rows * 16,
            ],
        );
        let mut views = made(&spans)?;
        let [ngram_values, ngram_factors, ngram_slots] =
            [next(&mut views), next(&mut views), next(&mut views)];
        // A tap reads the row and those 3, 6 and 9 tokens before it.
        let slots: Vec<u32> = (0..rows as u32)
            .flat_map(|row| [row, row + 3, row + 6, row + 9])
            .collect();
        // SAFETY: nothing else has the new memory.
        unsafe { ngram_slots.write(0, &slots) };

        let rooms = (0..options.rooms)
            .map(|_| pool.view(options.room * STAGE_BYTES))
            .collect::<io::Result<Vec<_>>>()?;
        memory += chunk_memory + rooms.iter().map(View::length).sum::<usize>();
        Ok(Self {
            rows,
            host,
            chunks,
            whole,
            scratch,
            ngram_values,
            ngram_factors,
            ngram_slots,
            rooms,
            memory,
        })
    }

    /// The most rows whose routed experts run at once.
    fn expert_rows(options: &Options, rows: usize, count: usize) -> usize {
        if options.grouped() {
            rows * count
        } else {
            rows
        }
    }

    /// The bytes that `new` takes, within 1%.
    fn bytes(options: &Options, rows: usize, count: usize, embedded: usize) -> usize {
        let routes = Self::expert_rows(options, rows, count) * USED;
        let host = ring(options.width) * ROTATION * FLOAT + rows * (TOKEN_BYTES + 4 + embedded);
        let chunk = rows * (ROW_BYTES + ROW * FLOAT + ROW * ROUNDED + 128);
        let shared = rows * (2 * ROW * FLOAT + ROW * ROUNDED + 2 * WEIGHTS);
        let recurrent = rows
            * (Recurrent::PROJECTED_BYTES + Recurrent::GATE_BYTES + STATE_VALUES * ROUNDED)
            + PromptState::bytes(StateForm::of(options.forms), rows)
                .iter()
                .sum::<usize>();
        let router = rows * ((SCORES + USED + 1 + 2 * INNER) * FLOAT + INNER * ROUNDED);
        let experts = routes * (INNER * ROUNDED + ROW * options.expert_form().output_bytes());
        let attention = rows
            * ((QUERY_WIDTH + 2 * KEY_WIDTH + INDEX_WIDTH + INDEX_QUERY_WIDTH + OUTPUT_WIDTH)
                * FLOAT
                + 2 * OUTPUT_WIDTH * ROUNDED)
            + ATTENTION_BATCH;
        let ngram = (REACH + rows) * (ROW + FACTORS) * FLOAT + rows * 16;
        SETS * count * host
            + count * chunk
            + shared
            + recurrent.max(experts).max(attention).max(router)
            + ngram
            + options.rooms * options.room * STAGE_BYTES
    }
}

/// Neighboring chunks of a group that run through a block together.
struct Section<'a> {
    spans: &'a [Span],
    chunks: &'a [Chunk],
    host: &'a [HostRows],
    /// Their rows one after another, with `Forms::GROUPED`.
    whole: Option<Chunk>,
}

impl Section<'_> {
    fn rows(&self) -> usize {
        self.spans.iter().map(|span| span.rows.len()).sum()
    }
}

/// Rows of one chunk of the text.
struct Span {
    /// In the prompt.
    rows: Range<usize>,
    /// The position of the first row in the session.
    position: usize,
}

/// The n-gram rows of a chunk, how many groups of them came from the SSD, and in what time.
type ChunkRows = io::Result<(Vec<u8>, usize, Duration)>;

/// The n-gram rows of a prompt. A thread reads chunk after chunk, and is one or two ahead
/// of the pass.
struct RowsAhead {
    /// None once this drops.
    chunks: Option<Receiver<ChunkRows>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for RowsAhead {
    /// Ends the thread and waits for the chunk that it reads, because the library can be
    /// unloaded after this.
    fn drop(&mut self) {
        self.chunks.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl RowsAhead {
    /// `window` is that of the token before the first one.
    fn start(
        table: Arc<Mutex<RowStore>>,
        tokens: Vec<u32>,
        mut window: Window,
        chunks: Vec<Range<usize>>,
        readers: usize,
    ) -> io::Result<Self> {
        let (found, arrivals) = sync_channel(1);
        let read = move || {
            let mut table = table.lock().expect("a fetch does not panic");
            let mut fetch = |chunk: Range<usize>| {
                let start = Instant::now();
                let windows: Vec<_> = tokens[chunk]
                    .iter()
                    .map(|&token| {
                        window = window.then(token);
                        window
                    })
                    .collect();
                let mut packed = vec![0; windows.len() * TOKEN_BYTES];
                table.set_readers(readers)?;
                let fetched = table.fetch(&windows, &mut packed);
                // The decode steps read few rows.
                table.set_readers(0)?;
                Ok((packed, fetched?.read, start.elapsed()))
            };
            for chunk in chunks {
                let rows = fetch(chunk);
                let failed = rows.is_err();
                if found.send(rows).is_err() || failed {
                    return;
                }
            }
        };
        let thread = std::thread::Builder::new()
            .name("ngram-prompt".into())
            .spawn(read)?;
        Ok(Self {
            chunks: Some(arrivals),
            thread: Some(thread),
        })
    }

    /// Writes the rows of the next chunk. Gives the groups read and the time that took.
    fn next(&self, packed: &mut [u8]) -> io::Result<(usize, Duration)> {
        let (rows, count, time) = self
            .chunks
            .as_ref()
            .and_then(|chunks| chunks.recv().ok())
            .ok_or_else(|| io::Error::other("The n-gram rows of a prompt end early"))??;
        packed.copy_from_slice(&rows);
        Ok((count, time))
    }
}

/// Experts of one block to read into the next room.
enum Job {
    Needed(Vec<u32>),
    /// A room of a block that may turn out to wait for its routes, and whether it is the
    /// block's first. Once the pass has closed the gate, the blocks that have not begun are
    /// passed over, and take no room.
    Ahead(Vec<u32>, bool, Arc<Gate>),
    Guesses(Guesses),
}

/// Counts what a thread begins, until the pass closes it.
#[derive(Default)]
struct Gate(AtomicUsize);

impl Gate {
    const CLOSED: usize = 1 << (usize::BITS - 1);

    /// Whether another one may begin, which it then counts.
    fn begin(&self) -> bool {
        // One that comes after `CLOSED` counts for nobody.
        self.0.fetch_add(1, Ordering::AcqRel) & Self::CLOSED == 0
    }

    /// Lets no other begin, and gives how many have begun.
    fn close(&self) -> usize {
        self.0.fetch_or(Self::CLOSED, Ordering::AcqRel) & !Self::CLOSED
    }
}

/// How a block gets its absent experts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    /// Those that it uses, once its routes are known.
    Routes,
    /// All of them, asked for long before.
    Ahead,
    /// As `Ahead`, but the pass waits for the routes and counts those that it uses.
    Probed,
}

/// What the thread that prepares the groups has done.
enum Prepared {
    /// The tokens of the group are in this set.
    Tokens(usize),
    /// And so is everything else of its next chunk.
    Chunk,
}

/// What each thread measured.
#[derive(Default)]
struct Measured {
    count: usize,
    time: Duration,
    times: Vec<Times>,
}

/// What a prompt gives beside what it leaves in the session.
enum Rest<'a, 'b> {
    None,
    /// The scores after each row from this one on.
    Scores(usize, &'a mut See<'b>),
    /// The best tokens after the last row.
    Answer,
}

/// The weights with which the streams take the output of a block.
fn after_of(chunk: &Chunk, block: usize) -> &View {
    &chunk.weights[block % 2]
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
        let same = |reader: &Reader| {
            reader.width == options.width
                && (reader.forms, reader.mixes)
                    == (options.forms, [options.mixes, options.at(0).mixes])
                && reader.kernels.products.forms() == options.products
                && reader.kernels.experts.form() == options.expert_form()
        };
        if !self.reader.as_ref().is_some_and(same) {
            self.reader = Some(Reader::new(self, options)?);
        }
        Ok(())
    }

    /// Reads tokens as if each had been a step, without the scores of any. The
    /// session goes on with a step or with another prompt.
    pub fn prompt(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        options: &Options,
    ) -> io::Result<Prompt> {
        self.read_prompt(session, tokens, options, &[], Rest::None)
    }

    /// As `prompt`, and fills `copies` with the state at their positions, which are
    /// ascending, within these tokens and multiples of `Options::copy_step`. The rows of a chunk
    /// keep the bits that they have without copies.
    pub fn prompt_with_copies(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        options: &Options,
        copies: &[Copy],
    ) -> io::Result<Prompt> {
        self.read_prompt(session, tokens, options, copies, Rest::None)
    }

    /// Whether a prompt can end with an answer: whether its last block is one that only
    /// stores, and its forms leave that block's streams as they were.
    pub fn answers(&self, options: &Options) -> bool {
        options.answer
            && !self.settings.registers
            && options
                .forms
                .has(Forms::MIXES | Forms::MIX_ONCE | Forms::ATTENTION_TILES)
            && self.kernels.blocks.len() > NGRAM_BLOCK + 1
            && self
                .kernels
                .blocks
                .last()
                .is_some_and(|block| matches!(block.mixer, Mix::Attention { .. }))
    }

    /// As `prompt_with_copies`, and `Prompt::best` has the best tokens after the last one,
    /// as a step for that token gives them. The last row goes through the last block and
    /// the head alone. `odds`, `scores` and `hidden` then tell of it too. The form of the
    /// kernels is that of a prompt without the last token.
    pub fn prompt_with_answer(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        options: &Options,
        copies: &[Copy],
    ) -> io::Result<Prompt> {
        if !self.answers(options) {
            return Err(invalid(
                "This engine reads the last token of a prompt by a step".into(),
            ));
        }
        self.read_prompt(session, tokens, options, copies, Rest::Answer)
    }

    /// Drops the cached n-gram rows, as a text that was never read finds them. For measurements.
    pub fn forget_rows(&mut self) {
        self.table().forget();
    }

    /// Every later prompt keeps what the mixers of its first `rows` tokens read and give,
    /// for `mixer_rows`. It takes 12 KB for each token and block. For tests.
    pub fn trace_mixers(&mut self, rows: usize) -> io::Result<()> {
        self.kernels.mixers = Some(MixerTrace::new(
            &self.device,
            self.kernels.blocks.len(),
            rows,
        )?);
        Ok(())
    }

    /// The input rows of a block's mixer and its output rows, for the first `rows` tokens of the
    /// last prompt. A block that stops at its keys and values leaves the outputs of an
    /// earlier prompt. Panics without `trace_mixers`.
    pub fn mixer_rows(&self, block: usize, rows: usize) -> [Vec<f32>; 2] {
        let trace = self
            .kernels
            .mixers
            .as_ref()
            .expect("`trace_mixers` comes first");
        assert!(rows <= trace.rows, "The trace has {} rows", trace.rows);
        let first = block * trace.rows * ROW;
        // SAFETY: a prompt waits for its commands.
        unsafe {
            let inputs = trace
                .inputs
                .read::<u16>(first, rows * ROW)
                .into_iter()
                .map(from_bf16)
                .collect();
            [inputs, trace.outputs.read(first, rows * ROW)]
        }
    }

    /// As `prompt`, and shows the scores after each row from `first` on.
    pub fn score_prompt(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        options: &Options,
        first: usize,
        see: &mut See<'_>,
    ) -> io::Result<Prompt> {
        self.read_prompt(session, tokens, options, &[], Rest::Scores(first, see))
    }

    fn read_prompt(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        options: &Options,
        copies: &[Copy],
        rest: Rest<'_, '_>,
    ) -> io::Result<Prompt> {
        let start = Instant::now();
        if session.broken || session.open.is_some() {
            return Err(invalid(
                "An earlier pass of this session failed or has not said which rows it keeps".into(),
            ));
        }
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&token| token as usize >= self.kernels.vocabulary)
        {
            return Err(invalid(
                "A prompt has at least one token, and each is in the vocabulary".into(),
            ));
        }
        let end = session.tokens as usize + tokens.len();
        let mut before = session.tokens as usize;
        for copy in copies {
            if copy.position <= before
                || copy.position > end
                || !copy.position.is_multiple_of(options.copy_step())
            {
                return Err(invalid(format!(
                    "A prompt up to token {end} has no copy at {} after {before}",
                    copy.position
                )));
            }
            before = copy.position;
        }
        self.prepare_prompt(options)?;
        let answers = matches!(rest, Rest::Answer);
        let options = &options.at(if answers {
            (tokens.len() - 1).max(1)
        } else {
            tokens.len()
        });
        self.grown()?;
        self.make_room(session, end as u64)?;
        self.settle(session)?;

        let spans: Vec<_> = chunks(tokens.len(), options.width)
            .into_iter()
            .map(|rows| Span {
                position: session.tokens as usize + rows.start,
                rows,
            })
            .collect();
        let ahead = options
            .rows_early
            .then(|| self.read_rows(session, tokens, options, &spans))
            .transpose()?;
        let count = options.group.min(spans.len());
        let rows = spans
            .iter()
            .map(|span| span.rows.len())
            .max()
            .unwrap_or(0)
            .next_multiple_of(64);
        let slots = self.store.slots();
        let window = self.window_bytes(options, end);
        self.kernels
            .choice
            .set_scoring(Some(if options.forms.has(Forms::SIFTED_BLOCKS) {
                Scoring::Sifted
            } else if options.forms.has(Forms::NEAR_BLOCKS) {
                Scoring::Near
            } else {
                Scoring::Exact
            }));
        self.window_held = false;
        // SAFETY: no command of this engine is running, and the caller has dropped the last window.
        unsafe { self.store.take_back(0) };
        let borrowed = match options.borrow {
            // SAFETY: as above.
            true => unsafe {
                self.borrow(
                    self.needed(options, rows, count, tokens.len(), end),
                    options.inside,
                )
            },
            false => Ok(None),
        };
        let mut begun = Duration::ZERO;
        let read = borrowed.and_then(|memory| {
            session.broken = true;
            begun = start.elapsed();
            self.read_groups(
                session, tokens, options, copies, &spans, ahead, memory, rows, count, rest,
            )
        });
        let ended = start.elapsed();
        self.kernels.choice.set_scoring(None);
        // Also after an error, because its scores can lie in slots that the store gets back.
        self.kernels.choice.release();
        // The caller has the window until the next pass, whose `make_room` takes
        // these slots back. A store without a plan does not wait for that.
        let held = if read.is_ok() { window } else { 0 };
        // SAFETY: every command has ended, and of the memory only the window is left.
        unsafe { self.store.take_back(held) };
        let lent = match (&read, &self.room) {
            _ if self.store.lent() > 0 => 0,
            (Ok(_), Some(_)) if options.borrow => {
                window.div_ceil(CHUNK * EXPERT_BYTES as usize) * CHUNK
            }
            _ => 0,
        };
        let slots = slots.saturating_sub(lent).max(self.store.slots());
        let grown = match options.grow_later {
            true => self.grow_later(slots),
            // SAFETY: `read_groups` waits for its commands, also after an error.
            false => unsafe { self.store.grow(slots) }.map(drop),
        };
        let (mut read, tail) = read?;
        grown?;
        self.prime(session.tokens as usize, &tail, &mut read)?;
        for (position, &token) in (session.tokens..).zip(tokens) {
            session.window = session.window.then(token);
            if let Some(stored) = &mut session.penalties {
                stored.history.add(position, token);
            }
        }
        session.tokens = end as u32;
        session.broken = false;
        (read.tokens, read.chunks, read.total) = (tokens.len(), spans.len(), start.elapsed());
        (read.before, read.after) = (begun, read.total - ended);
        Ok(read)
    }

    /// Starts to read the n-gram rows of a prompt.
    fn read_rows(
        &self,
        session: &Session,
        tokens: &[u32],
        options: &Options,
        spans: &[Span],
    ) -> io::Result<RowsAhead> {
        let readers = if tokens.len() >= READERS_FROM {
            options.row_readers
        } else {
            0
        };
        let chunks = spans.iter().map(|span| span.rows.clone()).collect();
        RowsAhead::start(
            self.rows.clone(),
            tokens.to_vec(),
            session.window,
            chunks,
            readers,
        )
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

    /// The most bytes that `read_groups` takes for a prompt of `tokens` tokens. Its views
    /// in a pool start on pages.
    fn needed(
        &self,
        options: &Options,
        rows: usize,
        count: usize,
        tokens: usize,
        end: usize,
    ) -> usize {
        let chosen = if end > ATTENDED as usize {
            self.kernels.choice.prompt_bytes(end)
        } else {
            0
        };
        // The last page has the addresses of the extents.
        Work::bytes(options, rows, count, self.kernels.embedding_table.staged())
            + self.window_bytes(options, end)
            + self.tail_bytes(options, tokens)
            + chosen
            + POOL_VIEWS * expert_store::PAGE
    }

    /// Takes `needed` bytes or a few more from the store. With `inside` it gives those that
    /// the store can lend. The others go back to the system.
    ///
    /// # Safety
    /// No command uses the store, and nothing the memory that it lent before.
    unsafe fn borrow(&mut self, needed: usize, inside: bool) -> io::Result<Option<View>> {
        let bytes = if inside {
            needed.min(self.store.front())
        } else {
            0
        };
        // SAFETY: the caller's promise.
        let memory = if bytes > 0 {
            Some(unsafe { self.store.lend(bytes)? })
        } else {
            None
        };
        let mut freed = memory.as_ref().map_or(0, View::length);
        while freed < needed {
            // SAFETY: the caller's promise.
            freed += unsafe { self.store.release_chunk()? };
        }
        Ok(memory)
    }

    #[allow(clippy::too_many_arguments)] // One call, apart so that its memory goes back before the store grows.
    fn read_groups(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        options: &Options,
        copies: &[Copy],
        spans: &[Span],
        ahead: Option<RowsAhead>,
        memory: Option<View>,
        rows: usize,
        count: usize,
        rest: Rest<'_, '_>,
    ) -> io::Result<(Prompt, Vec<Vec<u16>>)> {
        let end = session.tokens as usize + tokens.len();
        let begun = Instant::now();
        let device = self.device.clone();
        let pool = memory.map_or_else(|| Pool::of(&device), |memory| Pool::inside(&device, memory));
        let made = |bytes| {
            if bytes == 0 {
                Ok(None)
            } else {
                pool.view(bytes).map(Some)
            }
        };
        // The first bytes, because the store gets the others back before.
        let kept = made(self.window_bytes(options, end))?;
        let work = Work::new(
            &pool,
            options,
            rows,
            count,
            self.kernels.embedding_table.staged(),
        )?;
        // SAFETY: no command of this session is running, and the work is new.
        unsafe {
            let [values, factors] = session.ngram.committed();
            work.ngram_values.write(0, &values);
            work.ngram_factors.write(0, &factors);
        }
        let extents = session.cache.reserve(&self.device, end as u64)?;
        let answers = matches!(rest, Rest::Answer);
        if let (true, Some(stored)) = (answers, &mut session.penalties) {
            let along = stored
                .history
                .along((session.tokens..).zip(tokens.iter().copied()));
            // SAFETY: no command of this session is running.
            unsafe { stored.place(vec![along]) };
        }
        let addresses = extents
            .iter()
            .map(View::address)
            .collect::<io::Result<Vec<_>>>()?;
        let window = options.window.min(end).max(1);
        let prime = options.prime.min(tokens.len());
        let blocks = self.kernels.blocks.len() - 1;
        let tail = made(self.tail_bytes(options, tokens.len()))?;
        let ahead = ahead.map_or_else(|| self.read_rows(session, tokens, options, spans), Ok)?;
        let scored = self.form.scored;
        let Self {
            kernels: own,
            reader,
            store,
            device,
            settings,
            ..
        } = self;
        let reader = reader.as_mut().expect("prepare_prompt makes it");
        if end > ATTENDED as usize {
            // Any rows that end where the prompt does take the most room.
            let rotations = &work.host[0][0].rotations;
            own.choice.prepare_in(
                &pool,
                Seen::Prompt {
                    first: end as u32 - 1,
                    rows: 1,
                    rotations,
                },
            )?;
        }
        // SAFETY: no command of a prompt is running.
        let earlier = unsafe { reader.kernels.attention.joined() };
        let files = store.files();
        let groups: Vec<_> = spans.chunks(count).collect();
        let pass = Pass {
            own,
            scored,
            kernels: &reader.kernels,
            store: RefCell::new(store),
            device,
            settings,
            session,
            claimed: RefCell::default(),
            converted: RefCell::default(),
            waited: RefCell::default(),
            split: RefCell::default(),
            options,
            copies,
            work: &work,
            addresses: device.buffer_of(&addresses)?.whole(),
            extents,
            end,
            kept: kept.as_ref().map(|view| (view, window)),
            tail: tail.as_ref().map(|view| (view, prime)),
        };

        let views = [&kept, &tail]
            .into_iter()
            .flatten()
            .map(View::length)
            .sum::<usize>();
        let mut read = Prompt {
            memory: work.memory + views,
            made: begun.elapsed(),
            ..Prompt::default()
        };
        let (outcome, prepared, loaded) = std::thread::scope(|scope| {
            let (freed, free) = channel();
            let (prepare, preparations) = channel();
            let (ask, jobs) = channel();
            let (done, used) = channel();
            let (arrive, arrivals) = channel();
            let (host, rooms, groups) = (&work.host, &work.rooms, &groups);
            let table_rows = &own.embedding_table;
            let next = move |packed: &mut [u8]| ahead.next(packed);
            let preparing = scope.spawn(move || {
                prepare_groups(
                    next,
                    table_rows,
                    tokens,
                    groups,
                    host,
                    options.width,
                    &free,
                    prepare,
                )
            });
            let files = &files;
            let load = |keys: &[u32], room: &View| {
                // SAFETY: the room has a place for each key, starts on a page, and no command reads it now.
                unsafe { files.read(keys, room.bytes_mut().as_mut_ptr()) }.map(drop)
            };
            let loading = scope.spawn(move || load_experts(load, rooms, &jobs, &used, arrive));
            // This drops the ends of the channels, and then the threads end too.
            let outcome = pass.run(
                groups,
                Links {
                    freed,
                    preparations,
                    ask,
                    done,
                    arrivals,
                },
                rest,
                &mut read,
            );
            (
                outcome,
                preparing.join().expect("the preparation does not panic"),
                loading.join().expect("the reads do not panic"),
            )
        });
        let Pass {
            store, converted, ..
        } = pass;
        let (store, converted) = (store.into_inner(), converted.into_inner());
        read.memory += own.choice.bytes();
        // SAFETY: every command has ended.
        let joined = unsafe { reader.kernels.attention.joined() };
        read.joined =
            std::array::from_fn(|count| joined[count].wrapping_sub(earlier[count]) as usize);
        if prepared.is_ok() && loaded.is_ok() && outcome.is_ok() {
            // SAFETY: every command has ended, and no kernel of a prompt reads the table.
            unsafe { store.publish(&converted) };
            read.primed = converted.len();
        } else {
            store.give_up(converted.len());
        }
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
        if answers {
            // SAFETY: every command has ended.
            unsafe {
                read.best = Selection::read(&own.work.best, settings.keep, 0);
                own.work
                    .mixed
                    .write(0, &work.scratch.exact.read::<f32>(0, ROW));
            }
            self.head_rounded = false;
            self.all_scored = scored == Scored::All || needs_every_score(session, settings);
        }

        session.tape.restart();
        let last = spans.last().expect("a prompt has a chunk").rows.len();
        debug_assert!(last > 0);
        // SAFETY: every command has ended. The last chunk moved its last rows to the front.
        unsafe {
            let rows = [
                work.ngram_values.read(0, REACH * ROW),
                work.ngram_factors.read(0, REACH * FACTORS),
            ];
            session.ngram.restart(&rows);
        }
        // SAFETY: as above.
        let tail = tail.map(|view| unsafe { view.read::<u16>(0, blocks * prime * USED) });
        Ok((
            read,
            tail.map_or(Vec::new(), |all| {
                all.chunks(prime * USED).map(<[u16]>::to_vec).collect()
            }),
        ))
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
    chosen
        .iter()
        .for_each(|&expert| counts[usize::from(expert)] += 1);
    let first = block as u32 * EXPERTS as u32;
    let uses: Vec<_> = (first..)
        .zip(counts)
        .filter(|&(_, rows)| rows > 0)
        .map(|(key, rows)| Use { key, rows })
        .collect();
    (
        Load {
            uses: 0..uses.len(),
            session: 0,
            token,
            rows: chosen.len() / USED,
            block,
            counted: false,
            clock: 0,
        },
        uses,
    )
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
    (
        Duration::from_secs_f64(span.max(0.0)),
        Duration::from_secs_f64(covered),
    )
}

/// The time that each stage adds to the part covered by commands, and its commands.
fn stages(times: &mut [Times]) -> Vec<(&'static str, Duration, usize)> {
    times.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut found: Vec<(&'static str, Duration, usize)> = Vec::new();
    let mut end = f64::NEG_INFINITY;
    for one in times.iter().filter(|one| !one.stage.is_empty()) {
        let place = found
            .iter()
            .position(|(stage, ..)| *stage == one.stage)
            .unwrap_or_else(|| {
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
    next: impl FnMut(&mut [u8]) -> io::Result<(usize, Duration)>,
    table: &Table,
    tokens: &[u32],
    groups: &[&[Span]],
    host: &[Vec<HostRows>],
    width: usize,
    free: &Receiver<Vec<Running>>,
    prepared: Sender<Prepared>,
) -> io::Result<Measured> {
    let mut measured = Measured::default();
    // This drops `prepared`, so after an error the pass ends and sends no more.
    let outcome = fill_sets(
        next,
        table,
        tokens,
        groups,
        host,
        ring(width),
        free,
        prepared,
        &mut measured,
    );
    let ended = finish(free.iter().flatten(), &mut measured.times);
    outcome.and(ended).map(|()| measured)
}

#[allow(clippy::too_many_arguments)] // As above.
fn fill_sets(
    mut next: impl FnMut(&mut [u8]) -> io::Result<(usize, Duration)>,
    table: &Table,
    tokens: &[u32],
    groups: &[&[Span]],
    host: &[Vec<HostRows>],
    ring: usize,
    free: &Receiver<Vec<Running>>,
    prepared: Sender<Prepared>,
    measured: &mut Measured,
) -> io::Result<()> {
    for (index, group) in groups.iter().enumerate() {
        if index >= host.len() {
            let Ok(commands) = free.recv() else {
                return Ok(());
            };
            finish(commands, &mut measured.times)?;
        }
        let set = index % host.len();
        for (span, rows) in group.iter().zip(&host[set]) {
            // SAFETY: the commands that read the set have ended, here and below.
            unsafe {
                table.place(
                    &tokens[span.rows.clone()],
                    &rows.tokens,
                    rows.embedded.as_ref(),
                )?
            };
        }
        if prepared.send(Prepared::Tokens(set)).is_err() {
            return Ok(());
        }
        for (span, rows) in group.iter().zip(&host[set]) {
            let packed = rows.packed.part(0, span.rows.len() * TOKEN_BYTES)?;
            // SAFETY: as above.
            let (count, time) = next(unsafe { packed.bytes_mut() })?;
            (measured.count, measured.time) = (measured.count + count, measured.time + time);
            // A block of four that ends in the chunk rotates by its first position.
            for position in span.position.saturating_sub(3)..span.position + span.rows.len() {
                // SAFETY: as above.
                unsafe {
                    rows.rotations.write(
                        position % ring * ROTATION,
                        &attention::rotation(position as u32),
                    )
                };
            }
            if prepared.send(Prepared::Chunk).is_err() {
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Reads the experts of each job into the next room, once the commands that read
/// that room have ended. Every command that comes through `used` has ended when
/// this returns.
fn load_experts(
    read: impl FnMut(&[u32], &View) -> io::Result<()>,
    rooms: &[View],
    jobs: &Receiver<Job>,
    used: &Receiver<Option<Running>>,
    arrived: Sender<()>,
) -> io::Result<Measured> {
    let mut measured = Measured::default();
    // This drops `arrived`, so after an error the pass ends and sends no more.
    let outcome = fill_rooms(read, rooms, jobs, used, arrived, &mut measured);
    let ended = finish(used.iter().flatten(), &mut measured.times);
    outcome.and(ended).map(|()| measured)
}

fn fill_rooms(
    mut read: impl FnMut(&[u32], &View) -> io::Result<()>,
    rooms: &[View],
    jobs: &Receiver<Job>,
    used: &Receiver<Option<Running>>,
    arrived: Sender<()>,
    measured: &mut Measured,
) -> io::Result<()> {
    let mut timed = |keys: &[u32], place: &View, measured: &mut Measured| {
        let start = Instant::now();
        read(keys, place)?;
        measured.time += start.elapsed();
        measured.count += keys.len();
        io::Result::Ok(())
    };
    // The rooms filled so far, whether the next one is free, and whether the block is passed over.
    let (mut index, mut free, mut closed) = (0, false, false);
    for job in jobs {
        if !free && index >= rooms.len() {
            let Ok(command) = used.recv() else {
                return Ok(());
            };
            finish(command, &mut measured.times)?;
        }
        free = true;
        if let Job::Ahead(_, first, gate) = &job {
            if *first {
                closed = !gate.begin();
            }
            if closed {
                continue;
            }
        }
        let room = &rooms[index % rooms.len()];
        (index, free) = (index + 1, false);
        match job {
            Job::Needed(keys) | Job::Ahead(keys, ..) => {
                timed(&keys, room, measured)?;
                if arrived.send(()).is_err() {
                    break;
                }
            }
            Job::Guesses(guesses) => {
                // One at a time, because the pass can close them at any moment and then
                // waits for the one that is being read.
                for (place, key) in guesses.keys.iter().enumerate() {
                    if !guesses.gate.begin() {
                        break;
                    }
                    timed(
                        &[*key],
                        &room.part(place * STAGE_BYTES, STAGE_BYTES)?,
                        measured,
                    )?;
                    // Nobody listens once the pass has closed them and needs no more.
                    let _ = guesses.landed.send(());
                }
            }
        }
    }
    Ok(())
}

/// Absent experts that a block may use, read one after another until its routes are known.
struct Guesses {
    /// The likeliest first. Each has the place of its number.
    keys: Vec<u32>,
    /// Counts the reads.
    gate: Arc<Gate>,
    landed: Sender<()>,
}

/// The pass's end of [`Guesses`].
struct Guessed {
    keys: Vec<u32>,
    room: usize,
    gate: Arc<Gate>,
    landed: Receiver<()>,
}

impl Guessed {
    /// The first `count` experts, once they are in the room.
    fn wait(mut self, count: usize, waiting: &mut Duration) -> io::Result<Vec<u32>> {
        for _ in 0..count {
            wait_for(&self.landed, waiting)?;
        }
        self.keys.truncate(count);
        Ok(self.keys)
    }
}

/// The pass's ends of the channels.
struct Links {
    freed: Sender<Vec<Running>>,
    preparations: Receiver<Prepared>,
    ask: Sender<Job>,
    /// The command that reads each room, in their order, or none if no row needs its experts.
    done: Sender<Option<Running>>,
    arrivals: Receiver<()>,
}

/// Waits for another thread, and counts the time.
fn wait_for<T>(channel: &Receiver<T>, waiting: &mut Duration) -> io::Result<T> {
    let start = Instant::now();
    let found = channel
        .recv()
        .map_err(|_| io::Error::other("A thread of the prompt ended early"));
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
    /// `Form::scored`, for the answer.
    scored: Scored,
    options: &'a Options,
    copies: &'a [Copy],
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
        &self,
        groups: &[&[Span]],
        links: Links,
        mut rest: Rest<'_, '_>,
        read: &mut Prompt,
    ) -> io::Result<Vec<Times>> {
        let mut commands = Vec::new();
        let encoded = groups.iter().enumerate().try_for_each(|(index, group)| {
            // The device keeps few commands, and those that ended hold memory.
            self.group(
                group,
                index,
                index + 1 == groups.len(),
                &links,
                &mut rest,
                &mut commands,
                read,
            )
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
        &self,
        group: &[Span],
        index: usize,
        last: bool,
        links: &Links,
        rest: &mut Rest<'_, '_>,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<()> {
        let Prepared::Tokens(set) = wait_for(&links.preparations, &mut read.waiting)? else {
            unreachable!("the tokens of a group come first")
        };
        let host = &self.work.host[set];
        let blocks = self.own.blocks.len();
        // The rows after the last mixer serve only the scores.
        let scored = matches!(rest, Rest::Scores(from, _) if group.last().is_some_and(|span| *from < span.rows.end));
        let routed_blocks = if scored { blocks } else { blocks - 1 };
        let all = self.section(group, host, 0..group.len())?;
        let mut ahead = all.rows() >= self.options.ahead_from;
        // The first chunks of a prompt go on alone, while the n-gram rows of the others
        // arrive. A later group has its rows long before it starts.
        let lead = if index == 0 && ahead && group.len() > 1 {
            self.options.lead.min(routed_blocks - 1)
        } else {
            0
        };
        let middle = group.len() / 2;
        let halves = if lead > 0 {
            vec![0..middle, middle..group.len()]
        } else {
            Vec::new()
        };
        let halves = halves
            .into_iter()
            .map(|half| self.section(group, host, half))
            .collect::<io::Result<Vec<_>>>()?;
        // The blocks in the order in which they run, each with the rows that take it.
        let steps: Vec<_> = std::iter::once((0, &all))
            .chain(
                halves
                    .iter()
                    .flat_map(|half| (1..=lead).map(move |block| (block, half))),
            )
            .chain((1 + lead..blocks).map(|block| (block, &all)))
            .collect();
        // The experts of a run of blocks are asked for at once. With `rows_first` a run
        // starts where the pass waits for n-gram rows, and not only at the start.
        let runs = steps.chunk_by(|_, (block, _)| {
            !(index == 0 && self.options.rows_first && *block == NGRAM_BLOCK)
        });
        let asks = ahead;
        read.ahead += if asks { routed_blocks } else { 0 };
        // A pass that reads ahead stops that once its first blocks show that waiting for the
        // routes takes less. The blocks after them pass the gate, so the last run has to have
        // asked by then.
        let probed = self.options.probe.blocks;
        let asked = !self.options.rows_first || probed > NGRAM_BLOCK;
        let mut open = (asks
            && asked
            && index == 0
            && last
            && lead == 0
            && self.options.guess.most > 0
            && (1..routed_blocks).contains(&probed))
        .then(Arc::<Gate>::default);
        // The absent experts that the blocks have used.
        let mut lacked = 0;
        let mut routes_from = usize::MAX;
        let mut guessed = None;
        for run in runs {
            let ask = |open: &Option<Arc<Gate>>| {
                run.iter()
                    .filter(|(block, _)| asks && *block < routed_blocks)
                    .for_each(|(block, _)| {
                        self.ask_ahead(
                            *block,
                            open.as_ref().filter(|_| *block >= probed),
                            &links.ask,
                        )
                    })
            };
            let waits = run[0].0 == NGRAM_BLOCK;
            if !waits {
                ask(&open);
            }
            for (step, &(block, section)) in run.iter().enumerate() {
                let ends = section.spans.last().map(|span| span.rows.end)
                    == group.last().map(|span| span.rows.end);
                let next = !ahead
                    && block + 1 < routed_blocks
                    && self.options.guess.pays(block, lacked)
                    && self.keeps_outputs(section);
                let first = self.mixers(
                    block,
                    section,
                    block < routed_blocks,
                    next,
                    links,
                    commands,
                    read,
                )?;
                if waits && step == 0 {
                    ask(&open);
                }
                let way = if !ahead {
                    Way::Routes
                } else if open.is_some() {
                    Way::Probed
                } else {
                    Way::Ahead
                };
                lacked += self.routed(
                    block,
                    section,
                    block < routed_blocks,
                    way,
                    last && ends,
                    first,
                    guessed.take(),
                    links,
                    commands,
                    read,
                )?;
                let left = block + 1..routed_blocks;
                if (!ahead || open.is_some()) && block + 1 == probed && !left.is_empty() {
                    let absent: Vec<usize> = left
                        .clone()
                        .map(|block| self.absent(block, None).iter().map(Vec::len).sum())
                        .collect();
                    let sum = absent.iter().sum();
                    read.probed = [sum, lacked];
                    let gain = self.options.probe.gain(
                        section.rows(),
                        left.len(),
                        sum,
                        lacked,
                        self.options.guess.most,
                    );
                    match open.take() {
                        // Those that the thread has begun come from the rooms as they are.
                        Some(gate) if gain < -(self.options.probe.turn as isize) => {
                            let begun = gate.close();
                            let asked = left
                                .clone()
                                .zip(&absent)
                                .filter(|(_, absent)| **absent > 0)
                                .map(|(block, _)| block);
                            routes_from = asked.take(begun).last().unwrap_or(block) + 1;
                            read.ahead -= routed_blocks - routes_from;
                        }
                        Some(_) => {}
                        None if gain > 0 => {
                            ahead = true;
                            read.ahead += left.len();
                            left.for_each(|block| self.ask_ahead(block, None, &links.ask));
                        }
                        None => {}
                    }
                }
                ahead &= block + 1 < routes_from;
                let pays = !ahead
                    && block + 1 < routed_blocks
                    && self.options.guess.pays(block + 1, lacked)
                    && self.keeps_outputs(section);
                // The routes of this block have ended, and those of the next router with them.
                guessed = if pays && next {
                    self.guess(&self.next_choice(block + 1, section), links, read)
                } else {
                    None
                };
            }
        }
        if last && matches!(rest, Rest::Answer) {
            self.answer(group, host, links, commands, read)?;
        }
        if let (true, Rest::Scores(from, see)) = (scored, rest) {
            let first = commands.len();
            for (span, chunk) in group.iter().zip(&self.work.chunks) {
                self.scores(span, chunk, *from, *see)?;
            }
            let _ = links.freed.send(commands.split_off(first));
        }
        Ok(())
    }

    /// Runs the last block for the last row, after it has stored the keys and values of all of
    /// them, and then the head. The memory of the last chunk still has what the row needs.
    fn answer(
        &self,
        group: &[Span],
        host: &[HostRows],
        links: &Links,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<()> {
        let index = group.len() - 1;
        let (span, host, block) = (&group[index], &host[index], self.own.blocks.len() - 1);
        let (rows, scratch, own) = (span.rows.len(), &self.work.scratch, &self.own.blocks[block]);
        let last = rows - 1;
        // A product reads whole tiles of its rows, so the experts read theirs from the front of
        // the chunk, and the products here start at a tile.
        let one = || {
            Ok::<_, io::Error>(Chunk {
                input: self.work.chunks[index].input.clone(),
                ..self.work.chunks[index].part(last, 1)?
            })
        };
        let (chunk, tile) = (one()?, last / ROOM_ROWS * ROOM_ROWS);
        let Mix::Attention {
            index: place,
            index_queries,
            norms,
            index_query_norm,
            output,
            ..
        } = &own.mixer
        else {
            unreachable!("`Engine::answers` has looked")
        };
        let of = |view: &View, from: usize, rows: usize, bytes: usize| {
            view.part(from * bytes, rows * bytes)
        };

        let mut command = self.device.command()?;
        if span.position + rows > ATTENDED as usize {
            // Those of the rows that share its list too.
            let from =
                self.kernels.attention.with_last(span.position, rows) / ROOM_ROWS * ROOM_ROWS;
            let to = of(
                &scratch.index_queries,
                from,
                rows - from,
                INDEX_QUERY_WIDTH * FLOAT,
            )?;
            self.product(
                &mut command,
                index_queries.into(),
                &of(&scratch.mixed, from, self.work.rows - from, ROW * ROUNDED)?,
                &to,
                rows - from,
            );
            command.barrier();
        }
        self.kernels.attention.attend_last(
            &mut command,
            &prompt_attention::Chunk {
                cache: &self.session.cache,
                choice: &self.own.choice,
                extents: &self.extents,
                addresses: &self.addresses,
                rotations: &host.rotations,
                memory: scratch.attention(),
                block: *place,
                position: span.position,
                rows,
                norms,
                index_query_norm,
            },
            &|command, stage| self.ends(command, stage),
        )?;
        let to = of(&scratch.added, tile, rows - tile, ROW * FLOAT)?;
        self.product(
            &mut command,
            output.into(),
            &of(
                &scratch.attended,
                tile,
                self.work.rows - tile,
                OUTPUT_WIDTH * ROUNDED,
            )?,
            &to,
            rows - tile,
        );
        let added = of(&scratch.added, last, 1, ROW * FLOAT)?;
        command.barrier();
        // As in `mixer`, where the first mix has stored no streams.
        let weights = of(&scratch.weights, last, 1, WEIGHTS)?;
        let [before, after] = [block + 1, block].map(|block| after_of(&chunk, block));
        self.mix(
            &mut command,
            &own.expert_mix,
            &chunk,
            &MixRows {
                waiting: &[(&chunk.output, before), (&added, &weights)],
                stores: true,
                weights: after,
                mixed: &chunk.input,
                keeps: true,
                exact: true,
            },
            1,
        )?;
        self.route(&mut command, block, &own.experts, &chunk, 1)?;
        let whole = self.work.whole.is_some();
        if whole {
            command.barrier();
            self.kernels.experts.encode_sort(
                &mut command,
                &chunk.chosen,
                &chunk.firsts,
                &chunk.routes,
                1,
            );
        }
        command.name("answer");
        let first = commands.len();
        commands.push(command.commit());

        let spans = [Span {
            rows: span.rows.end - 1..span.rows.end,
            position: span.position + last,
        }];
        let whole = if whole { Some(one()?) } else { None };
        let chunks = [chunk];
        let section = Section {
            spans: &spans,
            chunks: &chunks,
            host: std::slice::from_ref(host),
            whole,
        };
        self.routed(
            block,
            &section,
            true,
            Way::Routes,
            false,
            first,
            None,
            links,
            commands,
            read,
        )?;

        let mut command = self.device.command()?;
        let [chunk] = &chunks;
        self.mix(
            &mut command,
            &self.own.output_mix,
            chunk,
            &MixRows {
                waiting: &[(&chunk.output, after_of(chunk, block))],
                stores: true,
                weights: &scratch.weights,
                mixed: &scratch.mixed,
                keeps: true,
                exact: true,
            },
            1,
        )?;
        let hidden = Rows {
            view: &scratch.exact,
            stride: ROW,
        };
        self.own.encode_head(
            &mut command,
            hidden,
            false,
            self.session,
            self.settings,
            self.scored,
            1,
        );
        command.name("answer");
        commands.push(command.commit());
        Ok(())
    }

    /// Some of the chunks of a group.
    fn section<'b>(
        &'b self,
        group: &'b [Span],
        host: &'b [HostRows],
        chunks: Range<usize>,
    ) -> io::Result<Section<'b>> {
        let rows = chunks.len() * self.work.rows;
        let whole = self
            .work
            .whole
            .as_ref()
            .map(|whole| whole.part(chunks.start * self.work.rows, rows))
            .transpose()?;
        Ok(Section {
            spans: &group[chunks.clone()],
            chunks: &self.work.chunks[chunks.clone()],
            host: &host[chunks],
            whole,
        })
    }

    /// Runs everything of a block before its routed experts, over a section. Gives the
    /// number of the first command that still runs.
    #[allow(clippy::too_many_arguments)] // Those of `routed`.
    fn mixers(
        &self,
        block: usize,
        section: &Section<'_>,
        routes: bool,
        next: bool,
        links: &Links,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<usize> {
        let mut first = commands.len();
        for (index, span) in section.spans.iter().enumerate() {
            if block == NGRAM_BLOCK {
                let start = Instant::now();
                wait_for(&links.preparations, &mut read.waiting)?;
                read.rows_waiting += start.elapsed();
            }
            let mut command = self.device.command()?;
            self.mixer(
                &mut command,
                block,
                span,
                &section.chunks[index],
                &section.host[index],
                routes,
                next,
            )?;
            commands.push(command.commit());
            if self.options.checks && routes {
                commands.extend(self.split.take());
                finish(commands.drain(..), &mut self.waited.borrow_mut())?;
                first = commands.len();
                // SAFETY: every command that writes these has ended.
                let chosen = unsafe {
                    section.chunks[index]
                        .chosen
                        .read::<u16>(0, span.rows.len() * USED)
                };
                read.chosen
                    .resize(read.chosen.len().max(block + 1), Vec::new());
                read.chosen[block].extend(chosen.into_iter().map(u32::from));
                if index > 0 {
                    continue;
                }
                let (count, router) = (
                    CHECKED.min(span.rows.len()),
                    &self.own.blocks[block].experts.router,
                );
                // SAFETY: every command that writes these has ended.
                read.strays += unsafe {
                    strays(
                        &router.read(0, router.length() / FLOAT),
                        &self.work.scratch.exact.read(0, count * ROW),
                        &section.chunks[0].chosen.read(0, count * USED),
                    )
                };
                read.checked += count;
            }
        }
        if let (true, Some(whole)) = (routes, &section.whole) {
            let mut command = self.device.command()?;
            self.kernels.experts.encode_sort(
                &mut command,
                &whole.chosen,
                &whole.firsts,
                &whole.routes,
                section.rows(),
            );
            command.name("sort by expert");
            commands.push(command.commit());
        }
        Ok(first)
    }

    /// The experts that the next router chose, the ones of the most rows first. The command
    /// that writes them has ended.
    fn next_choice(&self, block: usize, section: &Section<'_>) -> Vec<u32> {
        let mut rows = [0; EXPERTS as usize];
        for (chunk, span) in section.chunks.iter().zip(section.spans) {
            // SAFETY: the caller's promise.
            let chosen = unsafe { chunk.next.read::<u16>(0, span.rows.len() * USED) };
            chosen
                .into_iter()
                .for_each(|expert| rows[usize::from(expert)] += 1);
        }
        let mut chosen: Vec<_> = (0..EXPERTS as usize)
            .filter(|&expert| rows[expert] > 0)
            .collect();
        chosen.sort_by_key(|&expert| (std::cmp::Reverse(rows[expert]), expert));
        chosen
            .into_iter()
            .map(|expert| (block * EXPERTS as usize + expert) as u32)
            .collect()
    }

    /// Asks for the first absent ones of `keys`, experts of the next block, while the blocks
    /// before it run. The reads that those need go first, because they were asked for before.
    fn guess(&self, keys: &[u32], links: &Links, read: &mut Prompt) -> Option<Guessed> {
        let store = self.store.borrow();
        let keys: Vec<_> = keys
            .iter()
            .copied()
            .filter(|&key| store.slot_of(key).is_none())
            .take(self.options.guess.most.min(self.options.room))
            .collect();
        if keys.is_empty() {
            return None;
        }
        let room = read.reads % self.work.rooms.len();
        read.reads += 1;
        let gate = Arc::new(Gate::default());
        let (land, landed) = channel();
        // If the thread is gone, the arrival that never comes tells it.
        let _ = links.ask.send(Job::Guesses(Guesses {
            keys: keys.clone(),
            gate: gate.clone(),
            landed: land,
        }));
        Some(Guessed {
            keys,
            room,
            gate,
            landed,
        })
    }

    /// Runs the routed experts of a block after `mixers`, whose commands start at `first`.
    /// Gives the number of absent ones that it asked for by their routes.
    #[allow(clippy::too_many_arguments)] // Those of `group`.
    fn routed(
        &self,
        block: usize,
        section: &Section<'_>,
        routes: bool,
        way: Way,
        last: bool,
        first: usize,
        guessed: Option<Guessed>,
        links: &Links,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<usize> {
        // Only `experts_apart` runs the experts of a guess.
        assert!(
            guessed.is_none() || routes && way == Way::Routes && self.keeps_outputs(section),
            "no pass would run the guessed experts of block {block}"
        );
        let blocks = self.own.blocks.len();
        if !routes {
            // The last commands that read this set.
            let _ = links.freed.send(commands.split_off(first));
            return Ok(0);
        }
        let claims = last && self.options.hand_over && self.tail.is_some() && block + 1 < blocks;
        if way != Way::Routes {
            let mut lacked = 0;
            if claims || way == Way::Probed {
                let start = Instant::now();
                finish(commands.split_off(first), &mut self.waited.borrow_mut())?;
                read.waiting += start.elapsed();
            }
            if way == Way::Probed {
                lacked = self
                    .absent(block, Some(&self.used(section)))
                    .iter()
                    .map(Vec::len)
                    .sum();
            }
            if claims {
                self.claim(block);
            }
            self.experts(block, section, None, links, commands, read)?;
            Ok(lacked)
        } else {
            let start = Instant::now();
            let routed = commands.split_off(first);
            // The residents run while the host waits for the routes and reads. The
            // outputs of every expert then need memory until the last one is there.
            let together = self.keeps_outputs(section);
            if together {
                self.part(block, section, 0..EXPERTS as usize, None, false, commands)?;
            }
            // All of them end, also when one fails.
            finish(routed, &mut self.waited.borrow_mut())?;
            let mut used = self.used(section);
            read.waiting += start.elapsed();
            let mut hidden = 0;
            // No other guess is read after this, so the experts that the block needs are next.
            let guessed = guessed.map(|guessed| {
                let begun = guessed.gate.close();
                read.guesses += begun;
                let needed = guessed.keys[..begun]
                    .iter()
                    .map(|&key| std::mem::take(&mut used[key as usize % EXPERTS as usize]));
                // Up to the last one that a row uses.
                let mut count = 0;
                for (index, _) in needed.enumerate().filter(|(_, needed)| *needed) {
                    (count, hidden) = (index + 1, hidden + 1);
                }
                (guessed, count)
            });
            read.guessed += hidden;
            let lacked = self.ask(block, &used, &links.ask) + hidden;
            if claims {
                self.claim(block);
            }
            if together {
                self.experts_apart(block, section, &used, guessed, links, commands, read)?;
            } else {
                self.experts(block, section, Some(&used), links, commands, read)?;
            }
            Ok(lacked)
        }
    }

    /// Gives slots to the absent experts that the last rows of the prompt use in this
    /// block, once the commands that choose them have ended. The blocks before it have
    /// run for every row, so only their experts leave, but for those that this pass brings.
    fn claim(&self, block: usize) {
        let (tail, held) = self.tail.expect("the caller has looked");
        // SAFETY: the commands that write the part of this block have ended.
        let chosen = unsafe { tail.read::<u16>(block * held * USED, held * USED) };
        let (load, uses) = tail_load(self.end - held, block, &chosen);
        let first = block as u32 * EXPERTS as u32;
        let converted = self.converted.borrow();
        let may_leave = |key| key < first && converted.iter().all(|one| one.key != key);
        // SAFETY: a prompt reads no table. The commands that write the slots start after
        // those of the blocks before, whose rows they need.
        let change = unsafe {
            self.store
                .borrow_mut()
                .begin_among(&load, &uses, &may_leave)
        };
        self.claimed.replace(change.reads);
    }

    /// The experts that the rows of a block chose. The commands that write the routes have ended.
    fn used(&self, section: &Section<'_>) -> [bool; EXPERTS as usize] {
        let mut used = [false; EXPERTS as usize];
        for (chunk, span) in section.chunks.iter().zip(section.spans) {
            // SAFETY: as above.
            let chosen = unsafe { chunk.chosen.read::<u16>(0, span.rows.len() * USED) };
            chosen
                .into_iter()
                .for_each(|expert| used[usize::from(expert)] = true);
        }
        used
    }

    /// The absent experts of a block, a room after another. `used` leaves out the others.
    fn absent(&self, block: usize, used: Option<&[bool; EXPERTS as usize]>) -> Vec<Vec<u32>> {
        let first = block as u32 * EXPERTS as u32;
        let store = self.store.borrow();
        let absent: Vec<_> = (0..EXPERTS as u32)
            .filter(|&expert| {
                used.is_none_or(|used| used[expert as usize])
                    && store.slot_of(first + expert).is_none()
            })
            .map(|expert| first + expert)
            .collect();
        // Fewer of them wait for each other where a pass turns from one way to the other too.
        let room = if used.is_some() && self.options.guess.most > 0 {
            self.options.few.room.min(self.options.room)
        } else {
            self.options.room
        };
        absent.chunks(room).map(<[u32]>::to_vec).collect()
    }

    /// Asks for all the absent experts of a block, through a gate or not.
    fn ask_ahead(&self, block: usize, gate: Option<&Arc<Gate>>, jobs: &Sender<Job>) {
        for (index, keys) in self.absent(block, None).into_iter().enumerate() {
            // As in `ask`.
            let _ = jobs.send(match gate {
                Some(gate) => Job::Ahead(keys, index == 0, gate.clone()),
                None => Job::Needed(keys),
            });
        }
    }

    /// Asks for the absent experts that a block uses, and gives their number.
    fn ask(&self, block: usize, used: &[bool; EXPERTS as usize], jobs: &Sender<Job>) -> usize {
        self.absent(block, Some(used))
            .into_iter()
            .map(|keys| {
                let count = keys.len();
                // If the thread is gone, the arrival that never comes tells it.
                let _ = jobs.send(Job::Needed(keys));
                count
            })
            .sum()
    }

    /// Runs the experts of a block in the order of their numbers, up to the last one
    /// of each room as it arrives. `used` leaves out absent ones that no row uses.
    fn experts(
        &self,
        block: usize,
        section: &Section<'_>,
        used: Option<&[bool; EXPERTS as usize]>,
        links: &Links,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<()> {
        // The experts before this one have run.
        let mut next = 0;
        let absent = self.absent(block, used);
        // Without a room the block runs in one part, whose command has the sum.
        let each = absent.is_empty()
            || !self.options.forms.has(Forms::ONE_SUM)
            || !self.keeps_outputs(section);
        for keys in &absent {
            let number = |key: &u32| *key as usize % EXPERTS as usize;
            let [first, last] =
                [keys.first(), keys.last()].map(|key| number(key.expect("a room has an expert")));
            let arrived = match links.arrivals.try_recv() {
                Ok(()) => true,
                Err(TryRecvError::Empty) => false,
                Err(TryRecvError::Disconnected) => {
                    return Err(io::Error::other("The reads of the experts ended early"))
                }
            };
            if !arrived {
                if next < first {
                    self.part(block, section, next..first, None, each, commands)?;
                    next = first;
                }
                wait_for(&links.arrivals, &mut read.waiting)?;
            }
            self.room(
                block,
                section,
                next..last + 1,
                keys,
                each,
                links,
                commands,
                read,
            )?;
            next = last + 1;
        }
        if next < EXPERTS as usize {
            self.part(block, section, next..EXPERTS as usize, None, each, commands)?;
        }
        if !each {
            self.sum(section, commands)?;
        }
        Ok(())
    }

    /// Whether the outputs of all the experts of a block have memory until the last one is there.
    fn keeps_outputs(&self, section: &Section<'_>) -> bool {
        section.whole.is_some() || section.rows() <= self.work.rows
    }

    /// Adds all the experts of a block. Every part has written its outputs.
    fn sum(&self, section: &Section<'_>, commands: &mut Vec<Running>) -> io::Result<()> {
        // The sum asks only whether an expert is in the part.
        let all = Part::new(true, &[Some(0); EXPERTS as usize], &[]);
        let mut command = self.device.command()?;
        for (chunk, rows, outputs) in self.outputs(section, false)? {
            self.kernels.experts.encode_sum(
                &mut command,
                &all,
                &self.expert_operands(chunk, &outputs, rows),
            );
            command.name("experts sum");
        }
        commands.push(command.commit());
        Ok(())
    }

    /// Runs the guesses and the rooms of a block after the experts of the store, and then adds all.
    #[allow(clippy::too_many_arguments)] // Those of `experts`, and the guesses.
    fn experts_apart(
        &self,
        block: usize,
        section: &Section<'_>,
        used: &[bool; EXPERTS as usize],
        guessed: Option<(Guessed, usize)>,
        links: &Links,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<()> {
        if let Some((guessed, count)) = guessed {
            let mut command = None;
            if count > 0 {
                let room = &self.work.rooms[guessed.room];
                let keys = guessed.wait(count, &mut read.waiting)?;
                self.note(section, &keys, read);
                self.part(block, section, 0..0, Some((room, &keys)), false, commands)?;
                command = commands.pop();
            }
            let _ = links.done.send(command);
        }
        for keys in &self.absent(block, Some(used)) {
            wait_for(&links.arrivals, &mut read.waiting)?;
            self.room(block, section, 0..0, keys, false, links, commands, read)?;
        }
        self.sum(section, commands)
    }

    /// With `Options::checks`, keeps which rows take experts from a room.
    fn note(&self, section: &Section<'_>, keys: &[u32], read: &mut Prompt) {
        if let (true, Some(first), Some(last)) = (
            self.options.checks,
            section.spans.first(),
            section.spans.last(),
        ) {
            read.roomed.extend(
                keys.iter()
                    .map(|&key| (first.rows.start..last.rows.end, key)),
            );
        }
    }

    /// Runs the next room. Its command goes to the thread that fills the room again.
    #[allow(clippy::too_many_arguments)] // Those of `part`, and both ends of the channels.
    fn room(
        &self,
        block: usize,
        section: &Section<'_>,
        stored: Range<usize>,
        keys: &[u32],
        sums: bool,
        links: &Links,
        commands: &mut Vec<Running>,
        read: &mut Prompt,
    ) -> io::Result<()> {
        let room = read.reads % self.work.rooms.len();
        read.reads += 1;
        self.note(section, keys, read);
        self.part(
            block,
            section,
            stored,
            Some((&self.work.rooms[room], keys)),
            sums,
            commands,
        )?;
        let _ = links
            .done
            .send(Some(commands.pop().expect("the part is the last command")));
        Ok(())
    }

    /// The rows whose experts run at once, those of a chunk or of the whole group, and
    /// the memory for the outputs of their experts. The chunks share it if each adds its
    /// experts before the next one starts.
    fn outputs<'b>(
        &self,
        section: &'b Section<'_>,
        shared: bool,
    ) -> io::Result<Vec<(&'b Chunk, usize, View)>> {
        let own = section.spans.iter().map(|span| span.rows.len());
        let sets: Vec<_> = match &section.whole {
            Some(whole) => vec![(whole, own.sum())],
            None => section.chunks.iter().zip(own).collect(),
        };
        let bytes = USED * ROW * self.options.expert_form().output_bytes();
        let mut first = 0;
        sets.into_iter()
            .map(|(chunk, rows)| {
                let view = self
                    .work
                    .scratch
                    .outputs
                    .part(first * bytes, rows * bytes)?;
                first += if shared { 0 } else { rows };
                Ok((chunk, rows, view))
            })
            .collect()
    }

    fn expert_operands<'b>(
        &'b self,
        chunk: &'b Chunk,
        outputs: &'b View,
        rows: usize,
    ) -> ExpertOperands<'b> {
        ExpertOperands {
            rows,
            input: &chunk.input,
            chosen: &chunk.chosen,
            weights: &chunk.routed,
            firsts: &chunk.firsts,
            routes: &chunk.routes,
            work: &chunk.work,
            hidden: &self.work.scratch.hidden,
            outputs,
            output: &chunk.output,
        }
    }

    /// Commits the experts of the store with the numbers `stored`, those of a room,
    /// or both, for every chunk. With `sums` it adds them, and no expert with a
    /// smaller number may be left.
    fn part(
        &self,
        block: usize,
        section: &Section<'_>,
        stored: Range<usize>,
        room: Option<(&View, &[u32])>,
        sums: bool,
        commands: &mut Vec<Running>,
    ) -> io::Result<()> {
        let first = block as u32 * EXPERTS as u32;
        let store = self.store.borrow();
        let slots = std::array::from_fn(|expert| {
            stored
                .contains(&expert)
                .then(|| store.slot_of(first + expert as u32))
                .flatten()
        });
        let placed: Vec<_> = room
            .iter()
            .flat_map(|(_, keys)| *keys)
            .map(|&key| ((key - first) as usize, store.place(key)))
            .collect();
        let part = Part::new(stored.start == 0, &slots, &placed);
        let chunks = store.chunks();
        let mut command = self.device.command()?;
        let outputs = self.outputs(section, sums)?;
        let from = room.map(|(from, _)| from);
        for (index, (chunk, rows, outputs)) in outputs.into_iter().enumerate() {
            if index > 0 {
                command.barrier();
            }
            let operands = self.expert_operands(chunk, &outputs, rows);
            for (stage, name) in [
                (Stage::Tiles, None),
                (Stage::Inputs, Some("experts in")),
                (Stage::Outputs, Some("experts out")),
            ] {
                self.kernels.experts.encode_stage(
                    &mut command,
                    stage,
                    &part,
                    &chunks,
                    from,
                    &operands,
                )?;
                if stage != Stage::Outputs || sums {
                    command.barrier();
                }
                name.map_or(Ok(()), |name| self.ends(&mut command, name))?;
            }
            if sums {
                self.kernels
                    .experts
                    .encode_sum(&mut command, &part, &operands);
            }
            command.name("experts sum");
        }
        // They can run beside the passes, which only read the room and no slot that these write.
        for (staged, place, key) in room.iter().flat_map(|(from, keys)| {
            keys.iter()
                .enumerate()
                .map(move |(place, key)| (from, place, key))
        }) {
            if let Some(expert) = self.claimed.borrow().iter().find(|one| one.key == *key) {
                store.encode_from(
                    &mut command,
                    *expert,
                    &staged.part(place * STAGE_BYTES, STAGE_BYTES)?,
                )?;
                self.converted.borrow_mut().push(*expert);
            }
        }
        commands.push(command.commit());
        Ok(())
    }

    /// Everything of a block before its routed experts, for one chunk.
    #[allow(clippy::too_many_arguments)] // Those of `mixers`.
    fn mixer(
        &self,
        command: &mut Command,
        block: usize,
        span: &Span,
        chunk: &Chunk,
        host: &HostRows,
        routes: bool,
        next: bool,
    ) -> io::Result<()> {
        let rows = span.rows.len();
        let own = &self.own.blocks[block];
        let scratch = &self.work.scratch;
        // The output of the block before waits in the chunk.
        let mut waiting = block > 0;
        let [before, after] = [block + 1, block].map(|block| &chunk.weights[block % 2]);
        if block == 0 {
            self.own.embedding.encode(
                command,
                self.own.embedding_table.matrix(host.embedded.as_ref()),
                &host.tokens,
                &chunk.streams,
                rows,
            );
            command.barrier();
            self.ends(command, "embedding")?;
        }
        if block == NGRAM_BLOCK {
            self.norm(command, None, chunk, &[(&chunk.output, before)], true, rows);
            command.barrier();
            waiting = false;
            self.ngram(command, chunk, host, span)?;
            self.ends(command, "n-gram")?;
        }

        let capture = self
            .settings
            .captures
            .iter()
            .position(|&before| before + 1 == block);
        // The second mix of the block can add both outputs, unless there is none.
        let once = self.options.forms.has(Forms::MIXES | Forms::MIX_ONCE);
        let outputs = [(&chunk.output, before), (&scratch.added, &scratch.weights)];
        let own_rows = MixRows {
            waiting: &outputs[..usize::from(waiting)],
            stores: !once,
            weights: &scratch.weights,
            mixed: &scratch.mixed,
            keeps: capture.is_some(),
            exact: false,
        };
        self.mix(command, &own.mixer_mix, chunk, &own_rows, rows)?;
        if let Some(capture) = capture {
            self.capture(command, capture, span);
        }
        if let Some(trace) = &self.own.mixers {
            trace.encode(command, &scratch.mixed, &trace.inputs, block, span, ROUNDED)?;
        }
        match &own.mixer {
            Mix::Recurrent {
                index,
                projection,
                gates,
                weights,
                output,
            } => {
                let stored = projected_in(self.options.forms);
                self.kernels.products.encode(
                    command,
                    projection.into(),
                    &scratch.mixed,
                    &scratch.projected,
                    stored,
                    rows,
                );
                self.product(
                    command,
                    gates.into(),
                    &scratch.mixed,
                    &scratch.state_gates,
                    rows,
                );
                command.barrier();
                self.ends(command, "recurrent products")?;
                self.recurrent(command, *index, weights, span)?;
                self.product(
                    command,
                    output.into(),
                    &scratch.state_output,
                    &scratch.added,
                    rows,
                );
                self.ends(command, "recurrent products")?;
            }
            Mix::Attention {
                index,
                queries,
                keys,
                values,
                index_keys,
                index_queries,
                norms,
                index_query_norm,
                output,
            } => {
                for (matrix, output) in [
                    (queries, &scratch.queries),
                    (keys, &scratch.keys),
                    (values, &scratch.values),
                    (index_keys, &scratch.index_keys),
                ] {
                    self.product(command, matrix.into(), &scratch.mixed, output, rows);
                }
                if routes && span.position + rows > ATTENDED as usize {
                    self.product(
                        command,
                        index_queries.into(),
                        &scratch.mixed,
                        &scratch.index_queries,
                        rows,
                    );
                }
                command.barrier();
                self.ends(command, "attention products")?;
                let chunk = prompt_attention::Chunk {
                    cache: &self.session.cache,
                    choice: &self.own.choice,
                    extents: &self.extents,
                    addresses: &self.addresses,
                    rotations: &host.rotations,
                    memory: scratch.attention(),
                    block: *index,
                    position: span.position,
                    rows,
                    norms,
                    index_query_norm,
                };
                self.kernels
                    .attention
                    .encode(command, &chunk, routes, &|command, stage| {
                        self.ends(command, stage)
                    })?;
                if !routes {
                    command.name("attention store");
                    return Ok(());
                }
                self.product(
                    command,
                    output.into(),
                    &scratch.attended,
                    &scratch.added,
                    rows,
                );
                self.ends(command, "attention products")?;
            }
        }
        if !routes {
            return Ok(());
        }
        command.barrier();
        if let Some(trace) = &self.own.mixers {
            trace.encode(command, &scratch.added, &trace.outputs, block, span, FLOAT)?;
            command.barrier();
        }
        // The shared expert writes over the first output only after this.
        let own_rows = MixRows {
            waiting: &outputs[usize::from(!(once && waiting))..],
            stores: true,
            weights: after,
            mixed: &chunk.input,
            keeps: true,
            exact: true,
        };
        self.mix(command, &own.expert_mix, chunk, &own_rows, rows)?;
        self.route(command, block, &own.experts, chunk, rows)?;
        if next {
            self.route_next(command, block + 1, chunk, rows)?;
        }
        self.keep_tail(command, block, chunk, span)
    }

    fn product(
        &self,
        command: &mut Command,
        matrix: Operand<'_>,
        input: &View,
        output: &View,
        rows: usize,
    ) {
        self.kernels
            .products
            .encode(command, matrix, input, output, Stored::Float, rows);
    }

    /// Adds waiting outputs to the streams, and norms them if `norm` has weights. Only
    /// with `stores` do the streams keep the sum.
    fn norm(
        &self,
        command: &mut Command,
        norm: Option<&View>,
        chunk: &Chunk,
        waiting: &[(&View, &View)],
        stores: bool,
        rows: usize,
    ) {
        self.norm_with(command, norm, chunk, waiting, stores, None, rows);
    }

    /// The same, and with `inject` also the weights of the streams for the output of the block,
    /// from the first matrix of the mix into the view.
    #[expect(clippy::too_many_arguments)]
    fn norm_with(
        &self,
        command: &mut Command,
        norm: Option<&View>,
        chunk: &Chunk,
        waiting: &[(&View, &View)],
        stores: bool,
        inject: Option<(&Pipeline, &MixWeights, &View)>,
        rows: usize,
    ) {
        assert!(waiting.len() <= 2);
        let scratch = &self.work.scratch;
        let [first, second] = [0, 1].map(|index| {
            waiting
                .get(index)
                .copied()
                .unwrap_or((&chunk.output, &chunk.weights[0]))
        });
        let views = [
            &chunk.streams,
            first.0,
            first.1,
            norm.unwrap_or(&chunk.streams),
            &scratch.normed,
            &scratch.scales,
            second.0,
            second.1,
        ];
        let constants = [
            waiting.len() as u32,
            (stores && !waiting.is_empty()).into(),
            norm.is_some().into(),
        ];
        if let Some((kernel, mix, weights)) = inject {
            let shape = mix.down_shape;
            let views: Vec<_> = views.into_iter().chain([&mix.down, weights]).collect();
            let constants: Vec<_> = constants
                .into_iter()
                .chain(
                    [shape.inputs, shape.outputs, rows, shape.inputs, 0].map(|value| value as u32),
                )
                .collect();
            return command.dispatch(kernel, &views, &constants, rows);
        }
        command.dispatch(
            &self.kernels.norm,
            &views,
            &constants,
            rows * STREAMS as usize,
        );
    }

    /// Mixes the streams with the outputs that wait.
    fn mix(
        &self,
        command: &mut Command,
        mix: &MixWeights,
        chunk: &Chunk,
        own: &MixRows<'_>,
        rows: usize,
    ) -> io::Result<()> {
        let (kernels, scratch) = (self.kernels, &self.work.scratch);
        // The mix of the head has no weights for the streams.
        let inject = kernels
            .mixes
            .as_ref()
            .and_then(|products| products.inject.as_ref())
            .filter(|_| mix.down_shape.outputs > RANK)
            .map(|norms| (&norms[&mix.down_shape.format], mix, own.weights));
        self.norm_with(
            command,
            Some(&mix.norm),
            chunk,
            own.waiting,
            own.stores,
            inject,
            rows,
        );
        command.barrier();
        self.ends(command, "mixes, norm")?;
        if let Some(products) = &kernels.mixes {
            products.encode_down(command, mix, own, scratch, self.options.mixes.parts, rows);
            command.barrier();
            self.ends(command, "mixes, down product with low rows")?;
            products.encode_up(command, mix, own, &chunk.streams, scratch, rows);
            command.barrier();
            return self.ends(command, "mixes, up product with streams");
        }
        let operand = |shape, view| Operand {
            shape,
            view,
            arranged: true,
        };
        self.product(
            command,
            operand(mix.down_shape, &mix.down),
            &scratch.normed,
            &scratch.down,
            rows,
        );
        command.barrier();
        self.ends(command, "mixes, down product")?;
        command.dispatch(
            &kernels.low,
            &[&scratch.down, &scratch.low, own.weights],
            &[mix.down_shape.outputs as u32],
            rows,
        );
        command.barrier();
        self.ends(command, "mixes, low rows")?;
        kernels.products.encode(
            command,
            operand(mix.up_shape, &mix.up),
            &scratch.low,
            &scratch.gates,
            Stored::Half,
            rows,
        );
        command.barrier();
        self.ends(command, "mixes, up product")?;
        let views = [
            &chunk.streams,
            &scratch.scales,
            &mix.norm,
            &scratch.gates,
            &scratch.exact,
            own.mixed,
        ];
        command.dispatch::<u32>(&kernels.mix, &views, &[], rows);
        command.barrier();
        self.ends(command, "mixes, streams")
    }

    /// Keeps the rows that the draft reads, for a step and for its window.
    fn capture(&self, command: &mut Command, capture: usize, span: &Span) {
        let rows = span.rows.len();
        let session = (&self.session.captures, MOST_ROWS);
        for (view, held) in [Some(session), self.kept].into_iter().flatten() {
            let skipped = (self.end - held.min(self.end)).saturating_sub(span.position);
            if skipped >= rows {
                continue;
            }
            let constants = [
                span.position,
                skipped,
                self.settings.captures.len(),
                capture,
                held,
            ]
            .map(|value| value as u32);
            command.dispatch(
                &self.kernels.capture,
                &[&self.work.scratch.exact, view],
                &constants,
                rows - skipped,
            );
        }
    }

    fn ngram(
        &self,
        command: &mut Command,
        chunk: &Chunk,
        host: &HostRows,
        span: &Span,
    ) -> io::Result<()> {
        let rows = span.rows.len();
        let Work {
            scratch,
            ngram_values,
            ngram_factors,
            ngram_slots,
            ..
        } = self.work;
        let (stage, tensors) = (&self.own.ngram, &self.own.ngram_tensors);
        let state = NgramState::chunk(
            [
                &host.packed,
                ngram_slots,
                &scratch.embedded,
                &scratch.ngram_keys,
                ngram_values,
                ngram_factors,
            ],
            rows,
        );
        stage.decode(command, &state, rows);
        command.barrier();
        round(
            &self.kernels.round,
            command,
            &scratch.embedded,
            &scratch.ngram_input,
            rows * ROW,
        );
        command.barrier();
        let own = REACH * ROW * FLOAT;
        let values = ngram_values.part(own, ngram_values.length() - own)?;
        for (matrix, shape, output) in [
            (&tensors.key, ngram_shape(WIDE), &scratch.ngram_keys),
            (&tensors.value, ngram_shape(ROW), &values),
        ] {
            self.product(
                command,
                Operand {
                    shape,
                    view: matrix,
                    arranged: false,
                },
                &scratch.ngram_input,
                output,
                rows,
            );
        }
        command.barrier();
        stage.gate(command, tensors, &state, &chunk.streams, rows);
        command.barrier();
        stage.add(command, tensors, &state, &chunk.streams, rows);
        command.barrier();
        let mut keep = |to: [&View; 2], rows: usize| {
            // A thread for each four channels, and one for each four factors.
            let threads = ROW / 4 + FACTORS / 4;
            let views = [ngram_values, ngram_factors, to[0], to[1]];
            command.dispatch(
                &self.kernels.ngram_keep,
                &views,
                &[rows as u32],
                threads.div_ceil(32),
            );
            command.barrier();
        };
        for (row, copy) in self.cuts(span) {
            keep([&copy.ngram[0], &copy.ngram[1]], row);
        }
        keep([ngram_values, ngram_factors], rows);
        Ok(())
    }

    /// The copies that end in a chunk, each with the rows before it.
    fn cuts(&self, span: &Span) -> impl Iterator<Item = (usize, &Copy)> {
        let (first, rows) = (span.position, span.rows.len());
        self.copies
            .iter()
            .filter(move |copy| (first + 1..=first + rows).contains(&copy.position))
            .map(move |copy| (copy.position - first, copy))
    }

    fn recurrent(
        &self,
        command: &mut Command,
        index: usize,
        weights: &recurrent::Weights,
        span: &Span,
    ) -> io::Result<()> {
        let scratch = &self.work.scratch;
        let memory = &self.session.memory;
        let (state, tape) = (memory.state(index), memory.tape(index));
        let rows = span.rows.len();
        // Each chunk leaves its last rows in the first places.
        let (last, empty) = if span.rows.start == 0 {
            self.session.tape.last()
        } else {
            ([0, 1, 2], false)
        };
        let constants = [
            rows as u32,
            empty.into(),
            last[0].into(),
            last[1].into(),
            last[2].into(),
        ];
        let Scratch {
            projected,
            state_gates,
            state_pairs,
            state_values,
            state_factors,
            state_output,
            state_solved,
            ..
        } = scratch;
        let copies = self
            .cuts(span)
            .map(|(row, copy)| Ok((row, copy.block(index)?)))
            .collect::<io::Result<Vec<_>>>()?;
        self.kernels.recurrent.encode(
            command,
            &StateRows {
                state: &state,
                tape: &tape,
                weights,
                projected,
                gates: state_gates,
                pairs: state_pairs,
                values: state_values,
                factors: state_factors,
                solved: state_solved,
                output: state_output,
            },
            &constants,
            rows,
            &copies,
            &|command, stage| self.ends(command, stage),
        )
    }

    /// Chooses the experts of each row, sorts them, and runs the shared expert.
    fn route(
        &self,
        command: &mut Command,
        block: usize,
        experts: &Matrices,
        chunk: &Chunk,
        rows: usize,
    ) -> io::Result<()> {
        let (kernels, scratch) = (self.kernels, &self.work.scratch);
        let Scratch {
            exact,
            router_scores,
            shared_gate,
            shared_up,
            shared_hidden,
            ..
        } = scratch;
        let count = [rows as u32];
        let shared = |view, inputs, outputs| Operand {
            shape: shared_shape(inputs, outputs),
            view,
            arranged: false,
        };
        let (first, scored) = if kernels.route_tiles.is_some() {
            (EXPERTS as usize, 1)
        } else {
            (0, SCORES)
        };
        let tiles = rows.div_ceil(8) * scored;
        command.dispatch(
            &kernels.route,
            &[
                &experts.router,
                &experts.shared_router,
                exact,
                router_scores,
            ],
            &[rows, first, scored].map(|value| value as u32),
            tiles.div_ceil(8),
        );
        if let Some((tiles, scales)) = kernels.route_tiles.as_ref().zip(kernels.scales.get(block)) {
            tiles.encode(
                command,
                scales,
                &[&experts.router, exact, router_scores],
                rows,
            );
        }
        self.ends(command, "router")?;
        self.product(
            command,
            shared(&experts.shared_gate, ROW, INNER),
            &chunk.input,
            shared_gate,
            rows,
        );
        self.product(
            command,
            shared(&experts.shared_up, ROW, INNER),
            &chunk.input,
            shared_up,
            rows,
        );
        command.barrier();
        self.ends(command, "shared expert, gate and up")?;
        command.dispatch(
            &kernels.choose,
            &[router_scores, &chunk.chosen, &chunk.routed],
            &count,
            rows.div_ceil(8),
        );
        command.dispatch::<u32>(
            &kernels.activate,
            &[shared_gate, shared_up, shared_hidden],
            &[],
            rows,
        );
        command.barrier();
        self.ends(command, "choice of experts")?;
        // The rows of a whole group are sorted once the last chunk has chosen.
        if self.work.whole.is_none() {
            kernels
                .experts
                .encode_sort(command, &chunk.chosen, &chunk.firsts, &chunk.routes, rows);
            self.ends(command, "sort by expert")?;
        }
        self.product(
            command,
            shared(&experts.shared_down, INNER, ROW),
            shared_hidden,
            &chunk.output,
            rows,
        );
        command.name("shared expert, down");
        Ok(())
    }

    /// The experts that the router of `block` chooses for the rows that the experts of the
    /// block before it read. It names most of those that it will choose for its own rows.
    fn route_next(
        &self,
        command: &mut Command,
        block: usize,
        chunk: &Chunk,
        rows: usize,
    ) -> io::Result<()> {
        let kernels = self.kernels;
        let Scratch {
            exact,
            router_scores,
            next_weights,
            ..
        } = &self.work.scratch;
        let router = &self.own.blocks[block].experts.router;
        // The shared expert's last product runs beside this. The choice before has ended.
        match kernels.route_tiles.as_ref().zip(kernels.scales.get(block)) {
            Some((tiles, scales)) => {
                tiles.encode(command, scales, &[router, exact, router_scores], rows)
            }
            None => command.dispatch(
                &kernels.route,
                &[router, router, exact, router_scores],
                &[rows, 0, EXPERTS as usize].map(|value| value as u32),
                (rows.div_ceil(8) * EXPERTS as usize).div_ceil(8),
            ),
        }
        command.barrier();
        command.dispatch(
            &kernels.choose,
            &[router_scores, &chunk.next, next_weights],
            &[rows as u32],
            rows.div_ceil(8),
        );
        self.ends(command, "next router")
    }

    /// Keeps the experts of the rows that `Options::prime` counts.
    fn keep_tail(
        &self,
        command: &mut Command,
        block: usize,
        chunk: &Chunk,
        span: &Span,
    ) -> io::Result<()> {
        let Some((tail, held)) = self.tail else {
            return Ok(());
        };
        let (rows, from) = (span.rows.len(), self.end - held);
        let skipped = from.saturating_sub(span.position);
        if skipped < rows && block + 1 < self.own.blocks.len() {
            let place = (block * held + span.position + skipped - from) * USED;
            let count = (rows - skipped) * USED;
            let constants = [skipped * USED, count, place, 0].map(|value| value as u32);
            command.dispatch(
                &self.kernels.tail,
                &[&chunk.chosen, tail],
                &constants,
                count.div_ceil(32),
            );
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
            waiting: &[(
                &chunk.output,
                &chunk.weights[(self.own.blocks.len() - 1) % 2],
            )],
            stores: true,
            weights: &scratch.weights,
            mixed: &scratch.mixed,
            keeps: true,
            exact: true,
        };
        self.mix(&mut command, &self.own.output_mix, chunk, &own_rows, rows)?;
        command.commit().wait()?;
        for first in (skipped..rows).step_by(MOST_ROWS) {
            let count = MOST_ROWS.min(rows - first);
            let hidden = scratch
                .exact
                .part(first * ROW * FLOAT, count * ROW * FLOAT)?;
            let mut command = self.device.command()?;
            let input = Rows {
                view: &hidden,
                stride: ROW,
            };
            self.own
                .head
                .encode_scores(&mut command, input, false, count);
            command.commit().wait()?;
            for row in 0..count {
                // SAFETY: the commands have ended.
                let (hidden, scores) =
                    unsafe { (hidden.read(row * ROW, ROW), self.own.head.scores(row)) };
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
    use crate::attention::{
        Cache, Kernels as StepKernels, Products as StepProducts, Rows as StepRows, Step,
    };
    use crate::check::Report;
    use crate::metal::{Event, HARDWARE};

    const BLOCK: usize = 7;
    /// Complete blocks that a row chooses.
    const BUDGET: usize = 512;
    const WIDTHS: [usize; 5] = [
        QUERY_WIDTH,
        KEY_WIDTH,
        KEY_WIDTH,
        INDEX_WIDTH,
        INDEX_QUERY_WIDTH,
    ];

    /// Values around zero, the same ones for the same token.
    fn noise(token: usize, count: usize) -> Vec<f32> {
        let mut state = (token as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The products of some tokens, each kind apart. A token's come from one row of
    /// noise, so that its key and its query have to do with each other.
    fn products(tokens: Range<usize>) -> [Vec<f32>; 5] {
        let mut all: [Vec<f32>; 5] = Default::default();
        for token in tokens {
            let own = noise(token, QUERY_WIDTH);
            all.iter_mut()
                .zip(WIDTHS)
                .for_each(|(all, width)| all.extend(&own[..width]));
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
            let [queries_in, keys, values, _, index_queries] = all
                .each_ref()
                .map(|part| device.buffer_of(part).unwrap().whole());
            let [queries, output] =
                [(); 2].map(|()| device.buffer(16 * OUTPUT_WIDTH * FLOAT).unwrap().whole());
            let step = Step {
                cache,
                block: BLOCK,
                rows: &rows,
                queries: &queries,
                products: StepProducts {
                    queries: &queries_in,
                    keys: &keys,
                    values: &values,
                },
            };
            let mut command = device.command().unwrap();
            kernels.store(&mut command, &step, [norm; 3]).unwrap();
            command.barrier();
            if rows.longest() > ATTENDED {
                let seen = Seen::Pass(&rows);
                choice.prepare(device, seen).unwrap();
                choice
                    .score(&mut command, cache, BLOCK, seen, &index_queries, [norm; 2])
                    .unwrap();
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
        for form in [
            Staged::BEST,
            Staged {
                gather: true,
                ..Staged::new(32)
            },
            Staged {
                parts: 4,
                ..Staged::BEST
            },
        ] {
            for (format, half) in [
                (Format::Q8_0, FIRST_HALF),
                (Format::Q8_0, LOW_ROWS),
                (Format::Q6_K, second_half(false)),
                (Format::Q6_K, second_half(true)),
            ] {
                let first = half == FIRST_HALF || half == LOW_ROWS;
                MixProducts::library(
                    &device,
                    format,
                    Form::Staged(Staged {
                        parts: if first { form.parts } else { 1 },
                        ..form
                    }),
                    half,
                )
                .unwrap();
            }
        }
        for format in [Format::Q8_0, Format::BF16] {
            MixProducts::library(&device, format, Form::NARROW, LOW_ROWS).unwrap();
            MixProducts::inject_library(&device, format).unwrap();
        }
        for layout in [4, 0] {
            PromptExperts::library(&device, prompt::ExpertForm::BEST, layout).unwrap();
        }
        for form in (0..=4).map(RouterForm::Held).chain([RouterForm::Shared]) {
            form.library(&device).unwrap();
        }
        for form in StateForm::ALL {
            PromptState::library(&device, form).unwrap();
        }
        for chosen in [0, 1] {
            device
                .library(prompt::ATTENTION_SOURCE, &[("CHOSEN", chosen)])
                .unwrap();
        }
        for together in [1, 2, 4] {
            device
                .library(
                    &format!("{}\n{}", prompt::ATTENTION_SOURCE, prompt::SHARED_SOURCE),
                    &[("TOGETHER", together)],
                )
                .unwrap();
        }
        device
            .safe_library(attention::SOURCE, &[("CHAIN", 1), ("RING", 4096)])
            .unwrap();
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
            let kernel = device
                .library(SPIN, &[])
                .unwrap()
                .pipeline("spin", 32)
                .unwrap();
            let (memory, ended) = (device.buffer(4).unwrap().whole(), device.event().unwrap());
            Self {
                device,
                kernel,
                memory,
                ended,
                sent: 0,
            }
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
        let rooms = [(); 2].map(|()| slow.device.buffer(64).unwrap().whole());
        for fails in 0..4 {
            let ((ask, jobs), (done, used), (arrive, arrivals)) = (channel(), channel(), channel());
            (0..4).for_each(|key| ask.send(Job::Needed(vec![key])).unwrap());
            drop(ask);
            let read = |keys: &[u32], _: &View| {
                if keys == [fails] {
                    Err(io::Error::other("a failed read"))
                } else {
                    Ok(())
                }
            };
            let error = std::thread::scope(|scope| {
                let rooms = &rooms;
                let loading = scope.spawn(move || load_experts(read, rooms, &jobs, &used, arrive));
                // The pass sends a command for each room that arrives, and stops when none comes.
                while arrivals.recv().is_ok() {
                    done.send(Some(slow.command())).unwrap();
                }
                done.send(Some(slow.command())).unwrap();
                drop(done);
                loading.join().unwrap().err().unwrap()
            });
            assert_eq!(
                (error.to_string().as_str(), slow.ended.value()),
                ("a failed read", slow.sent)
            );
        }
    }

    /// The thread reads guesses in their order, stops when the pass closes them, and then
    /// reads what the pass asks for.
    #[test]
    fn a_needed_read_comes_after_the_guess_that_is_being_read() {
        let device = Device::open().unwrap();
        let rooms = [(); 2].map(|()| device.buffer(4 * STAGE_BYTES).unwrap().whole());
        for closes in 1..=4 {
            let ((ask, jobs), (done, used), (arrive, arrivals)) = (channel(), channel(), channel());
            let (land, landed) = channel();
            let gate = Arc::new(Gate::default());
            let keys = vec![7, 5, 6, 4];
            ask.send(Job::Guesses(Guesses {
                keys: keys.clone(),
                gate: gate.clone(),
                landed: land,
            }))
            .unwrap();
            let guessed = Guessed {
                keys: keys.clone(),
                room: 0,
                gate,
                landed,
            };
            let (enter, entered) = channel();
            let (go, gone) = channel::<()>();
            let mut order: Vec<u32> = Vec::new();
            std::thread::scope(|scope| {
                let (rooms, order) = (&rooms, &mut order);
                let read = move |keys: &[u32], _: &View| {
                    order.extend(keys);
                    enter.send(()).unwrap();
                    gone.recv().unwrap();
                    Ok(())
                };
                let loading = scope.spawn(move || load_experts(read, rooms, &jobs, &used, arrive));
                // The pass closes them while the thread reads the guess with the number `closes`.
                for index in 1..=closes {
                    entered.recv().unwrap();
                    if index == closes {
                        assert_eq!(guessed.gate.close(), closes);
                        ask.send(Job::Needed(vec![9])).unwrap();
                    }
                    go.send(()).unwrap();
                }
                entered.recv().unwrap();
                go.send(()).unwrap();
                arrivals.recv().unwrap();
                let mut waiting = Duration::ZERO;
                assert_eq!(guessed.wait(closes, &mut waiting).unwrap(), keys[..closes]);
                drop((ask, done));
                assert_eq!(loading.join().unwrap().unwrap().count, closes + 1);
            });
            assert_eq!(order, [&keys[..closes], &[9]].concat());
        }
    }

    /// Blocks that a pass has asked for and no longer needs take no room, also those with several.
    #[test]
    fn a_closed_gate_passes_over_the_blocks_that_have_not_begun() {
        let device = Device::open().unwrap();
        let rooms = [(); 2].map(|()| device.buffer(STAGE_BYTES).unwrap().whole());
        let ((ask, jobs), (done, used), (arrive, arrivals)) = (channel(), channel(), channel());
        let gate = Arc::new(Gate::default());
        // The rooms of three blocks: one, two and two. The gate closes while the thread reads the second one.
        for (key, first) in [(1, true), (2, true), (3, false), (4, true), (5, false)] {
            ask.send(Job::Ahead(vec![key], first, gate.clone()))
                .unwrap();
        }
        let ((enter, entered), (go, gone)) = (channel(), channel::<()>());
        let mut order = Vec::new();
        std::thread::scope(|scope| {
            let (rooms, order) = (&rooms, &mut order);
            let read = move |keys: &[u32], room: &View| {
                order.push((
                    keys[0],
                    usize::from(room.address().unwrap() == rooms[1].address().unwrap()),
                ));
                enter.send(()).unwrap();
                gone.recv().unwrap();
                Ok(())
            };
            let loading = scope.spawn(move || load_experts(read, rooms, &jobs, &used, arrive));
            for key in 1..=3 {
                if key == 3 {
                    // The first room is free again.
                    done.send(None).unwrap();
                }
                entered.recv().unwrap();
                if key == 2 {
                    assert_eq!(gate.close(), 2);
                    ask.send(Job::Needed(vec![9])).unwrap();
                }
                go.send(()).unwrap();
            }
            done.send(None).unwrap();
            entered.recv().unwrap();
            go.send(()).unwrap();
            (0..4).for_each(|_| arrivals.recv().unwrap());
            drop((ask, done));
            assert_eq!(loading.join().unwrap().unwrap().count, 4);
        });
        assert_eq!(order, [(1, 0), (2, 1), (3, 0), (9, 1)]);
    }

    #[test]
    fn a_failed_fetch_waits_for_the_commands_that_were_sent() {
        let mut slow = Slow::new();
        let spans: Vec<_> = (0..4)
            .map(|chunk| Span {
                rows: chunk * 64..(chunk + 1) * 64,
                position: chunk * 64,
            })
            .collect();
        let groups: Vec<_> = spans.chunks(1).collect();
        let view = |bytes| slow.device.buffer(bytes).unwrap().whole();
        let table = Table::Resident(view(4));
        let host: Vec<_> = (0..SETS)
            .map(|_| {
                vec![HostRows {
                    tokens: view(64 * 4),
                    embedded: None,
                    rotations: view(ring(64) * ROTATION * FLOAT),
                    packed: view(64 * TOKEN_BYTES),
                }]
            })
            .collect();
        for fails in 0..4 {
            let ((freed, free), (prepare, preparations)) = (channel(), channel());
            let mut fetches = 0;
            let table = &table;
            let next = |_: &mut [u8]| {
                fetches += 1;
                if fetches > fails {
                    Err(io::Error::other("a failed fetch"))
                } else {
                    Ok((1, Duration::ZERO))
                }
            };
            let error = std::thread::scope(|scope| {
                let (groups, host) = (&groups, &host);
                let preparing = scope.spawn(move || {
                    prepare_groups(next, table, &[1; 256], groups, host, 64, &free, prepare)
                });
                while let Ok(prepared) = preparations.recv() {
                    if matches!(prepared, Prepared::Chunk) {
                        freed.send(vec![slow.command(), slow.command()]).unwrap();
                    }
                }
                freed.send(vec![slow.command()]).unwrap();
                drop(freed);
                preparing.join().unwrap().err().unwrap()
            });
            assert_eq!(
                (error.to_string().as_str(), slow.ended.value()),
                ("a failed fetch", slow.sent)
            );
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
        let mut weights: Vec<f32> = (0..EXPERTS as usize)
            .flat_map(|expert| noise(expert, ROW))
            .collect();
        weights
            .iter_mut()
            .zip(noise(900, 7919).iter().cycle())
            .for_each(|(value, other)| *value *= 0.03 * other.powi(4));
        let mut inputs: Vec<f32> = (0..ROWS).flat_map(|row| noise(1000 + row, ROW)).collect();
        inputs
            .iter_mut()
            .zip(noise(901, 6007).iter().cycle())
            .for_each(|(value, other)| *value *= 3.0 * other * other);
        inputs.chunks_mut(ROW).for_each(|row| row[77] *= 40.0);
        let shared = noise(3, ROW);
        let products = |row: usize, expert: usize| {
            let own = &weights[expert * ROW..][..ROW];
            inputs[row * ROW..][..ROW]
                .iter()
                .zip(own)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
        };
        let exact: Vec<(f64, f64)> = (0..ROWS * EXPERTS as usize)
            .map(|at| {
                products(at / EXPERTS as usize, at % EXPERTS as usize)
                    .fold((0.0, 0.0), |sum, one| (sum.0 + one, sum.1 + one.abs()))
            })
            .collect();

        inputs.resize(ROWS.next_multiple_of(64) * ROW, 0.0);
        let views =
            [&weights, &shared, &inputs].map(|values| device.buffer_of(values).unwrap().whole());
        let [router, shared, rows] = &views;
        let bound = inputs
            .iter()
            .fold(0.0_f32, |most, value| most.max(value.abs()));
        let largest = weights
            .iter()
            .fold(0.0_f32, |most, value| most.max(value.abs()));
        let scales = [
            power(largest),
            power(bound),
            1.0 / (power(largest) * power(bound)),
        ];
        let first = device
            .library(prompt::ROWS_SOURCE, &[])
            .unwrap()
            .pipeline("lwie_prompt_route", 256)
            .unwrap();
        let mut errors = Vec::new();
        for form in [None].into_iter().chain(
            [
                RouterForm::Held(0),
                RouterForm::Held(1),
                RouterForm::Held(2),
                RouterForm::Held(4),
                RouterForm::Shared,
            ]
            .map(Some),
        ) {
            let scores = device
                .buffer(ROWS.next_multiple_of(64) * SCORES * FLOAT)
                .unwrap()
                .whole();
            let mut command = device.command().unwrap();
            if let Some(form) = form {
                RouteTiles::new(&device, form).unwrap().encode(
                    &mut command,
                    &scales,
                    &[router, rows, &scores],
                    ROWS,
                );
            } else {
                command.dispatch(
                    &first,
                    &[router, shared, rows, &scores],
                    &[ROWS as u32, 0, SCORES as u32],
                    (ROWS.div_ceil(8) * SCORES).div_ceil(8),
                );
            }
            command.commit().wait().unwrap();
            // SAFETY: the command has ended.
            let found = unsafe { scores.read::<f32>(0, ROWS * SCORES) };
            let error = |at: usize| {
                (f64::from(found[at / EXPERTS as usize * SCORES + at % EXPERTS as usize])
                    - exact[at].0)
                    .abs()
                    / exact[at].1
            };
            let all: Vec<f64> = (0..exact.len()).map(error).collect();
            let (mean, most) = (
                all.iter().sum::<f64>() / all.len() as f64,
                all.iter().copied().fold(0.0, f64::max),
            );
            println!(
                "Router {form:?}: mean error {mean:.2e} of the sum of sizes, largest {most:.2e}"
            );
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
        let sorts = [false, true]
            .map(|spread| PromptExperts::new(&device, prompt::ExpertForm::COPIED, spread).unwrap());
        for (rows, few) in [
            (1, false),
            (7, false),
            (33, true),
            (64, false),
            (100, true),
            (2048, false),
            (2048, true),
            (8192, false),
        ] {
            let chosen: Vec<u16> = (0..rows)
                .flat_map(|row| {
                    let first = (noise(row, 1)[0].abs() * if few { 9.0 } else { 256.0 }) as u16;
                    (0..USED as u16)
                        .map(move |k| (first + k * if few { 1 } else { 31 }) % EXPERTS as u16)
                })
                .collect();
            let chosen_view = device.buffer_of(&chosen).unwrap().whole();
            let found = [&sorts[0], &sorts[1]].map(|sort| {
                let (firsts, routes) = (
                    device.buffer(SCORES * 4).unwrap().whole(),
                    device.buffer(rows * USED * 2).unwrap().whole(),
                );
                let mut command = device.command().unwrap();
                sort.encode_sort(&mut command, &chosen_view, &firsts, &routes, rows);
                command.commit().wait().unwrap();
                // SAFETY: the command has ended.
                unsafe {
                    (
                        firsts.read::<u32>(0, SCORES),
                        routes.read::<u16>(0, rows * USED),
                    )
                }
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
        for (width, count, rooms) in [(64, 1, 2), (512, 2, 3)] {
            let options = Options {
                width,
                rooms,
                ..Options::default()
            };
            let (taken, planned) = (
                Work::new(&Pool::of(&device), &options, width, count, 0)
                    .unwrap()
                    .memory,
                Work::bytes(&options, width, count, 0),
            );
            assert!(
                taken.abs_diff(planned) * 100 <= taken,
                "{taken} bytes, and {planned} in the plan"
            );
        }
        let mut choice = BlockChoice::new(&device).unwrap();
        // The longest group of the longest prompt has room in the first chunks of the store.
        // Only the M5 Pro has the near scores, and only there a prompt takes this pass.
        if device.name() == HARDWARE {
            let options = Options::default();
            let options = options.at(options.width * options.group);
            let window = options.window * crate::reference::DRAFT_BLOCKS.len() * ROW * FLOAT;
            choice.set_scoring(Some(Scoring::Sifted));
            let most = Work::bytes(&options, options.width, options.group, ROW)
                + window
                + POOL_VIEWS * expert_store::PAGE
                + choice.prompt_bytes(crate::memory::CONTEXT as usize);
            choice.set_scoring(None);
            assert_eq!(
                most.div_ceil(CHUNK * EXPERT_BYTES as usize),
                FRONT,
                "chunks for {most} bytes"
            );
        }
        let (lists, rotations) = (choice.bytes(), device.buffer(4).unwrap().whole());
        for end in [2052, 8192, 40_000] {
            choice
                .prepare(
                    &device,
                    Seen::Prompt {
                        first: end - 1,
                        rows: 1,
                        rotations: &rotations,
                    },
                )
                .unwrap();
            assert_eq!(choice.bytes() - lists, choice.prompt_bytes(end as usize));
        }
    }

    /// The rows of a chunk stand before and after the point where they choose, and
    /// their rotations go around the ring.
    #[test]
    fn the_rows_of_a_chunk_attend_as_those_of_steps_do() {
        const ROWS: usize = 64;
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            println!("{} has no matrix units, so no prompt pass", device.name());
            return;
        }
        let options = Options {
            width: ROWS,
            rooms: 2,
            ..Options::default()
        };
        let norm = device
            .buffer_of(
                &noise(3, 256)
                    .iter()
                    .map(|value| 1.0 + value / 4.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap()
            .whole();
        // The first chunk has rows on both sides of the choice, with nearly all blocks in
        // their lists. The rows of the second leave out half of the blocks, and
        // neighbors choose different ones.
        for first in [2030, 3935] {
            let mut plain = Cache::new(&device).unwrap();
            let expected =
                steps(&device, &mut plain, &norm, 0..first + ROWS).split_off(first * OUTPUT_WIDTH);

            // The first arm gives the lists that all the others have to choose too.
            let mut listed: Option<Vec<Vec<u16>>> = None;
            // Tiles of rows have their lists and the macros of their kernels. With little room
            // for their weights to grow the rows take new references often.
            type Tiles = Option<(usize, &'static [(&'static str, i64)])>;
            let arms: [(Scoring, Tiles); 8] = [
                (Scoring::Exact, None),
                (Scoring::Near, None),
                (Scoring::Exact, Some((1, &[]))),
                (Scoring::Exact, Some((1, &[("ROOM", 1), ("LOADS", 1)]))),
                (Scoring::Near, Some((2, &[]))),
                (
                    Scoring::Exact,
                    Some((2, &[("ROOM", 1), ("SIDES_APART", 0)])),
                ),
                (Scoring::Near, Some((4, &[]))),
                (Scoring::Sifted, Some((2, &[]))),
            ];
            for (scoring, tiles) in arms {
                let together = tiles.map_or(1, |(rows, ..)| rows);
                let mut cache = Cache::new(&device).unwrap();
                steps(&device, &mut cache, &norm, 0..first);
                let extents = cache.reserve(&device, (first + ROWS) as u64).unwrap();
                let addresses: Vec<_> = extents
                    .iter()
                    .map(|extent| extent.address().unwrap())
                    .collect();
                let addresses = device.buffer_of(&addresses).unwrap().whole();
                let work = Work::new(&Pool::of(&device), &options, ROWS, 1, 0).unwrap();
                let (scratch, rotations) = (&work.scratch, &work.host[0][0].rotations);
                let mut kernels = Attention::new(&device, ROWS).unwrap();
                if let Some((rows, macros)) = tiles {
                    kernels = kernels.with_tiles_of(&device, rows, macros).unwrap();
                }
                let mut choice = BlockChoice::new(&device).unwrap().always(scoring);
                choice
                    .prepare(
                        &device,
                        Seen::Prompt {
                            first: (first + ROWS - 1) as u32,
                            rows: 1,
                            rotations,
                        },
                    )
                    .unwrap();
                // SAFETY: no command uses the work yet.
                unsafe {
                    for position in first - 3..first + ROWS {
                        rotations.write(
                            position % kernels.ring() * ROTATION,
                            &attention::rotation(position as u32),
                        );
                    }
                    let views = [
                        &scratch.queries,
                        &scratch.keys,
                        &scratch.values,
                        &scratch.index_keys,
                        &scratch.index_queries,
                    ];
                    views
                        .into_iter()
                        .zip(products(first..first + ROWS))
                        .for_each(|(view, values)| view.write(0, &values));
                }
                let mut command = device.command().unwrap();
                let norms = [(); 3].map(|()| norm.clone());
                let chunk = prompt_attention::Chunk {
                    cache: &cache,
                    choice: &choice,
                    extents: &extents,
                    addresses: &addresses,
                    rotations,
                    memory: scratch.attention(),
                    block: BLOCK,
                    position: first,
                    rows: ROWS,
                    norms: &norms,
                    index_query_norm: &norm,
                };
                kernels
                    .encode(&mut command, &chunk, true, &|_, _| Ok(()))
                    .unwrap();
                command.commit().wait().unwrap();
                // SAFETY: every command has ended.
                let (found, [expected_cache, found_cache]) = unsafe {
                    let found = scratch.attended.read::<u16>(0, ROWS * OUTPUT_WIDTH);
                    (
                        found,
                        [&plain, &cache].map(|cache| cache.read(BLOCK, first + ROWS).unwrap()),
                    )
                };
                assert!(
                    expected_cache.keys == found_cache.keys
                        && expected_cache.values == found_cache.values
                );
                assert!(expected_cache.block_keys == found_cache.block_keys);

                let all = (ATTENDED as usize).saturating_sub(first);
                // The row before the first whole set reads a list apart, which the later ones replace.
                let sets = (first + all).next_multiple_of(together) - first;
                let lists: Vec<Vec<u16>> = (all..ROWS)
                    .map(|row| {
                        let seen = first + row + 1;
                        let count = BUDGET + usize::from(!seen.is_multiple_of(4));
                        // SAFETY: as above.
                        unsafe {
                            if tiles.is_none() {
                                return choice.lists().read((row - all) * LIST, count);
                            }
                            if together == 1 || row < sets {
                                return scratch.entry_weights.read(row * LIST, count);
                            }
                            let joined: Vec<u32> = scratch
                                .scores
                                .read((row - sets) / together * together * LIST, together * LIST);
                            let own = |place: &&u32| **place >> ((row - sets) % together) & 1 == 1;
                            let blocks: Vec<_> = joined[1..][..joined[0] as usize]
                                .iter()
                                .filter(own)
                                .map(|place| (place >> 4) as u16)
                                .collect();
                            blocks
                        }
                    })
                    .collect();
                // The kernels apart take many rows in batches, whose lists replace each other.
                if tiles.is_some() || all > 0 {
                    assert!(
                        *listed.get_or_insert_with(|| lists.clone()) == lists,
                        "{scoring:?}, tiles {tiles:?}"
                    );
                }

                let found: Vec<_> = found
                    .into_iter()
                    .map(|bits| f32::from_bits(u32::from(bits) << 16))
                    .collect();
                let mut report = Report::default();
                for (name, rows) in [("every token", 0..all), ("chosen blocks", all..ROWS)] {
                    if rows.is_empty() {
                        continue;
                    }
                    let part = rows.start * OUTPUT_WIDTH..rows.end * OUTPUT_WIDTH;
                    report.compare_rounded(name, 1e-2, &expected[part.clone()], &found[part]);
                }
                println!("From {first}, {scoring:?}, tiles {tiles:?}\n{report}");
                assert!(report.passed(), "{report}");
            }
        }
    }
}
