//! Reads a prompt, block after block over the chunks of a group.
//!
//! Three threads work at once. One prepares what a group needs from the host: its
//! tokens, its rotations and its n-gram rows. One reads the absent experts of the
//! next blocks into rooms. The caller's encodes, and waits only for those two.
//! `../../../../prompt.md` lists the commands of a block.

use super::{invalid, Engine, Matrix, Mix, Session, FLOAT, ROW};
use crate::attention::choice::{Choice as BlockChoice, Seen, PROMPT_ROWS};
use crate::attention::{
    self, ATTENDED, BLOCKS as ATTENTION_BLOCKS, INDEX_QUERY_WIDTH, INDEX_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH,
};
use crate::decode::Format;
use crate::dense_product::{self, Choice, Rows, MOST_ROWS};
use crate::embedding::ROW_BYTES;
use crate::expert_step::{pairs, Matrices};
use crate::expert_store::{ExpertFiles, Slots, SLOTS_SOURCE, STAGE_BYTES};
use crate::metal::{Buffer, Command, Device, Library, Pipeline, Running, Times, View};
use crate::ngram::history::REACH;
use crate::ngram::kernels::{State as NgramState, FACTORS};
use crate::ngram::store::{RowStore, Window, TOKEN_BYTES};
use crate::prompt::{self, chunks, places, Options, Part, ATTENTION_BATCH, ROOM, TILE_SETS};
use crate::qwen4::{EXPERTS, EXPERT_WIDTH, HEADS, KV_HEADS, MIX_RANK, NGRAM_BLOCK, STREAMS};
use crate::recurrent::{self, Recurrent};
use crate::routing::USED;
use crate::stream_mix::MixWeights;
use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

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
/// Rotated values of a position.
const ROTATION: usize = 64;
/// Tokens in a page of stored values.
const PAGE: usize = 32;
const SCORES: usize = EXPERTS as usize + 1;
/// Words before the tiles of a `Work` of experts.metal.
const TILE_COUNTS: usize = 12;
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
    /// Memory taken for the time of the prompt.
    pub memory: usize,
    /// The captured rows of the last `Options::window` tokens, in f32. The rows
    /// of a token lie together, at its position modulo the window.
    pub window: Option<View>,
}

/// How a product stores its outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Stored {
    Float = 0,
    Half = 1,
}

/// A matrix with the order of its bytes.
#[derive(Clone, Copy)]
struct Operand<'a> {
    shape: dense_product::Shape,
    view: &'a View,
    /// Whether it has the order of the dense products, or that of the file.
    arranged: bool,
}

impl<'a> From<&'a Matrix> for Operand<'a> {
    fn from(matrix: &'a Matrix) -> Self {
        Self { shape: matrix.shape, view: &matrix.view, arranged: true }
    }
}

/// A product kernel, by format, order, SIMD groups and result.
type Key = (Format, bool, usize, Stored);

struct Products {
    kernels: HashMap<Key, Pipeline>,
    sets: usize,
}

impl Products {
    fn key(shape: dense_product::Shape, arranged: bool, stored: Stored) -> Key {
        (shape.format, arranged, (shape.outputs / 32).clamp(1, 8), stored)
    }

    fn new(device: &Device, sets: usize, keys: impl IntoIterator<Item = Key>) -> io::Result<Self> {
        let source = format!("{}\n{}", dense_product::SOURCE, prompt::PRODUCT_SOURCE);
        let mut kernels = HashMap::new();
        for key in keys {
            let (format, tiles, simds, stored) = key;
            if kernels.contains_key(&key) {
                continue;
            }
            let choice = Choice { tiles, matrix: true, simds, parts: 1, spread: false, rounded: true, direct: false };
            let mut macros = choice.macros(format, MOST_ROWS, false).to_vec();
            macros.extend([("SETS", sets as i64), ("RESULT", stored as i64)]);
            kernels.insert(key, device.library(&source, &macros)?.pipeline("lwie_prompt_product", simds * 32)?);
        }
        Ok(Self { kernels, sets })
    }

    /// Multiplies `rows` consecutive rows in BF16.
    fn encode(&self, command: &mut Command, matrix: Operand<'_>, input: &View, output: &View, stored: Stored, rows: usize) {
        let shape = matrix.shape;
        let bytes = if stored == Stored::Half { ROUNDED } else { FLOAT };
        assert!(rows * shape.inputs * ROUNDED <= input.length() && rows * shape.outputs * bytes <= output.length());
        assert_eq!(matrix.view.length(), shape.bytes());
        let key = Self::key(shape, matrix.arranged, stored);
        let constants = [shape.inputs, shape.outputs, rows, shape.inputs, shape.outputs].map(|value| value as u32);
        let groups = rows.div_ceil(16 * self.sets) * shape.outputs.div_ceil(key.2 * 32);
        command.dispatch(&self.kernels[&key], &[matrix.view, input, output], &constants, groups);
    }
}

/// The passes of the routed experts, for those of the store or those of a room.
struct Passes {
    inputs: Pipeline,
    outputs: Pipeline,
}

/// The attention from the rows of a chunk.
struct Attend {
    score: Pipeline,
    weigh: Pipeline,
    add: Pipeline,
}

struct Kernels {
    products: Products,
    norm: Pipeline,
    low: Pipeline,
    mix: Pipeline,
    route: Pipeline,
    choose: Pipeline,
    activate: Pipeline,
    round: Pipeline,
    capture: Pipeline,
    ngram_keep: Pipeline,
    recurrent: [Pipeline; 4],
    sort: Pipeline,
    tiles: Pipeline,
    sum: Pipeline,
    /// Of the store, and of a room.
    passes: [Passes; 2],
    store: Pipeline,
    /// Over the whole history, and over chosen blocks of tokens.
    attend: [Attend; 2],
    open: Pipeline,
    pairs: Buffer,
}

/// The kernels of a prompt, for one width of the chunks.
pub(super) struct Reader {
    width: usize,
    kernels: Kernels,
    /// Chooses among the blocks of tokens past `ATTENDED` tokens.
    choice: BlockChoice,
}

/// Positions whose rotations a chunk of up to `width` rows needs.
const fn ring(width: usize) -> usize {
    (width + 4).next_power_of_two()
}

impl Reader {
    fn new(engine: &Engine, options: &Options) -> io::Result<Self> {
        let device = &engine.device;
        let own = &engine.kernels;
        let mut keys = Vec::new();
        let mut add = |shape, arranged, stored| keys.push(Products::key(shape, arranged, stored));
        for block in &own.blocks {
            for mix in [&block.mixer_mix, &block.expert_mix, &own.output_mix] {
                add(mix.down_shape, true, Stored::Float);
                add(mix.up_shape, true, Stored::Half);
            }
            if let Mix::Attention { index_queries, .. } = &block.mixer {
                add(index_queries.0.shape, true, Stored::Float);
            }
            let (apart, last) = block.mixer.matrices();
            apart.into_iter().chain([last]).for_each(|matrix| add(matrix.shape, true, Stored::Float));
        }
        for shape in [ngram_shape(WIDE), ngram_shape(ROW), shared_shape(ROW, INNER), shared_shape(INNER, ROW)] {
            add(shape, false, Stored::Float);
        }

        let rows = device.library(prompt::ROWS_SOURCE, &[])?;
        let recurrent = device.safe_library(
            &format!("{}\n{}", recurrent::SOURCE, prompt::RECURRENT_SOURCE), &[("ROWS", 8), ("SAVED", 0), ("SIMD_GROUPS", 16)],
        )?;
        let experts = |layout| {
            let source = format!("{SLOTS_SOURCE}{}\n{}", include_str!("../../expert_pass.metal"), prompt::EXPERTS_SOURCE);
            let macros = [
                ("LAYOUT", layout), ("SETS", TILE_SETS as i64), ("METHOD", 1), ("LOCAL_TABLE", 1), ("PIECES", 4),
                ("MATRIX_FROM", 3), ("HIDDEN_BF16", 1), ("SCALE_FIRST", 1),
            ];
            device.library(&source, &macros)
        };
        let [stored, staged] = [experts(4)?, experts(0)?];
        let passes = |library: &Library| io::Result::Ok(Passes {
            inputs: library.pipeline("lwie_prompt_experts_in", 256)?,
            outputs: library.pipeline("lwie_prompt_experts_out", 256)?,
        });
        let attend = |chosen| {
            let library = device.library(prompt::ATTENTION_SOURCE, &[("CHOSEN", chosen)])?;
            io::Result::Ok((library.pipeline("lwie_prompt_open", 64)?, Attend {
                score: library.pipeline("lwie_prompt_score", 256)?,
                weigh: library.pipeline("lwie_prompt_weigh", 256)?,
                add: library.pipeline("lwie_prompt_attend", 256)?,
            }))
        };
        let ((open, all), (_, chosen)) = (attend(0)?, attend(1)?);
        let kernels = Kernels {
            products: Products::new(device, options.sets, keys)?,
            norm: rows.pipeline("lwie_prompt_norm", 256)?,
            low: rows.pipeline("lwie_prompt_low", 64)?,
            mix: rows.pipeline("lwie_prompt_mix", 128)?,
            route: rows.pipeline("lwie_prompt_route", 256)?,
            choose: rows.pipeline("lwie_prompt_choose", 256)?,
            activate: rows.pipeline("lwie_prompt_activate", 128)?,
            round: rows.pipeline("lwie_prompt_round", 256)?,
            capture: rows.pipeline("lwie_prompt_capture", 128)?,
            ngram_keep: rows.pipeline("lwie_prompt_ngram_keep", 32)?,
            recurrent: [
                recurrent.pipeline("lwie_prompt_recurrent_inputs", 32)?,
                recurrent.pipeline("lwie_prompt_recurrent_scan", 512)?,
                recurrent.pipeline("lwie_prompt_recurrent_outputs", 32)?,
                recurrent.pipeline("lwie_prompt_recurrent_keep", 256)?,
            ],
            sort: stored.pipeline("lwie_prompt_sort", 256)?,
            tiles: stored.pipeline("lwie_prompt_tiles", 256)?,
            sum: stored.pipeline("lwie_prompt_experts_sum", 128)?,
            passes: [passes(&stored)?, passes(&staged)?],
            store: device.library(attention::SOURCE, &[("CHAIN", 1), ("RING", ring(options.width) as i64)])?
                .pipeline("lwie_attention_store", 32)?,
            attend: [all, chosen],
            open,
            pairs: device.buffer_of(&pairs())?,
        };
        Ok(Self { width: options.width, kernels, choice: BlockChoice::new(device)? })
    }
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
    state_queries: View,
    state_keys: View,
    state_values: View,
    state_factors: View,
    state_output: View,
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

struct Work {
    host: Vec<Vec<HostRows>>,
    chunks: Vec<Chunk>,
    scratch: Scratch,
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
        let mut memory = 0;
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

        let mut spans = Spans::new();
        let routes = rows * USED;
        spans.take(0, [
            rows * ROW_BYTES, rows * ROW * FLOAT, rows * WEIGHTS, rows * ROW * ROUNDED,
            routes * 2, rows * (USED + 1) * FLOAT, SCORES * 4, routes * 2, (TILE_COUNTS + 3 * places(rows)) * 4,
        ]);
        let chunks = (0..count).map(|_| {
            let mut views = made(&spans)?;
            let mut next = || next(&mut views);
            Ok(Chunk {
                streams: next(), output: next(), weights: next(), input: next(),
                chosen: next(), routed: next(), firsts: next(), routes: next(), work: next(),
            })
        }).collect::<io::Result<_>>()?;

        let mut spans = Spans::new();
        let (float, rounded) = (rows * FLOAT, rows * ROUNDED);
        spans.take(0, [float * ROW, rounded * ROW, float * ROW, rows * WEIGHTS, rows * WEIGHTS]);
        let start = spans.next;
        spans.take(start, [rounded * WIDE, float * (RANK + STREAMS as usize), rounded * RANK, rounded * WIDE]);
        spans.take(start, [float * ROW, rounded * ROW, float * WIDE]);
        spans.take(start, [
            float * PROJECTED, rows * Recurrent::GATE_BYTES, float * STATE_KEYS, float * STATE_KEYS, float * STATE_VALUES,
            float * STATE_FACTORS, rounded * STATE_VALUES,
        ]);
        spans.take(start, [
            float * QUERY_WIDTH, float * KEY_WIDTH, float * KEY_WIDTH, float * INDEX_WIDTH, float * INDEX_QUERY_WIDTH,
            float * OUTPUT_WIDTH, rounded * OUTPUT_WIDTH, ATTENTION_BATCH / 3 * 2, ATTENTION_BATCH / 3, rounded * OUTPUT_WIDTH,
        ]);
        spans.take(start, [float * SCORES, float * INNER, float * INNER, rounded * INNER]);
        spans.take(start, [routes * INNER * ROUNDED, routes * ROW * FLOAT]);
        let mut views = made(&spans)?;
        let mut take = || next(&mut views);
        let scratch = Scratch {
            exact: take(), mixed: take(), added: take(), weights: take(), scales: take(),
            normed: take(), down: take(), low: take(), gates: take(),
            embedded: take(), ngram_input: take(), ngram_keys: take(),
            projected: take(), state_gates: take(), state_queries: take(), state_keys: take(), state_values: take(),
            state_factors: take(), state_output: take(),
            queries: take(), keys: take(), values: take(), index_keys: take(),
            index_queries: take(), rotated: take(), rounded: take(), scores: take(), entry_weights: take(), attended: take(),
            router_scores: take(), shared_gate: take(), shared_up: take(), shared_hidden: take(),
            hidden: take(), outputs: take(),
        };

        let mut spans = Spans::new();
        spans.take(0, [(REACH + rows) * ROW * FLOAT, (REACH + rows) * FACTORS * FLOAT, rows * 16]);
        let mut views = made(&spans)?;
        let [ngram_values, ngram_factors, ngram_slots] = [next(&mut views), next(&mut views), next(&mut views)];
        // A tap reads the row and those 3, 6 and 9 tokens before it.
        let slots: Vec<u32> = (0..rows as u32).flat_map(|row| [row, row + 3, row + 6, row + 9]).collect();
        // SAFETY: nothing else has the new memory.
        unsafe { ngram_slots.write(0, &slots) };

        let rooms = (0..options.rooms).map(|_| device.buffer(ROOM * STAGE_BYTES)).collect::<io::Result<Vec<_>>>()?;
        memory += rooms.iter().map(Buffer::length).sum::<usize>();
        Ok(Self { host, chunks, scratch, ngram_values, ngram_factors, ngram_slots, rooms, memory })
    }

    /// The bytes that `new` takes, within 1%.
    fn bytes(options: &Options, rows: usize, count: usize) -> usize {
        let routes = rows * USED;
        let host = ring(options.width) * ROTATION * FLOAT + rows * (TOKEN_BYTES + 4);
        let chunk = rows * (ROW_BYTES + ROW * FLOAT + ROW * ROUNDED + 128);
        let shared = rows * (2 * ROW * FLOAT + ROW * ROUNDED + 2 * WEIGHTS);
        let recurrent = rows * (Recurrent::PROJECTED_BYTES + Recurrent::GATE_BYTES
            + (2 * STATE_KEYS + STATE_VALUES + STATE_FACTORS) * FLOAT + STATE_VALUES * ROUNDED);
        let experts = routes * (INNER * ROUNDED + ROW * FLOAT);
        let attention = rows * ((QUERY_WIDTH + 2 * KEY_WIDTH + INDEX_WIDTH + INDEX_QUERY_WIDTH + OUTPUT_WIDTH) * FLOAT
            + 2 * OUTPUT_WIDTH * ROUNDED) + ATTENTION_BATCH;
        let ngram = (REACH + rows) * (ROW + FACTORS) * FLOAT + rows * 16;
        SETS * count * host + count * chunk + shared + recurrent.max(experts).max(attention) + ngram
            + options.rooms * ROOM * STAGE_BYTES
    }
}

/// Places for what a row that sees `seen` tokens attends to, in whole pages.
fn entries(seen: usize) -> usize {
    seen.min(ATTENDED as usize).next_multiple_of(PAGE)
}

/// How many of the `rows` rows from position `first` on attend together. Their
/// scores fit in `ATTENTION_BATCH`, and either all of them choose among the blocks
/// of tokens or none does. Those that choose have their rotations in one piece.
fn attention_batch(first: usize, rows: usize, ring: usize) -> usize {
    // The score and the weight of an entry take six bytes for each head.
    let fits = |count: usize| count * entries(first + count) <= ATTENTION_BATCH / 6 / HEADS as usize;
    let rows = match (ATTENDED as usize).checked_sub(first) {
        None | Some(0) => rows.min(PROMPT_ROWS).min(ring - first % ring),
        Some(left) => rows.min(left),
    };
    (1..=rows).rev().find(|&count| fits(count)).expect("the scores of a row fit")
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
            return Err(invalid(problem));
        }
        let same = |reader: &Reader| reader.width == options.width && reader.kernels.products.sets == options.sets;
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
        if session.broken {
            return Err(invalid("An earlier step of this session failed"));
        }
        if tokens.is_empty() || tokens.iter().any(|&token| token as usize >= self.kernels.vocabulary) {
            return Err(invalid("A prompt has at least one token, and each is in the vocabulary"));
        }
        let end = session.tokens as usize + tokens.len();
        self.prepare_prompt(options)?;
        self.settle(session)?;
        session.broken = true;

        let spans: Vec<_> = chunks(tokens.len(), options.width).into_iter()
            .map(|rows| Span { position: session.tokens as usize + rows.start, rows }).collect();
        let count = options.group.min(spans.len());
        let rows = spans.iter().map(|span| span.rows.len()).max().unwrap_or(0).next_multiple_of(64);
        let slots = self.store.slots();
        if options.borrow {
            let needed = Work::bytes(options, rows, count);
            let mut freed = 0;
            while freed < needed {
                // SAFETY: no command of this engine is running.
                freed += unsafe { self.store.release_chunk()? };
            }
        }
        let read = self.read_groups(session, tokens, options, &spans, rows, count, see);
        // SAFETY: `read_groups` waits for its commands, also after an error.
        let grown = unsafe { self.store.grow(slots) };
        let mut read = read?;
        grown?;
        for &token in tokens {
            session.window = session.window.then(token);
        }
        session.tokens = end as u32;
        session.broken = false;
        (read.tokens, read.chunks, read.total) = (tokens.len(), spans.len(), start.elapsed());
        Ok(read)
    }

    #[allow(clippy::too_many_arguments)] // One call, apart so that its memory goes back before the store grows.
    fn read_groups(
        &mut self, session: &mut Session, tokens: &[u32], options: &Options, spans: &[Span], rows: usize, count: usize,
        see: Option<(usize, &mut See<'_>)>,
    ) -> io::Result<Prompt> {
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
        let captures = self.settings.captures.len();
        let window = options.window.min(end).max(1);
        let kept = match captures {
            0 => None,
            _ => Some(self.device.buffer(window * captures * ROW * FLOAT)?.whole()),
        };
        let start = session.window;
        let Self { rows: table, kernels: own, reader, store, device, settings, .. } = self;
        let reader = reader.as_mut().expect("prepare_prompt makes it");
        if end > ATTENDED as usize {
            // Any rows that end where the prompt does take the most room.
            let rotations = &work.host[0][0].rotations;
            reader.choice.prepare(device, Seen::Prompt { first: end as u32 - 1, rows: 1, rotations })?;
        }
        let store = &*store;
        let groups: Vec<_> = spans.chunks(count).collect();
        let pass = Pass {
            own, kernels: &reader.kernels, choice: &reader.choice, store, device, settings, session,
            options, work: &work, addresses: device.buffer_of(&addresses)?.whole(), extents, end,
            kept: kept.as_ref().map(|view| (view, window)),
        };

        let mut read = Prompt { memory: work.memory, ..Prompt::default() };
        let (outcome, prepared, loaded) = std::thread::scope(|scope| {
            let (freed, free) = channel();
            let (prepare, preparations) = channel();
            let (ask, jobs) = channel();
            let (done, used) = channel();
            let (arrive, arrivals) = channel();
            let (host, rooms, groups) = (&work.host, &work.rooms, &groups);
            let preparing = scope.spawn(move || prepare_groups(table, tokens, start, groups, host, options.width, &free, &prepare));
            let files = store.files();
            let loading = scope.spawn(move || load_experts(files, rooms, &jobs, &used, &arrive));
            // This drops the ends of the channels, and then the threads end too.
            let outcome = pass.run(groups, Links { freed, preparations, ask, done, arrivals }, see, &mut read);
            (outcome, preparing.join().expect("the preparation does not panic"), loading.join().expect("the reads do not panic"))
        });
        read.memory += reader.choice.bytes();
        reader.choice.release();
        // An error of a thread is the cause of the one that the pass saw.
        let (prepared, loaded) = (prepared?, loaded?);
        let mut times = outcome?;
        (read.ngram_reads, read.fetching) = (prepared.count, prepared.time);
        (read.reads, read.reading) = (loaded.count, loaded.time);
        times.extend(prepared.times);
        times.extend(loaded.times);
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
        Ok(read)
    }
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

/// Fills a set for each group, once the commands that read it have ended.
#[allow(clippy::too_many_arguments)] // The operands of one thread.
fn prepare_groups(
    table: &mut RowStore, tokens: &[u32], mut window: Window, groups: &[&[Span]], host: &[Vec<HostRows>], width: usize,
    free: &Receiver<Vec<Running>>, prepared: &Sender<Prepared>,
) -> io::Result<Measured> {
    let mut measured = Measured::default();
    let ring = ring(width);
    for (index, group) in groups.iter().enumerate() {
        if index >= host.len() {
            let Ok(commands) = free.recv() else { return Ok(measured) };
            for command in commands {
                measured.times.push(command.wait()?);
            }
        }
        let set = index % host.len();
        for (span, rows) in group.iter().zip(&host[set]) {
            // SAFETY: the commands that read the set have ended, here and below.
            unsafe { rows.tokens.write(0, &tokens[span.rows.clone()]) };
        }
        if prepared.send(Prepared::Tokens(set)).is_err() {
            return Ok(measured);
        }
        let start = Instant::now();
        for (span, rows) in group.iter().zip(&host[set]) {
            let windows: Vec<_> = tokens[span.rows.clone()].iter().map(|&token| {
                window = window.then(token);
                window
            }).collect();
            let packed = rows.packed.part(0, windows.len() * TOKEN_BYTES)?;
            // SAFETY: as above.
            measured.count += table.fetch(&windows, unsafe { packed.bytes_mut() })?.read;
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
            return Ok(measured);
        }
    }
    // The sets that are left end with the pass.
    while let Ok(commands) = free.recv() {
        for command in commands {
            measured.times.push(command.wait()?);
        }
    }
    Ok(measured)
}

/// Reads the experts of each job into the next room, once the commands that read
/// that room have ended.
fn load_experts(
    files: &ExpertFiles, rooms: &[Buffer], jobs: &Receiver<Job>, used: &Receiver<Running>, arrived: &Sender<()>,
) -> io::Result<Measured> {
    let mut measured = Measured::default();
    for (index, Job(keys)) in jobs.iter().enumerate() {
        if index >= rooms.len() {
            let Ok(command) = used.recv() else { return Ok(measured) };
            measured.times.push(command.wait()?);
        }
        let start = Instant::now();
        // SAFETY: the room has `ROOM` places, starts on a page, and no command reads it now.
        unsafe { files.read(&keys, rooms[index % rooms.len()].whole().bytes_mut().as_mut_ptr())? };
        measured.time += start.elapsed();
        measured.count += keys.len();
        if arrived.send(()).is_err() {
            break;
        }
    }
    while let Ok(command) = used.recv() {
        measured.times.push(command.wait()?);
    }
    Ok(measured)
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
    choice: &'a BlockChoice,
    store: &'a Slots,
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
}

impl Pass<'_> {
    /// Returns once every command has ended, also after an error. Those that a
    /// thread waits for have ended when it joins.
    fn run(
        &self, groups: &[&[Span]], links: Links, mut see: Option<(usize, &mut See<'_>)>, read: &mut Prompt,
    ) -> io::Result<Vec<Times>> {
        let mut commands = Vec::new();
        let encoded = groups.iter().try_for_each(|group| {
            // The device keeps few commands, and those that ended hold memory.
            self.group(group, &links, &mut see, &mut commands, read)
        });
        drop(links);
        let times: io::Result<Vec<_>> = commands.into_iter().map(Running::wait).collect::<Vec<_>>().into_iter().collect();
        encoded.and(times)
    }

    fn group(
        &self, group: &[Span], links: &Links, see: &mut Option<(usize, &mut See<'_>)>, commands: &mut Vec<Running>, read: &mut Prompt,
    ) -> io::Result<()> {
        let Prepared::Tokens(set) = wait_for(&links.preparations, &mut read.waiting)? else {
            unreachable!("the tokens of a group come first")
        };
        let host = &self.work.host[set];
        let blocks = self.own.blocks.len();
        // The rows after the last mixer serve only the scores.
        let routed_blocks = if see.is_some() { blocks } else { blocks - 1 };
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
            let first = commands.len();
            for (index, span) in group.iter().enumerate() {
                let mut command = self.device.command()?;
                self.mixer(&mut command, block, span, &self.work.chunks[index], &host[index], routes)?;
                commands.push(command.commit());
            }
            if !routes {
                // The last commands that read this set.
                let _ = links.freed.send(commands.split_off(first));
                break;
            }
            if ahead {
                self.experts(block, group, None, links, commands, read)?;
            } else {
                let start = Instant::now();
                // The residents run while the host waits for the routes and reads.
                self.part(block, group, true, None, commands)?;
                let mut later = commands.split_off(first);
                let residents = later.pop().expect("the part of the residents came last");
                commands.push(residents);
                // All of them end, also when one fails.
                later.into_iter().map(Running::wait).collect::<Vec<_>>().into_iter().collect::<io::Result<Vec<_>>>()?;
                let mut used = [false; EXPERTS as usize];
                for (chunk, span) in self.work.chunks.iter().zip(group) {
                    // SAFETY: the commands that write the routes have ended.
                    let chosen = unsafe { chunk.chosen.read::<u16>(0, span.rows.len() * USED) };
                    chosen.into_iter().for_each(|expert| used[usize::from(expert)] = true);
                }
                read.waiting += start.elapsed();
                self.ask(block, Some(&used), &links.ask);
                self.experts(block, group, Some(&used), links, commands, read)?;
            }
        }
        if let Some((from, see)) = see {
            let first = commands.len();
            for (span, chunk) in group.iter().zip(&self.work.chunks) {
                self.scores(span, chunk, *from, *see)?;
            }
            let _ = links.freed.send(commands.split_off(first));
        }
        Ok(())
    }

    /// The absent experts of a block, a room after another. `used` leaves out the others.
    fn absent(&self, block: usize, used: Option<&[bool; EXPERTS as usize]>) -> Vec<Vec<u32>> {
        let first = block as u32 * EXPERTS as u32;
        let absent: Vec<_> = (0..EXPERTS as u32)
            .filter(|&expert| used.is_none_or(|used| used[expert as usize]) && self.store.slot_of(first + expert).is_none())
            .map(|expert| first + expert).collect();
        absent.chunks(ROOM).map(<[u32]>::to_vec).collect()
    }

    fn ask(&self, block: usize, used: Option<&[bool; EXPERTS as usize]>, jobs: &Sender<Job>) {
        for keys in self.absent(block, used) {
            // If the thread is gone, the arrival that never comes tells it.
            let _ = jobs.send(Job(keys));
        }
    }

    /// Runs the rooms of a block as they arrive. Without `used` the experts of the
    /// store have not run yet, and go with the first room if it is there already.
    fn experts(
        &self, block: usize, group: &[Span], used: Option<&[bool; EXPERTS as usize]>, links: &Links,
        commands: &mut Vec<Running>, read: &mut Prompt,
    ) -> io::Result<()> {
        let rooms = self.absent(block, used);
        let mut stored = used.is_none();
        for keys in &rooms {
            let arrived = match links.arrivals.try_recv() {
                Ok(()) => true,
                Err(TryRecvError::Empty) => false,
                Err(TryRecvError::Disconnected) => return Err(io::Error::other("The reads of the experts ended early")),
            };
            if !arrived {
                if stored {
                    self.part(block, group, true, None, commands)?;
                    stored = false;
                }
                wait_for(&links.arrivals, &mut read.waiting)?;
            }
            let room = read.reads % self.work.rooms.len();
            read.reads += 1;
            self.part(block, group, stored, Some((room, keys)), commands)?;
            stored = false;
            let _ = links.done.send(commands.pop().expect("the part is the last command"));
        }
        if stored {
            self.part(block, group, true, None, commands)?;
        }
        Ok(())
    }

    /// Commits the experts of the store, those of a room, or both, for every chunk.
    fn part(
        &self, block: usize, group: &[Span], stored: bool, room: Option<(usize, &Vec<u32>)>, commands: &mut Vec<Running>,
    ) -> io::Result<()> {
        let first = block as u32 * EXPERTS as u32;
        let slots = std::array::from_fn(|expert| self.store.slot_of(first + expert as u32));
        let placed: Vec<_> = room.iter().flat_map(|(_, keys)| *keys)
            .map(|&key| ((key - first) as usize, self.store.place(key))).collect();
        let part = Part::new(stored, stored.then_some(&slots), &placed);
        let staged = self.work.rooms[room.map_or(0, |(room, _)| room)].whole();
        let kernels = self.kernels;
        let Scratch { hidden, outputs, .. } = &self.work.scratch;
        let store = self.store.chunks();
        let pairs = kernels.pairs.whole();
        let mut command = self.device.command()?;
        for (index, (span, chunk)) in group.iter().zip(&self.work.chunks).enumerate() {
            let rows = span.rows.len();
            let words = part.words(rows);
            if index > 0 {
                command.barrier();
            }
            command.dispatch(&kernels.tiles, &[&chunk.firsts, &chunk.work], &words, 1);
            command.barrier();
            let kinds = [(0, stored), (1, room.is_some())];
            let groups = |kind: usize, product: usize| chunk.work.part((2 * kind + product) * 12, 12);
            for (kind, _) in kinds.into_iter().filter(|(_, runs)| *runs) {
                let views = [&store, &staged, &chunk.input, &chunk.routes, &chunk.work, hidden, &pairs];
                command.dispatch_indirect(&kernels.passes[kind].inputs, &views, &words, &groups(kind, 0)?);
            }
            command.barrier();
            for (kind, _) in kinds.into_iter().filter(|(_, runs)| *runs) {
                let views = [&store, &staged, hidden, &chunk.routes, &chunk.work, outputs];
                command.dispatch_indirect(&kernels.passes[kind].outputs, &views, &words, &groups(kind, 1)?);
            }
            command.barrier();
            command.dispatch(&kernels.sum, &[&chunk.chosen, &chunk.routed, outputs, &chunk.output], &words, rows);
        }
        commands.push(command.commit());
        Ok(())
    }

    /// Everything of a block before its routed experts, for one chunk.
    fn mixer(&self, command: &mut Command, block: usize, span: &Span, chunk: &Chunk, host: &HostRows, routes: bool) -> io::Result<()> {
        let rows = span.rows.len();
        let own = &self.own.blocks[block];
        let scratch = &self.work.scratch;
        // The output of the block before waits in the chunk.
        let mut waiting = block > 0;
        if block == 0 {
            self.own.embedding.encode(command, &self.own.embedding_matrix, &host.tokens, &chunk.streams, rows);
            command.barrier();
        }
        if block == NGRAM_BLOCK {
            self.norm(command, None, chunk, Some((&chunk.output, &chunk.weights)), rows);
            waiting = false;
            self.ngram(command, chunk, host, rows)?;
        }

        let added = waiting.then_some((&chunk.output, &chunk.weights));
        self.mix(command, &own.mixer_mix, chunk, added, &scratch.weights, &scratch.mixed, rows)?;
        if let Some(capture) = self.settings.captures.iter().position(|&before| before + 1 == block) {
            self.capture(command, capture, span);
        }
        match &own.mixer {
            Mix::Recurrent { index, projection, gates, weights, output } => {
                self.product(command, projection.into(), &scratch.mixed, &scratch.projected, rows);
                self.product(command, gates.into(), &scratch.mixed, &scratch.state_gates, rows);
                command.barrier();
                self.recurrent(command, *index, weights, span);
                self.product(command, output.into(), &scratch.state_output, &scratch.added, rows);
            }
            Mix::Attention { index, queries, keys, values, index_keys, index_queries, norms, output } => {
                for (matrix, output) in [
                    (queries, &scratch.queries), (keys, &scratch.keys), (values, &scratch.values), (index_keys, &scratch.index_keys),
                ] {
                    self.product(command, matrix.into(), &scratch.mixed, output, rows);
                }
                if routes && span.position + rows > ATTENDED as usize {
                    self.product(command, (&index_queries.0).into(), &scratch.mixed, &scratch.index_queries, rows);
                }
                command.barrier();
                self.attention(command, *index, norms, &index_queries.1, span, host, routes)?;
                if !routes {
                    return Ok(());
                }
                self.product(command, output.into(), &scratch.attended, &scratch.added, rows);
            }
        }
        if !routes {
            return Ok(());
        }
        command.barrier();
        self.mix(command, &own.expert_mix, chunk, Some((&scratch.added, &scratch.weights)), &chunk.weights, &chunk.input, rows)?;
        self.route(command, &own.experts, chunk, rows);
        Ok(())
    }

    fn product(&self, command: &mut Command, matrix: Operand<'_>, input: &View, output: &View, rows: usize) {
        self.kernels.products.encode(command, matrix, input, output, Stored::Float, rows);
    }

    /// Adds a waiting output into the streams, and norms them if `norm` has weights.
    fn norm(&self, command: &mut Command, norm: Option<&View>, chunk: &Chunk, waiting: Option<(&View, &View)>, rows: usize) {
        let scratch = &self.work.scratch;
        let (output, weights) = waiting.unwrap_or((&chunk.output, &chunk.weights));
        command.dispatch(
            &self.kernels.norm,
            &[&chunk.streams, output, weights, norm.unwrap_or(&chunk.streams), &scratch.normed, &scratch.scales],
            &[u32::from(waiting.is_some()), u32::from(norm.is_some())], rows * STREAMS as usize,
        );
        command.barrier();
    }

    /// Mixes the streams into `Scratch::exact` and `mixed`, after the output that waits.
    #[allow(clippy::too_many_arguments)] // The operands of one mix.
    fn mix(
        &self, command: &mut Command, mix: &MixWeights, chunk: &Chunk, waiting: Option<(&View, &View)>, weights: &View, mixed: &View,
        rows: usize,
    ) -> io::Result<()> {
        let (kernels, scratch) = (self.kernels, &self.work.scratch);
        let operand = |shape, view| Operand { shape, view, arranged: true };
        self.norm(command, Some(&mix.norm), chunk, waiting, rows);
        self.product(command, operand(mix.down_shape, &mix.down), &scratch.normed, &scratch.down, rows);
        command.barrier();
        command.dispatch(&kernels.low, &[&scratch.down, &scratch.low, weights], &[mix.down_shape.outputs as u32], rows);
        command.barrier();
        kernels.products.encode(command, operand(mix.up_shape, &mix.up), &scratch.low, &scratch.gates, Stored::Half, rows);
        command.barrier();
        let views = [&chunk.streams, &scratch.scales, &mix.norm, &scratch.gates, &scratch.exact, mixed];
        command.dispatch::<u32>(&kernels.mix, &views, &[], rows);
        command.barrier();
        Ok(())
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
            let constants = [span.position, skipped, self.settings.captures.len(), capture, held].map(|value| value as u32);
            command.dispatch(&self.kernels.capture, &[&self.work.scratch.exact, view], &constants, rows - skipped);
        }
    }

    fn ngram(&self, command: &mut Command, chunk: &Chunk, host: &HostRows, rows: usize) -> io::Result<()> {
        let Work { scratch, ngram_values, ngram_factors, ngram_slots, .. } = self.work;
        let (stage, tensors) = (&self.own.ngram, &self.own.ngram_tensors);
        let state = NgramState::chunk(
            [&host.packed, ngram_slots, &scratch.embedded, &scratch.ngram_keys, ngram_values, ngram_factors], rows,
        );
        stage.decode(command, &state, rows);
        command.barrier();
        self.round(command, &scratch.embedded, &scratch.ngram_input, rows * ROW);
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

    /// Rounds `values` values to BF16.
    fn round(&self, command: &mut Command, from: &View, to: &View, values: usize) {
        command.dispatch::<u32>(&self.kernels.round, &[from, to], &[], values.div_ceil(4 * 256));
    }

    fn recurrent(&self, command: &mut Command, index: usize, weights: &recurrent::Weights, span: &Span) {
        let scratch = &self.work.scratch;
        let memory = &self.session.memory;
        let (state, tape) = (memory.state(index), memory.tape(index));
        let rows = span.rows.len();
        // Each chunk leaves its last rows in the first places.
        let (last, empty) = if span.rows.start == 0 { self.session.tape.last() } else { ([0, 1, 2], false) };
        let constants = [rows as u32, empty.into(), last[0].into(), last[1].into(), last[2].into()];
        let [inputs, scan, outputs, keep] = &self.kernels.recurrent;
        let Scratch { projected, state_gates, state_queries, state_keys, state_values, state_factors, state_output, .. } = scratch;
        command.dispatch(inputs, &[
            &tape, projected, state_gates, &weights.convolution, &weights.a, &weights.bias,
            state_queries, state_keys, state_values, state_factors,
        ], &constants, rows * 16);
        command.barrier();
        command.dispatch(scan, &[&state, state_queries, state_keys, state_values, state_factors], &constants, 32);
        command.dispatch(keep, &[&tape, projected], &constants, 8);
        command.barrier();
        command.dispatch::<u32>(outputs, &[state_values, projected, &weights.norm, state_output], &[], rows * 32);
        command.barrier();
    }

    /// Stores the keys and values of the chunk. With `attends` each row then reads
    /// what it sees.
    #[allow(clippy::too_many_arguments)] // The operands of one attention.
    fn attention(
        &self, command: &mut Command, block: usize, norms: &[View; 3], index_query_norm: &View, span: &Span, host: &HostRows, attends: bool,
    ) -> io::Result<()> {
        assert!(block < ATTENTION_BLOCKS);
        let (kernels, scratch) = (self.kernels, &self.work.scratch);
        let Scratch { queries, keys, values, index_keys, index_queries, rotated, rounded, scores, entry_weights, attended, .. } = scratch;
        let (rows, position) = (span.rows.len(), span.position);
        let extent = position / crate::memory::EXTENT_TOKENS as usize;
        let next = (extent + 1).min(self.extents.len() - 1);
        let cache = &self.session.cache;
        let open = cache.open(block)?;
        command.dispatch(&kernels.store, &[
            queries, keys, values, &norms[0], &norms[1], &norms[2], &host.rotations, index_keys, &open,
            rotated, index_keys, &self.extents[extent], &self.extents[next],
        ], &[block as u32, position as u32], rows * (HEADS + 2 * KV_HEADS + 1) as usize);
        command.barrier();
        command.dispatch(&kernels.open, &[index_keys, &open], &[position as u32, rows as u32], 8);
        if !attends {
            return Ok(());
        }
        self.round(command, rotated, rounded, rows * OUTPUT_WIDTH);
        command.barrier();

        let ring = ring(self.options.width);
        let mut first = 0;
        while first < rows {
            let start = position + first;
            let count = attention_batch(start, rows - first, ring);
            let from = |view: &View, bytes: usize| view.part(first * bytes, count * bytes);
            let chosen = start >= ATTENDED as usize;
            if chosen {
                let rotations = host.rotations.part(start % ring * ROTATION * FLOAT, count * ROTATION * FLOAT)?;
                let seen = Seen::Prompt { first: start as u32, rows: count, rotations: &rotations };
                let index_queries = from(index_queries, INDEX_QUERY_WIDTH * FLOAT)?;
                self.choice.score(command, cache, block, seen, &index_queries, [index_query_norm, &norms[2]])?;
                command.barrier();
                self.choice.select(command, seen);
                command.barrier();
            }
            let pages = entries(start + count) / PAGE;
            let constants = [block, start, count, pages].map(|value| value as u32);
            let own = from(rounded, OUTPUT_WIDTH * ROUNDED)?;
            let gated = from(queries, QUERY_WIDTH * FLOAT)?;
            let output = from(attended, OUTPUT_WIDTH * ROUNDED)?;
            let Attend { score, weigh, add } = &kernels.attend[usize::from(chosen)];
            // The lists come after the other views.
            let listed = |views: usize| views + usize::from(chosen);
            let lists = self.choice.lists();
            command.dispatch(score, &[&self.addresses, &own, scores, lists][..listed(3)], &constants, (count * 2 * pages).div_ceil(8));
            command.barrier();
            command.dispatch(weigh, &[&self.addresses, scores, entry_weights, lists][..listed(3)], &constants, count * HEADS as usize);
            command.barrier();
            command.dispatch(add, &[&self.addresses, entry_weights, &gated, &output, lists][..listed(4)], &constants, count * 2);
            command.barrier();
            first += count;
        }
        Ok(())
    }

    /// Chooses the experts of each row, sorts them, and runs the shared expert.
    fn route(&self, command: &mut Command, experts: &Matrices, chunk: &Chunk, rows: usize) {
        let (kernels, scratch) = (self.kernels, &self.work.scratch);
        let Scratch { exact, router_scores, shared_gate, shared_up, shared_hidden, .. } = scratch;
        let count = [rows as u32];
        let shared = |view, inputs, outputs| Operand { shape: shared_shape(inputs, outputs), view, arranged: false };
        let tiles = rows.div_ceil(8) * SCORES;
        command.dispatch(&kernels.route, &[&experts.router, &experts.shared_router, exact, router_scores], &count, tiles.div_ceil(8));
        self.product(command, shared(&experts.shared_gate, ROW, INNER), &chunk.input, shared_gate, rows);
        self.product(command, shared(&experts.shared_up, ROW, INNER), &chunk.input, shared_up, rows);
        command.barrier();
        command.dispatch(&kernels.choose, &[router_scores, &chunk.chosen, &chunk.routed], &count, rows.div_ceil(8));
        command.dispatch::<u32>(&kernels.activate, &[shared_gate, shared_up, shared_hidden], &[], rows);
        command.barrier();
        command.dispatch(&kernels.sort, &[&chunk.chosen, &chunk.firsts, &chunk.routes], &count, 1);
        self.product(command, shared(&experts.shared_down, INNER, ROW), shared_hidden, &chunk.output, rows);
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
        let waiting = Some((&chunk.output, &chunk.weights));
        self.mix(&mut command, &self.own.output_mix, chunk, waiting, &scratch.weights, &scratch.mixed, rows)?;
        command.commit().wait()?;
        for first in (skipped..rows).step_by(MOST_ROWS) {
            let count = MOST_ROWS.min(rows - first);
            let hidden = scratch.exact.part(first * ROW * FLOAT, count * ROW * FLOAT)?;
            let mut command = self.device.command()?;
            let input = Rows { view: &hidden, stride: ROW };
            self.own.head.encode_scores(&mut command, &self.own.products, &self.own.head_matrix, input, count);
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
