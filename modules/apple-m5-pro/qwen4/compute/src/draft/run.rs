//! The run of the draft on the device.

use super::links::Links;
use super::list::{List, Span, LISTED, NOBODY};
use super::pack::{pack_tile, packed_bytes, round_bf16, widen, GROUP, TILE};
use super::sizes::{split_bytes, Window, Work, ALIGNMENT, ROPE_ROWS, STEP_WORDS, TILES};
use super::{
    Folder, Sizes, Vocabulary, ATTENTION, BLOCK, CANDIDATES, DYNAMIC, HEAD, HEADS, INNER, KV,
    KV_HEADS, LEVELS, MOST_ROWS, QKV, RANK, SOURCE, WIDTH, WINDOW,
};
use crate::decode::Format;
use crate::embedding::Table;
use crate::metal::{Buffer, Command, Device, Pipeline, Running, View};
use crate::qwen4::VOCABULARY;
use std::borrow::Cow;
use std::io;
use std::ops::Range;
use std::sync::Mutex;

const F32: usize = size_of::<f32>();
const PACKERS: usize = 8;
/// Bytes of a row of the head.
const HEAD_ROW: usize = WIDTH / Format::Q6_K.block_values() * Format::Q6_K.block_bytes();
/// Output columns that a threadgroup of a product computes.
const PART: usize = 2 * TILE;

/// Choices of the kernels, which `kernels.metal` lists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tuning {
    pub window: Window,
    /// Threadgroups that share the window in the matrix units.
    pub parts: usize,
    pub step_columns: usize,
    pub pieces: usize,
    pub gate_pieces: usize,
    /// Tiles of a threadgroup in the products that end with their rows.
    pub row_tiles: usize,
    pub head_pieces: usize,
    /// Whether a run reads the two low bits of the head's codes. Without them it reads
    /// 30% fewer bytes of it, and the scores are estimates.
    pub low_bits: bool,
    pub remainder: bool,
    /// Whether the two tables that link the guesses stay in their file. The host then
    /// scores the links after a run.
    pub stream_books: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            window: Window::default(),
            parts: 8,
            step_columns: 32,
            pieces: 8,
            gate_pieces: 4,
            row_tiles: 1,
            head_pieces: 4,
            low_bits: true,
            remainder: true,
            stream_books: false,
        }
    }
}

/// What the host knows before a run.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    /// The last token of the text, which the target has not read yet.
    pub token: u32,
    /// The tokens before it.
    pub known: usize,
    /// The captured rows that join the window, in the order of the text. They are
    /// those of the last tokens before `token`, and earlier runs gave the rest.
    pub rows: &'a [u32],
    /// 0 gives the odds at temperature 1.
    pub temperature: f32,
    /// The share of the odds that stays, best candidates first. 1 keeps all.
    pub cut: f32,
}

/// The candidates of a run.
#[derive(Debug, Clone)]
pub struct Guesses {
    /// By level, the best by the head's score first.
    pub ids: [[u32; CANDIDATES]; LEVELS],
    pub scores: [[f32; CANDIDATES]; LEVELS],
    /// [level][candidate of the level before][candidate]: the score after that
    /// candidate, and its odds. The first level has place 0 only. With the links scored
    /// by the host there are no odds.
    pub table: Vec<f32>,
    pub odds: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
enum Kernel {
    Rows,
    GateUp,
    Gather,
    List,
    Context,
    Store,
    Attention,
    AttentionOut,
    Convolve,
    CloseAttention,
    CloseFeedForward,
    Head,
    Select,
    Follow,
    Turn,
}

/// The threadgroups of a dispatch.
#[derive(Debug, Clone, Copy)]
enum Groups {
    Fixed(usize),
    /// For each row that joins the window.
    Row,
    /// For each eight of them.
    Block(usize),
    /// For each 32 rows of the head.
    HeadTile,
}

#[derive(Debug)]
struct Planned {
    name: &'static str,
    kernel: Kernel,
    views: Vec<View>,
    constants: Vec<u32>,
    groups: Groups,
}

/// One dispatch of a run, for a program that times them one by one.
#[derive(Debug, Clone)]
pub struct Dispatch<'a> {
    pub name: &'static str,
    /// Whether it only adds rows to the window.
    pub window: bool,
    pipeline: &'a Pipeline,
    views: Cow<'a, [View]>,
    captures: Option<&'a View>,
    constants: Cow<'a, [u32]>,
    groups: usize,
}

impl Dispatch<'_> {
    pub fn encode(&self, command: &mut Command) {
        let views: Vec<_> = self.captures.into_iter().chain(self.views.iter()).collect();
        command.dispatch(self.pipeline, &views, &self.constants, self.groups);
    }
}

fn encode(command: &mut Command, plan: &[Vec<Dispatch<'_>>]) {
    for (level, dispatches) in plan.iter().enumerate() {
        if level > 0 {
            command.barrier();
        }
        for dispatch in dispatches {
            dispatch.encode(command);
        }
    }
}

#[derive(Debug)]
enum Books {
    /// The table by the token before, and then the one by the token after.
    Resident(Buffer),
    Streamed(Box<Mutex<Links>>),
}

/// A loaded draft with the state of one sequence.
#[derive(Debug)]
pub struct Draft {
    pipelines: Vec<Pipeline>,
    /// Dispatches that may run at the same time, in the order of a run.
    plan: Vec<Vec<Planned>>,
    work: Vec<View>,
    books: Books,
    /// The rows that the last products of a run read, with their norms.
    last: View,
    embedding: Table,
    list: List,
    /// The weights of the first norm.
    first_norm: Vec<f32>,
    /// The position that each row of the rotation table holds.
    turned: [Option<usize>; ROPE_ROWS],
    frequencies: [f32; HEAD / 2],
    epsilon: f32,
    targets: usize,
    /// The positions whose rows are in the window, without a gap.
    held: Range<usize>,
    /// The places of the window that the block's own rows take from the oldest tokens. A
    /// text that goes back does not find those again.
    taken: usize,
}

impl Draft {
    /// `embedding` is that of the target.
    /// `head` is its `output.weight` in that of `output::parts`, which it
    /// has to have before the first run.
    pub fn load(
        device: &Device,
        folder: &Folder,
        embedding: &Table,
        head: &View,
        tuning: Tuning,
    ) -> io::Result<Self> {
        let sizes = Sizes::new(folder, tuning.window);
        let weights = Weights::load(device, folder, &sizes)?;
        let (cache, listed) = (device.buffer(sizes.cache)?, device.buffer(sizes.listed)?);
        let books = if tuning.stream_books {
            Books::Streamed(Box::new(Mutex::new(Links::open(folder)?)))
        } else {
            let (books, half) = (device.buffer(sizes.books)?, sizes.books / 2);
            for (index, name) in ["predecessor_codebook", "successor_codebook"]
                .iter()
                .enumerate()
            {
                let view = books.view(index * half, half)?;
                // SAFETY: no command uses the new buffer yet.
                folder.fill(&format!("candidate_selector.{name}"), unsafe {
                    view.bytes_mut()
                })?;
            }
            Books::Resident(books)
        };
        let memory = device.buffer(sizes.work)?;
        let mut end = 0;
        let work = Work::ALL
            .iter()
            .map(|part| {
                let bytes = part.bytes(folder.layers, folder.targets.len());
                let view = memory.view(end, bytes);
                end += bytes.next_multiple_of(ALIGNMENT);
                view
            })
            .collect::<io::Result<Vec<_>>>()?;

        let mut draft = Self {
            pipelines: pipelines(device, folder, head.length() / HEAD_ROW, tuning)?,
            plan: Vec::new(),
            last: work[Work::InputA as usize].clone(),
            work,
            books,
            embedding: embedding.clone(),
            list: List::default(),
            first_norm: weights.first_norm.clone(),
            turned: [None; ROPE_ROWS],
            frequencies: std::array::from_fn(|i| {
                let power = f64::from(folder.theta).powf(i as f64 / (HEAD / 2) as f64) as f32;
                1.0 / power
            }),
            epsilon: folder.epsilon,
            targets: folder.targets.len(),
            held: 0..0,
            taken: if tuning.window.in_matrix_units() {
                BLOCK
            } else {
                0
            },
        };
        (draft.plan, draft.last) = draft.plan(
            folder.layers,
            &weights,
            head,
            &listed.whole(),
            &cache,
            tuning,
        )?;
        // The rows of the guesses begin with the same token in every run.
        for row in 1..BLOCK {
            // SAFETY: no command uses the new buffers yet.
            unsafe { draft.open_row(row, folder.mask)? };
        }
        // SAFETY: as above.
        unsafe { draft.write_list() };
        Ok(draft)
    }

    fn at(&self, part: Work) -> View {
        self.work[part as usize].clone()
    }

    fn plan(
        &self,
        layers: usize,
        weights: &Weights,
        head: &View,
        listed: &View,
        cache: &Buffer,
        tuning: Tuning,
    ) -> io::Result<(Vec<Vec<Planned>>, View)> {
        let one = |name, kernel, views: Vec<View>, constants: Vec<u32>, groups| Planned {
            name,
            kernel,
            views,
            constants,
            groups,
        };
        let rows =
            |name, matrix: &View, split: View, output: View, outputs: usize, context: bool| {
                let groups = outputs / (TILE * tuning.row_tiles);
                let groups = if context {
                    Groups::Block(groups)
                } else {
                    Groups::Fixed(groups)
                };
                let views = vec![matrix.clone(), split, output, self.at(Work::Step)];
                one(
                    name,
                    Kernel::Rows,
                    views,
                    vec![outputs as u32, u32::from(context)],
                    groups,
                )
            };
        let (step, rope) = (self.at(Work::Step), self.at(Work::Rope));
        let stream_bytes = BLOCK * WIDTH * F32;
        let open = self.at(Work::Open);
        let (mut stream, mut input) = (
            open.part(0, stream_bytes)?,
            open.part(stream_bytes, split_bytes(WIDTH))?,
        );
        let mut spare = [self.at(Work::InputA), self.at(Work::InputB)];

        // The rows that join the window go beside the first steps of the first layer.
        let mut beside = Vec::new();
        beside.push(vec![one(
            "gather",
            Kernel::Gather,
            vec![self.at(Work::Captures), step.clone()],
            vec![],
            Groups::Row,
        )]);
        beside.push(vec![one(
            "context",
            Kernel::Context,
            vec![
                weights.context.clone(),
                self.at(Work::Captures),
                self.at(Work::Context),
                weights.context_norm.clone(),
                step.clone(),
            ],
            vec![],
            Groups::Block(WIDTH / PART),
        )]);
        beside.push(
            weights
                .layers
                .iter()
                .enumerate()
                .map(|(layer, own)| {
                    let bytes = MOST_ROWS * KV * F32;
                    let output = self.at(Work::ContextKv).part(layer * bytes, bytes)?;
                    let skipped = packed_bytes(ATTENTION, WIDTH);
                    let matrix = own.qkv.part(skipped, own.qkv.length() - skipped)?;
                    Ok(rows(
                        "context keys, values",
                        &matrix,
                        self.at(Work::Context),
                        output,
                        KV,
                        true,
                    ))
                })
                .collect::<io::Result<_>>()?,
        );
        beside.push(vec![one(
            "window",
            Kernel::Store,
            vec![
                self.at(Work::ContextKv),
                self.at(Work::Context),
                weights.head_norms.clone(),
                rope.clone(),
                cache.whole(),
                step.clone(),
            ],
            vec![],
            Groups::Row,
        )]);

        let mut plan = Vec::new();
        let (middle, dynamic) = (self.at(Work::Middle), self.at(Work::Dynamic));
        for (layer, own) in weights.layers.iter().enumerate() {
            let cache_bytes = cache.length() / layers;
            for (part, half) in own.halves.iter().enumerate() {
                plan.push(vec![rows(
                    "convolution weights",
                    &half.dynamic,
                    input.clone(),
                    dynamic.clone(),
                    DYNAMIC,
                    false,
                )]);
                plan.push(vec![one(
                    "convolution",
                    Kernel::Convolve,
                    vec![
                        input.clone(),
                        dynamic.clone(),
                        half.taps.clone(),
                        middle.clone(),
                        step.clone(),
                    ],
                    vec![],
                    Groups::Fixed(WIDTH / PART),
                )]);
                let (kernel, name, last_input) = if part == 0 {
                    plan.push(vec![rows(
                        "queries, keys, values",
                        &own.qkv,
                        middle.clone(),
                        self.at(Work::Qkv),
                        QKV,
                        false,
                    )]);
                    let turned =
                        [self.at(Work::Qkv), own.head_norms.clone(), rope.clone()].into_iter();
                    let own_cache = cache.view(layer * cache_bytes, cache_bytes)?;
                    let sums = [self.at(Work::Partial), self.at(Work::Marks), step.clone()];
                    if tuning.window.in_matrix_units() {
                        // Beside the store of the rows that join, which takes other slots.
                        plan.push(vec![one(
                            "queries turned",
                            Kernel::Turn,
                            turned
                                .chain([own_cache.clone(), self.at(Work::Queries), step.clone()])
                                .collect(),
                            vec![],
                            Groups::Fixed(KV_HEADS * BLOCK),
                        )]);
                        let views = [self.at(Work::Queries), own_cache]
                            .into_iter()
                            .chain(sums)
                            .collect();
                        let groups = Groups::Fixed(KV_HEADS * BLOCK / 2 * tuning.parts);
                        plan.push(vec![one(
                            "attention",
                            Kernel::Attention,
                            views,
                            vec![],
                            groups,
                        )]);
                    } else {
                        if layer == 0 {
                            // Attention waits for the window.
                            plan.push(Vec::new());
                        }
                        let views = turned.chain([own_cache]).chain(sums).collect();
                        plan.push(vec![one(
                            "attention",
                            Kernel::Attention,
                            views,
                            vec![],
                            Groups::Fixed(HEADS / 4 * TILES),
                        )]);
                    }
                    plan.push(vec![one(
                        "attention, joined",
                        Kernel::AttentionOut,
                        vec![self.at(Work::Partial), self.at(Work::Marks), middle.clone()],
                        vec![],
                        Groups::Fixed(ATTENTION / PART),
                    )]);
                    (Kernel::CloseAttention, "attention output", middle.clone())
                } else {
                    plan.push(vec![one(
                        "gate and up",
                        Kernel::GateUp,
                        vec![own.gate_up.clone(), middle.clone(), self.at(Work::Hidden)],
                        vec![],
                        Groups::Fixed(INNER / PART),
                    )]);
                    (Kernel::CloseFeedForward, "down", self.at(Work::Hidden))
                };
                let output = self.at(Work::Stream);
                plan.push(vec![one(
                    name,
                    kernel,
                    vec![
                        half.output.clone(),
                        last_input,
                        input.clone(),
                        dynamic.clone(),
                        half.taps.clone(),
                        half.next_norm.clone(),
                        stream,
                        output.clone(),
                        spare[0].clone(),
                        step.clone(),
                    ],
                    vec![],
                    Groups::Fixed(WIDTH / PART),
                )]);
                stream = output;
                input = spare[0].clone();
                spare.swap(0, 1);
            }
        }
        for (level, dispatches) in beside.into_iter().enumerate() {
            plan[level].extend(dispatches);
        }
        plan[0].push(one(
            "listed rows",
            Kernel::List,
            vec![head.clone(), listed.clone(), self.at(Work::Changed)],
            vec![],
            Groups::Fixed(LISTED / TILE),
        ));

        plan.push(vec![
            rows(
                "selector keys",
                &weights.keys,
                input.clone(),
                self.at(Work::Keys),
                RANK,
                false,
            ),
            one(
                "head",
                Kernel::Head,
                vec![
                    head.clone(),
                    input.clone(),
                    self.at(Work::Logits),
                    self.at(Work::TileBests),
                    step.clone(),
                    listed.clone(),
                    self.at(Work::Listed),
                ],
                vec![],
                Groups::HeadTile,
            ),
        ]);
        plan.push(vec![one(
            "best tokens",
            Kernel::Select,
            vec![
                self.at(Work::Logits),
                self.at(Work::TileBests),
                self.at(Work::Ids),
                self.at(Work::Scores),
                self.at(Work::Listed),
            ],
            vec![],
            Groups::Fixed(LEVELS),
        )]);
        if let Books::Resident(books) = &self.books {
            let half = books.length() / 2;
            plan.push(vec![one(
                "odds",
                Kernel::Follow,
                vec![
                    self.at(Work::Ids),
                    self.at(Work::Scores),
                    self.at(Work::Keys),
                    input.clone(),
                    books.view(0, half)?,
                    books.view(half, half)?,
                    self.at(Work::Table),
                    self.at(Work::Odds),
                    step,
                ],
                vec![],
                Groups::Fixed(LEVELS),
            )]);
        }
        Ok((plan, input))
    }

    /// The dispatches of a run that adds up to `most_rows` rows of `captures` to
    /// the window. `captures` holds rows in f32, the target's blocks one after
    /// the other. The dispatches of an inner list may run at the same time, and
    /// each list waits for the one before.
    pub fn dispatches<'a>(
        &'a self,
        captures: &'a View,
        most_rows: usize,
        span: impl Into<Span>,
    ) -> Vec<Vec<Dispatch<'a>>> {
        assert!(
            most_rows <= MOST_ROWS && most_rows * self.targets * WIDTH * F32 <= captures.length()
        );
        let Span {
            range,
            tiles: listed,
        } = span.into();
        assert!(listed <= LISTED / TILE);
        let leading = range.limit() / TILE as u32;
        let tiles = range.rows() / TILE + listed;
        self.plan
            .iter()
            .map(|level| {
                level
                    .iter()
                    .map(|own| {
                        let groups = match own.groups {
                            // Without a table nothing reads its rows. They stay to be copied.
                            _ if matches!(own.kernel, Kernel::List) && listed == 0 => 0,
                            Groups::Fixed(groups) => groups,
                            Groups::Row => most_rows,
                            Groups::Block(groups) => most_rows.div_ceil(BLOCK) * groups,
                            Groups::HeadTile => tiles,
                        };
                        Dispatch {
                            name: own.name,
                            window: matches!(own.groups, Groups::Row | Groups::Block(_)),
                            pipeline: &self.pipelines[own.kernel as usize],
                            views: own.views.as_slice().into(),
                            captures: matches!(own.kernel, Kernel::Gather).then_some(captures),
                            constants: match own.kernel {
                                Kernel::Head | Kernel::Select => {
                                    vec![tiles as u32, leading, listed as u32, Vocabulary::SPECIAL]
                                        .into()
                                }
                                _ => own.constants.as_slice().into(),
                            },
                            groups,
                        }
                    })
                    .filter(|dispatch| dispatch.groups > 0)
                    .collect()
            })
            .collect()
    }

    /// Adds a run to `command`. The first dispatches may run beside those already
    /// in it, and the run has its own barriers after them. `most_rows` is the most
    /// rows that the request can name, so a run can be encoded before they are
    /// known. `span` is that of the list, or the range of the request's text alone.
    pub fn encode(
        &self,
        command: &mut Command,
        captures: &View,
        most_rows: usize,
        span: impl Into<Span>,
    ) {
        encode(command, &self.dispatches(captures, most_rows, span));
    }

    /// As `encode`, but only adds the rows to the window and guesses nothing. A
    /// prompt gives its last rows this way, in the order of the text.
    pub fn encode_window(&self, command: &mut Command, captures: &View, most_rows: usize) {
        encode(command, &self.window_dispatches(captures, most_rows));
    }

    fn window_dispatches<'a>(
        &'a self,
        captures: &'a View,
        most_rows: usize,
    ) -> Vec<Vec<Dispatch<'a>>> {
        let mut plan = self.dispatches(captures, most_rows, Vocabulary::Narrow);
        plan.iter_mut()
            .for_each(|level| level.retain(|dispatch| dispatch.window));
        plan.retain(|level| !level.is_empty());
        plan
    }

    /// Adds any number of rows to the window and waits for them. `rows` are their places in
    /// `captures`, in the order of the text, and the last one is that of token `known`.
    /// Every `MOST_ROWS` of them take a command, and the device has the next one before it
    /// ends one: each has a step and angles of its own, about 1 MB for a whole window.
    ///
    /// # Safety
    /// No committed command of this draft is still running.
    pub unsafe fn read_window(
        &mut self,
        device: &Device,
        captures: &View,
        known: usize,
        rows: &[u32],
    ) -> io::Result<()> {
        assert!(rows.len() <= known);
        let table = ROPE_ROWS * HEAD * F32;
        // Two commands have the rows of one table.
        let tables = rows.len().div_ceil(ROPE_ROWS).max(1);
        let step_bytes = (STEP_WORDS * F32).next_multiple_of(ALIGNMENT);
        let memory = device.buffer(tables * (table + 2 * step_bytes))?;
        let mut running = Vec::new();
        let sent = rows
            .chunks(MOST_ROWS)
            .enumerate()
            .try_for_each(|(index, part)| {
                let first = known - rows.len() + index * MOST_ROWS;
                let step = memory.view(tables * table + index * step_bytes, STEP_WORDS * F32)?;
                let rope = memory.view(index / 2 * table, table)?;
                let words = self.join(first + part.len(), part);
                // SAFETY: no command has these bytes yet. The one before has the other rows of
                // the table, because the two have fewer positions than it has rows.
                unsafe {
                    step.write(0, &words);
                    for position in first..first + part.len() {
                        rope.write(position % ROPE_ROWS * HEAD, &self.waves(position));
                    }
                }
                running.push(self.send_window(device, captures, part.len(), &step, &rope)?);
                Ok(())
            });
        // Also after an error, so none of them runs on.
        let ended: Vec<_> = running.into_iter().map(Running::wait).collect();
        sent.and_then(|()| ended.into_iter().try_for_each(|times| times.map(drop)))
    }

    /// Commits `encode_window` with another step and other angles.
    fn send_window(
        &self,
        device: &Device,
        captures: &View,
        rows: usize,
        step: &View,
        rope: &View,
    ) -> io::Result<Running> {
        let mut plan = self.window_dispatches(captures, rows);
        for view in plan
            .iter_mut()
            .flatten()
            .flat_map(|dispatch| dispatch.views.to_mut())
        {
            for (shared, own) in [(Work::Step, step), (Work::Rope, rope)] {
                if view.is(&self.work[shared as usize]) {
                    *view = own.clone();
                }
            }
        }
        let mut command = device.command()?;
        encode(&mut command, &plan);
        Ok(command.commit())
    }

    /// The positions whose rows the window has.
    pub fn held(&self) -> Range<usize> {
        self.held.clone()
    }

    /// The text goes back to its first `tokens` tokens, or to none for another text.
    /// The rows that the tokens after them wrote over do not come back, so the window
    /// is shorter until as many new ones have joined.
    pub fn keep(&mut self, tokens: usize) {
        self.held.end = self.held.end.min(tokens);
        self.held.start = self.held.start.min(self.held.end);
    }

    /// The tokens that a run guesses from beside a range. The next `prepare_list`
    /// takes their rows.
    pub fn list(&mut self) -> &mut List {
        &mut self.list
    }

    /// Writes the list for the next run, which copies the new rows of the head.
    /// Call it before every run that `encode` adds with tiles of the table, or a run
    /// copies the rows of the one before again. No other run copies any.
    ///
    /// # Safety
    /// No committed command of this draft is still running.
    pub unsafe fn prepare_list(&mut self) {
        // SAFETY: the caller has the buffers alone.
        unsafe { self.write_list() };
    }

    unsafe fn write_list(&mut self) {
        let mut changed = vec![NOBODY; LISTED];
        for row in self.list.changes().into_iter().map(usize::from) {
            changed[row] = self.list.ids()[row];
        }
        // SAFETY: the caller has the buffers alone.
        unsafe {
            self.work[Work::Changed as usize].write(0, &changed);
            self.work[Work::Listed as usize].write(0, self.list.ids());
        }
    }

    /// Writes what the next run reads. Rows after a gap start the window anew, and
    /// rows that it has already take their places again.
    ///
    /// # Safety
    /// No committed command of this draft is still running.
    pub unsafe fn prepare(&mut self, request: &Request<'_>) -> io::Result<()> {
        assert!(u64::from(request.token) < VOCABULARY);
        let mut step = self.join(request.known, request.rows);
        let cut = if request.temperature > 0.0 {
            request.cut
        } else {
            1.0
        };
        (step[2], step[4], step[5]) = (request.token, request.temperature.to_bits(), cut.to_bits());
        // SAFETY: the caller has the buffers alone.
        unsafe {
            self.work[Work::Step as usize].write(0, &step);
            self.open_row(0, request.token)?;
            for position in request.known - request.rows.len()..request.known + BLOCK {
                self.turn(position);
            }
        }
        Ok(())
    }

    /// Notes the rows of the last of `known` tokens as a part of the window, and gives the
    /// step that adds them. A run that also guesses has its token and temperature to add.
    fn join(&mut self, known: usize, rows: &[u32]) -> [u32; STEP_WORDS] {
        assert!(rows.len() <= MOST_ROWS && rows.len() <= known);
        let first = known - rows.len();
        if first > self.held.end {
            self.held = first..first;
        }
        self.keep(first);
        self.held = self
            .held
            .start
            .max((known + self.taken).saturating_sub(WINDOW))..known;
        let mut step = [0; STEP_WORDS];
        (step[0], step[1], step[3], step[6]) = (
            known as u32,
            rows.len() as u32,
            self.epsilon.to_bits(),
            self.held.len() as u32,
        );
        step[8..][..rows.len()].copy_from_slice(rows);
        step
    }

    /// The cosines of a position's angles, and then the sines.
    fn waves(&self, position: usize) -> [f32; HEAD] {
        let mut waves = [0.0_f32; HEAD];
        let (cosines, sines) = waves.split_at_mut(HEAD / 2);
        for ((cosine, sine), frequency) in cosines.iter_mut().zip(sines).zip(self.frequencies) {
            let (found, other) = f64::from(position as f32 * frequency).sin_cos();
            (*sine, *cosine) = (found as f32, other as f32);
        }
        waves
    }

    /// The angles of a position, unless they are in the table.
    unsafe fn turn(&mut self, position: usize) {
        let row = position % ROPE_ROWS;
        if self.turned[row] == Some(position) {
            return;
        }
        let waves = self.waves(position);
        // SAFETY: the caller has the table alone.
        unsafe { self.work[Work::Rope as usize].write(row * HEAD, &waves) };
        self.turned[row] = Some(position);
    }

    /// Puts a token's embedding into the first rows of a run.
    unsafe fn open_row(&self, row: usize, token: u32) -> io::Result<()> {
        let stored = self.embedding.row(token)?;
        let mut values = vec![0.0; WIDTH];
        let view = &self.work[Work::Open as usize];
        // SAFETY: nothing writes the weights, and the caller has the rows alone.
        unsafe {
            Format::Q5_K.decode(&stored, &mut values)?;
            view.write(row * WIDTH, &values);
        }
        let mut high = vec![0_u16; WIDTH];
        let mut rest = vec![0_u16; WIDTH];
        let (sums, squares) = (
            WIDTH * BLOCK + 8 * WIDTH,
            WIDTH * BLOCK + 8 * WIDTH + WIDTH / GROUP * BLOCK,
        );
        for run in 0..WIDTH / GROUP {
            let (mut sum, mut square) = (0.0, 0.0);
            for column in run * GROUP..(run + 1) * GROUP {
                let value = values[column] * self.first_norm[column];
                high[column] = round_bf16(value);
                rest[column] = round_bf16(value - widen(high[column]));
                sum += value;
                square += values[column] * values[column];
            }
            // SAFETY: as above.
            unsafe {
                view.write(sums + run * BLOCK + row, &[sum]);
                view.write(squares + run * BLOCK + row, &[square]);
            }
        }
        // The split rows follow the stream, and two BF16 numbers take one f32.
        let first = 2 * WIDTH * BLOCK;
        // SAFETY: as above.
        unsafe {
            view.write(first + row * WIDTH, &high);
            view.write(first + (BLOCK + row) * WIDTH, &rest);
        }
        Ok(())
    }

    /// Brings what a run reads from files into the system's file cache.
    pub fn warm(&self) -> io::Result<()> {
        self.embedding.warm()?;
        match &self.books {
            Books::Resident(_) => Ok(()),
            Books::Streamed(links) => links.lock().expect("a read does not panic").warm(),
        }
    }

    /// The result of the last run.
    ///
    /// # Safety
    /// The command of the run has ended, and no other one of this draft runs.
    pub unsafe fn guesses(&self) -> io::Result<Guesses> {
        let mut found = Guesses {
            ids: [[0; CANDIDATES]; LEVELS],
            scores: [[0.0; CANDIDATES]; LEVELS],
            table: Vec::new(),
            odds: Vec::new(),
        };
        let table = LEVELS * CANDIDATES * CANDIDATES;
        // SAFETY: the caller states that nothing writes the buffers.
        unsafe {
            for level in 0..LEVELS {
                found.ids[level].copy_from_slice(
                    &self.work[Work::Ids as usize].read(level * CANDIDATES, CANDIDATES),
                );
                found.scores[level].copy_from_slice(
                    &self.work[Work::Scores as usize].read(level * CANDIDATES, CANDIDATES),
                );
            }
            match &self.books {
                Books::Resident(_) => {
                    found.table = self.work[Work::Table as usize].read(0, table);
                    found.odds = self.work[Work::Odds as usize].read(0, table);
                }
                Books::Streamed(links) => {
                    let anchor = self.work[Work::Step as usize].read::<u32>(2, 1)[0];
                    let keys: Vec<_> = (0..LEVELS).map(|level| self.keys(level)).collect();
                    let keys = keys.try_into().expect("a level each");
                    found.table = links.lock().expect("a read does not panic").table(
                        anchor,
                        &found.ids,
                        &found.scores,
                        &keys,
                    )?;
                }
            }
        }
        Ok(found)
    }

    /// What a level's row gives the links, times the factor of its norm.
    ///
    /// # Safety
    /// As `guesses`.
    unsafe fn keys(&self, level: usize) -> [f32; RANK] {
        let squares_at = 8 * WIDTH + WIDTH / GROUP * BLOCK;
        // SAFETY: the caller states that nothing writes the buffers.
        let (keys, squares) = unsafe {
            (
                self.work[Work::Keys as usize].read::<f32>((level + 1) * RANK, RANK),
                self.last.read::<f32>(squares_at, WIDTH / GROUP * BLOCK),
            )
        };
        let square: f32 = squares.iter().skip(level + 1).step_by(BLOCK).sum();
        let factor = 1.0 / (square / WIDTH as f32 + self.epsilon).sqrt();
        std::array::from_fn(|place| keys[place] * factor)
    }

    /// The scores of a level's candidates after any token, computed on the host.
    /// The run itself scores them after the candidates of the level before.
    ///
    /// # Safety
    /// As `guesses`.
    pub unsafe fn scores_after(
        &self,
        guesses: &Guesses,
        level: usize,
        token: u32,
    ) -> io::Result<[f32; CANDIDATES]> {
        let ids = &guesses.ids[level];
        // SAFETY: the caller's promise, here and below.
        let keys = unsafe { self.keys(level) };
        let (before, after) = match &self.books {
            Books::Resident(books) => {
                let row = |row: usize| {
                    unsafe { books.whole().read::<u16>(row * RANK, RANK) }
                        .into_iter()
                        .map(widen)
                };
                (
                    row(token as usize).collect::<Vec<_>>(),
                    ids.iter()
                        .flat_map(|&id| row(VOCABULARY as usize + id as usize))
                        .collect(),
                )
            }
            Books::Streamed(links) => links
                .lock()
                .expect("a read does not panic")
                .rows(token, ids)?,
        };
        Ok(std::array::from_fn(|place| {
            let edge: f32 = keys
                .iter()
                .zip(&before)
                .zip(&after[place * RANK..])
                .map(|((key, left), right)| left * key * right)
                .sum();
            guesses.scores[level][place] + edge
        }))
    }
}

fn pipelines(
    device: &Device,
    folder: &Folder,
    head_tokens: usize,
    tuning: Tuning,
) -> io::Result<Vec<Pipeline>> {
    let library = device.library(
        SOURCE,
        &[
            ("LAYERS", folder.layers as i64),
            ("TARGETS", folder.targets.len() as i64),
            ("CAUSAL", folder.causal.into()),
            ("CACHE_BITS", tuning.window.bits() as i64),
            ("UNITS", tuning.window.in_matrix_units().into()),
            ("PARTS", tuning.parts as i64),
            ("STEP_COLUMNS", tuning.step_columns as i64),
            ("PIECES", tuning.pieces as i64),
            ("GATE_PIECES", tuning.gate_pieces as i64),
            ("ROW_TILES", tuning.row_tiles as i64),
            ("HEAD_PIECES", tuning.head_pieces as i64),
            ("HEAD_TOKENS", head_tokens as i64),
            ("LISTED", LISTED as i64),
            ("LOW_BITS", tuning.low_bits.into()),
            ("REMAINDER", tuning.remainder.into()),
        ],
    )?;
    let pair = 64 * tuning.pieces;
    let units = tuning.window.in_matrix_units();
    let attention = if units {
        "lwie_draft_attention_units"
    } else {
        "lwie_draft_attention"
    };
    // In the order of `Kernel`.
    let kernels = [
        ("lwie_draft_rows", 32 * tuning.row_tiles * tuning.pieces),
        ("lwie_draft_gate_up", 128 * tuning.gate_pieces),
        ("lwie_draft_gather", 256),
        ("lwie_draft_list", 32),
        ("lwie_draft_context", pair),
        ("lwie_draft_store", 32 * KV_HEADS * folder.layers),
        (attention, 256),
        ("lwie_draft_attention_out", 128),
        ("lwie_draft_convolve", 128),
        ("lwie_draft_close_attention", pair),
        ("lwie_draft_close_feed_forward", pair),
        ("lwie_draft_head", 32 * tuning.head_pieces),
        ("lwie_draft_select", 256),
        ("lwie_draft_follow", 256),
        ("lwie_draft_turn", 32 * (HEADS / KV_HEADS + 1)),
    ];
    kernels
        .iter()
        .take(kernels.len() - usize::from(!units))
        .map(|(name, threads)| library.pipeline(name, *threads))
        .collect()
}

/// The parts of a layer, attention and feed-forward, have the same frame.
struct Half {
    dynamic: View,
    taps: View,
    output: View,
    /// The norm before the next part, or the last norm of the draft.
    next_norm: View,
}

struct Layer {
    halves: [Half; 2],
    qkv: View,
    gate_up: View,
    /// Of the queries, and then of the keys.
    head_norms: View,
}

struct Weights {
    context: View,
    context_norm: View,
    layers: Vec<Layer>,
    /// `Layer::head_norms` of all the layers.
    head_norms: View,
    keys: View,
    first_norm: Vec<f32>,
}

/// Hands out consecutive spans of a buffer.
struct Spans(Buffer, usize);

impl Spans {
    fn next(&mut self, bytes: usize) -> io::Result<View> {
        let view = self.0.view(self.1, bytes)?;
        self.1 += bytes;
        Ok(view)
    }

    fn values(&mut self, values: &[f32]) -> io::Result<View> {
        let view = self.next(size_of_val(values))?;
        // SAFETY: the span is new, so no command uses it yet.
        unsafe { view.write(0, values) };
        Ok(view)
    }
}

impl Weights {
    fn load(device: &Device, folder: &Folder, sizes: &Sizes) -> io::Result<Self> {
        let mut matrices = Spans(device.buffer(sizes.matrices)?, 0);
        let mut vectors = Spans(device.buffer(sizes.vectors)?, 0);
        let context_width = folder.targets.len() * WIDTH;
        let vector = |name: &str| -> io::Result<Vec<f32>> {
            let bytes = folder.bytes(name)?;
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&pair| widen(u16::from_le_bytes(pair)))
                .collect())
        };
        let mut matrix = |names: &[String], inputs: usize, order: fn(usize, usize) -> usize| {
            let stored = names
                .iter()
                .map(|name| folder.bytes(name))
                .collect::<io::Result<Vec<_>>>()?;
            let rows: Vec<_> = stored
                .iter()
                .flat_map(|bytes| bytes.chunks_exact(inputs * 2))
                .collect();
            let view = matrices.next(packed_bytes(rows.len(), inputs))?;
            let ordered: Vec<_> = (0..rows.len())
                .map(|place| rows[order(place, rows.len())])
                .collect();
            // SAFETY: the span is new, so no command uses it yet.
            pack(&ordered, inputs, unsafe { view.bytes_mut() });
            io::Result::Ok(view)
        };
        let context = matrix(&["fc.weight".into()], context_width, in_order)?;

        let mut head_norms = Vec::new();
        for layer in 0..folder.layers {
            head_norms.extend(vector(&format!("layers.{layer}.self_attn.q_norm.weight"))?);
            head_norms.extend(vector(&format!("layers.{layer}.self_attn.k_norm.weight"))?);
        }
        let head_norms = vectors.values(&head_norms)?;
        let mut layers = Vec::new();
        for layer in 0..folder.layers {
            let name = |own: &str| format!("layers.{layer}.{own}");
            let weight = |own: &str| [name(&format!("{own}.weight"))];
            let next = if layer + 1 < folder.layers {
                format!("layers.{}.input_layernorm.weight", layer + 1)
            } else {
                "norm.weight".into()
            };
            let dynamic = matrix(&weight("attention_conv.kernel_projection"), WIDTH, in_order)?;
            let qkv = matrix(
                &["q", "k", "v"].map(|own| name(&format!("self_attn.{own}_proj.weight"))),
                WIDTH,
                in_order,
            )?;
            let attention = Half {
                dynamic,
                taps: vectors.values(&vector(&name("attention_conv.base_kernel"))?)?,
                output: matrix(&weight("self_attn.o_proj"), ATTENTION, in_order)?,
                next_norm: vectors.values(&vector(&name("post_attention_layernorm.weight"))?)?,
            };
            let dynamic = matrix(&weight("mlp_conv.kernel_projection"), WIDTH, in_order)?;
            let gate_up = matrix(
                &["gate", "up"].map(|own| name(&format!("mlp.{own}_proj.weight"))),
                WIDTH,
                alternating,
            )?;
            let feed_forward = Half {
                dynamic,
                taps: vectors.values(&vector(&name("mlp_conv.base_kernel"))?)?,
                output: matrix(&weight("mlp.down_proj"), INNER, in_order)?,
                next_norm: vectors.values(&vector(&next)?)?,
            };
            let bytes = 2 * HEAD * F32;
            let own_norms = head_norms.part(layer * bytes, bytes)?;
            layers.push(Layer {
                halves: [attention, feed_forward],
                qkv,
                gate_up,
                head_norms: own_norms,
            });
        }
        let keys = matrix(
            &["candidate_selector.hidden_projection.weight".into()],
            WIDTH,
            in_order,
        )?;
        let context_norm = vectors.values(&vector("hidden_norm.weight")?)?;
        let first_norm = vector("layers.0.input_layernorm.weight")?;
        debug_assert!(matrices.1 == sizes.matrices && vectors.1 == sizes.vectors);
        Ok(Self {
            context,
            context_norm,
            layers,
            head_norms,
            keys,
            first_norm,
        })
    }
}

fn in_order(place: usize, _rows: usize) -> usize {
    place
}

/// 64 rows of the first half, and then the same 64 of the second.
fn alternating(place: usize, rows: usize) -> usize {
    let (pair, within) = (place / (2 * PART), place % (2 * PART));
    pair * PART + within % PART + within / PART * (rows / 2)
}

fn pack(rows: &[&[u8]], inputs: usize, output: &mut [u8]) {
    let tiles = rows
        .as_chunks::<TILE>()
        .0
        .iter()
        .zip(output.chunks_exact_mut(packed_bytes(TILE, inputs)));
    let tiles = Mutex::new(tiles);
    std::thread::scope(|scope| {
        for _ in 0..PACKERS {
            scope.spawn(|| loop {
                let next = tiles.lock().expect("no packer panics").next();
                let Some((rows, output)) = next else { break };
                pack_tile(rows, inputs, output);
            });
        }
    });
}
