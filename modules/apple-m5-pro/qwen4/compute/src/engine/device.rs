use super::pass::{invalid, Tree};
use super::{Part, Room, Share};
use crate::attention::choice::{chooses, Choice, Seen};
use crate::attention::{self, Cache, INDEX_QUERY_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH};
use crate::decode::from_bf16;
use crate::dense::Weights;
use crate::dense_product::{prepare, DenseProducts, Rows, Shape, MOST_ROWS};
use crate::embedding::{Embedding, Table, ROW_BYTES};
use crate::expert_step::{
    Chain, Conversion, ExpertStep, Finished, Matrices, Mechanism, Operands, Options, Output, Pass,
};
use crate::expert_store::{
    model_mark, Counters, ExpertFiles, Growth, KeepAwake, Reading, Recent, Slots, UsesAtStart,
    UsesFile, CHUNK,
};
use crate::gguf::Tensor;
use crate::memory::{self, EXPERT_BYTES, FEWEST_SLOTS};
use crate::metal::{now, Command, Device, Kernel, Pipeline, Played, Times, View, HARDWARE};
use crate::model::Model;
use crate::ngram::kernels::{
    Kernels as NgramKernels, State as NgramState, Tensors as NgramTensors,
};
use crate::ngram::store::{Reads, RowStore, Window, TOKEN_BYTES};
use crate::order::Order;
use crate::output::penalties::{History, Penalties, Stored};
use crate::output::sampler::{self, Uniforms};
use crate::output::{parts, Candidate, Head, Scored, Selection, MOST_KEPT, WHOLE_ERROR};
use crate::qwen4::{bind, Mixer, Trunk, NGRAM_BLOCK, WIDTH};
use crate::recurrent::{self, Memory, Recurrent, Step, Tape};
use crate::reference::DRAFT_BLOCKS;
use crate::stream_mix::{MixWeights, Scratch, StreamMixes};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

mod copy;
mod prompt;
pub use copy::Copy;
pub use prompt::Prompt;

const FLOAT: usize = size_of::<f32>();
const ROW: usize = WIDTH as usize;
/// Between the products and the attention, a projected row holds the queries, the
/// keys, the values and the index queries.
const _: () = assert!(
    (QUERY_WIDTH + 2 * KEY_WIDTH + INDEX_QUERY_WIDTH) * FLOAT <= Recurrent::PROJECTED_BYTES
);

/// A sampler that can draw tokens after the best ones that a step gives. It needs the
/// score of every token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Wider {
    /// It cuts the vocabulary somewhere. A step also adds the weights of all tokens at
    /// this temperature, which mostly shows where.
    Cut(f32),
    /// `Settings::is_uncut` of the sampler. It reads the scores of each row, so the sum
    /// is of no use to it.
    Uncut,
}

/// What a load fixes.
#[derive(Debug, Clone)]
pub struct Settings {
    /// Best tokens that a step gives.
    pub keep: usize,
    /// What [`Engine::odds`] needs for a sampler that can draw tokens after those.
    pub wider: Option<Wider>,
    /// Blocks whose output a session keeps for the draft, as the next mixer reads it.
    pub captures: Vec<usize>,
    /// Computes in registers, without the matrix units, and in the same way for
    /// every size of a pass. The number of rows then no longer chooses the
    /// arithmetic, which checks for equal results need. It is slower.
    pub registers: bool,
    /// The same for these stages alone, to tell their share of a difference.
    pub register_stages: Vec<Stage>,
    pub experts: Options,
    /// The file with the uses of earlier replies, which [`Engine::load`] fills the
    /// store by and [`Engine::end_reply`] keeps. Without it, or if the file cannot
    /// be read, the store starts with as many experts of each block.
    pub uses: Option<PathBuf>,
    /// While passes run, one page of the model is read each time this has gone by,
    /// so that the SSD does not rest and a missing expert arrives sooner. A reply
    /// takes about 1% less time and the process about 8% more energy. None reads
    /// nothing but experts.
    pub awake: Option<Duration>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            keep: 20,
            wider: None,
            captures: DRAFT_BLOCKS.to_vec(),
            registers: false,
            register_stages: Vec::new(),
            experts: Options::default(),
            uses: None,
            awake: Some(Duration::from_micros(100)),
        }
    }
}

impl Settings {
    fn in_registers(&self, stage: Stage) -> bool {
        self.registers || self.register_stages.contains(&stage)
    }
}

/// A stage whose arithmetic can depend on the number of rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Experts,
    /// The products of the recurrent step and of the attention.
    Products,
    Mixes,
    /// The scores and values of the attention, without its products.
    Attention,
    Ngram,
    /// The product of the head.
    Head,
}

impl Stage {
    pub const ALL: [(&'static str, Self); 6] = [
        ("experts", Self::Experts),
        ("products", Self::Products),
        ("mixes", Self::Mixes),
        ("attention", Self::Attention),
        ("ngram", Self::Ngram),
        ("head", Self::Head),
    ];

    /// The stages of a list such as `experts,mixes`. `all` names every one.
    pub fn list(names: &str) -> io::Result<Vec<Self>> {
        if names == "all" {
            return Ok(Self::ALL.map(|(_, stage)| stage).to_vec());
        }
        names
            .split(',')
            .map(|name| {
                let found = Self::ALL.into_iter().find(|(known, _)| *known == name);
                found
                    .map(|(_, stage)| stage)
                    .ok_or_else(|| invalid(format!("Unknown stage {name}")))
            })
            .collect()
    }
}

/// The outputs that go as a plain row to the next mix, which adds them while it norms
/// the streams, in passes where the mixes can. The last dispatch of a mixer or of an
/// expert step adds the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plain {
    None,
    Mixers,
    /// Also the experts, but before the n-gram rows, whose gate reads whole streams.
    All,
}

/// The rows of the fewest tokens in a pass from which on they are stored in BF16. The
/// matrix units, which take over at such sizes, round the rows of a dense product
/// anyway and then read them from memory by themselves. An engine without the units
/// keeps f32, and so does one with a stage in registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rounded {
    /// What a recurrent block or an attention block reads. The captured blocks keep
    /// f32, because the draft reads their rows too.
    pub mixed: usize,
    /// What the output product of such a block reads.
    pub gated: usize,
    /// What the head reads.
    pub head: usize,
}

impl Rounded {
    pub const NEVER: Self = Self::from(usize::MAX);
    /// The products of the blocks are faster from two rows on, and the head from three.
    pub const FASTEST: Self = Self {
        mixed: 2,
        gated: 2,
        head: 3,
    };

    /// All rows of passes of `rows` tokens or more.
    pub const fn from(rows: usize) -> Self {
        Self {
            mixed: rows,
            gated: rows,
            head: rows,
        }
    }
}

/// How the engine runs a step. It can change between two steps, and the results do
/// not, except as `Rounded` says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Form {
    /// Commits the embedding and block 0 while the host still encodes the rest
    /// and reads the n-gram rows. Without it a step is one command.
    pub early: bool,
    /// With `early`, the blocks of each later command, so that the device works on
    /// the first ones while the host encodes the others. Such a command is
    /// committed only once the n-gram rows are there. Zero leaves the rest in one.
    pub blocks: usize,
    /// The most kept rows that wait through a step without its writing the
    /// recurrent state, up to `recurrent::ROWS`. A session has the value of its start.
    pub patience: usize,
    /// Lets the host serve every block, on a device whose kernels could wait.
    pub host_step: bool,
    pub plain: Plain,
    pub rounded: Rounded,
    /// The tokens that the head gives their exact score. Only with all of them is
    /// `Engine::scores` of use.
    pub scored: Scored,
    /// Runs each part in a command of its own, to time it. A step then takes longer.
    pub apart: bool,
    /// Notes when the host does its parts, in `Stepped::clock`.
    pub clocked: bool,
}

impl Default for Form {
    /// `plain` acts only where the mixes norm the streams first, and by default they do
    /// so at no size. A size that starts to needs its own run of the fidelity gate.
    fn default() -> Self {
        Self {
            early: true,
            blocks: 0,
            patience: recurrent::PATIENCE,
            host_step: false,
            plain: Plain::Mixers,
            rounded: Rounded::FASTEST,
            scored: Scored::Reachable,
            apart: false,
            clocked: false,
        }
    }
}

/// What of the last pass `Engine::replay` runs again, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Replay {
    /// Keeps the barriers.
    pub waits: bool,
    /// The products of the experts.
    pub passes: bool,
    /// Everything else.
    pub rest: bool,
    pub played: Played,
}

impl Replay {
    /// The pass as it ran.
    pub const WHOLE: Self = Self {
        waits: true,
        passes: true,
        rest: true,
        played: Played {
            order: Order::AsRun,
            apart: false,
        },
    };
}

struct Matrix {
    shape: Shape,
    view: View,
}

impl Matrix {
    fn new(weights: &Weights, tensor: &Tensor) -> io::Result<Self> {
        Ok(Self {
            shape: Shape::of(tensor),
            view: weights.view(tensor)?.clone(),
        })
    }
}

enum Mix {
    Recurrent {
        /// Its place among the recurrent blocks.
        index: usize,
        projection: Matrix,
        gates: Matrix,
        weights: recurrent::Weights,
        output: Matrix,
    },
    Attention {
        /// Its place among the attention blocks.
        index: usize,
        queries: Matrix,
        keys: Matrix,
        values: Matrix,
        index_keys: Matrix,
        /// Read only in a long context, as is the norm after it.
        index_queries: Matrix,
        norms: [View; 3],
        index_query_norm: View,
        output: Matrix,
    },
}

impl Mix {
    /// The matrices whose outputs stay apart, and the one that adds into the streams.
    fn matrices(&self) -> (Vec<&Matrix>, &Matrix) {
        match self {
            Self::Recurrent {
                projection,
                gates,
                output,
                ..
            } => (vec![projection, gates], output),
            Self::Attention {
                queries,
                keys,
                values,
                index_keys,
                index_queries,
                output,
                ..
            } => (
                vec![queries, keys, values, index_keys, index_queries],
                output,
            ),
        }
    }
}

struct Block {
    mixer_mix: MixWeights,
    mixer: Mix,
    expert_mix: MixWeights,
    experts: Matrices,
}

/// Rows between two dispatches of a step.
struct Work {
    tokens: View,
    /// The rows of the embedding, if they come from the file.
    embedded: Option<View>,
    streams: View,
    mixed: View,
    projected: View,
    gates: View,
    queries: View,
    /// What the output matrix of a mixer reads. After it, the row of the experts
    /// if the next mix adds that.
    gated: View,
    scratch: Scratch,
    best: View,
}

/// The dense products with the kernels that write their rows, all for f32 or all for BF16.
struct Pieces {
    products: DenseProducts,
    mixes: StreamMixes,
    recurrent: Recurrent,
    attention: attention::Kernels,
}

/// What every step encodes, but for the experts.
struct Kernels {
    vocabulary: usize,
    embedding: Embedding,
    embedding_table: Table,
    exact: Pieces,
    rounded: Option<Pieces>,
    choice: Choice,
    ngram: NgramKernels,
    ngram_tensors: NgramTensors,
    blocks: Vec<Block>,
    output_mix: MixWeights,
    head: Head,
    work: Work,
    /// Only after `Engine::trace_mixers`.
    mixers: Option<prompt::MixerTrace>,
    trace: Option<Trace>,
}

/// The streams of the last pass before each block and after the last one, in f32.
struct Trace {
    copy: Pipeline,
    rows: View,
}

const COPY: &str = "
#include <metal_stdlib>
kernel void lwie_trace(device const float4 *streams [[buffer(0)]], device float4 *trace [[buffer(1)]],
                       uint at [[thread_position_in_grid]]) { trace[at] = streams[at]; }";
const COPY_THREADS: usize = 256;

impl Trace {
    fn new(device: &Device, blocks: usize) -> io::Result<Self> {
        let copy = device
            .library(COPY, &[])?
            .pipeline("lwie_trace", COPY_THREADS)?;
        Ok(Self {
            copy,
            rows: device.buffer((blocks + 1) * MOST_ROWS * ROW_BYTES)?.whole(),
        })
    }

    /// Runs alone between two waits. `place` counts the blocks that have run.
    fn encode(
        &self,
        command: &mut Command,
        streams: &View,
        place: usize,
        rows: usize,
    ) -> io::Result<()> {
        let to = self
            .rows
            .part(place * MOST_ROWS * ROW_BYTES, rows * ROW_BYTES)?;
        command.dispatch::<u32>(
            &self.copy,
            &[streams, &to],
            &[],
            rows * ROW_BYTES / 16 / COPY_THREADS,
        );
        command.barrier();
        Ok(())
    }
}

/// A thread that allocates memory for the store, and the slots that the store then has.
struct Growing {
    slots: usize,
    thread: Option<JoinHandle<io::Result<Growth>>>,
}

impl Drop for Growing {
    /// Waits for it, because the library can be unloaded after this.
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub struct Engine {
    pub form: Form,
    settings: Settings,
    kernels: Kernels,
    experts: ExpertStep,
    store: Slots,
    /// Memory for the store on its way.
    growing: Option<Growing>,
    /// Without a plan the store keeps its size.
    room: Option<Room>,
    /// Slots that `make_room` leaves out, because their memory is lent.
    lent: usize,
    /// The store keeps the slots of the last prompt's window lent.
    window_held: bool,
    /// A prompt has it while it reads its rows.
    rows: Arc<Mutex<RowStore>>,
    /// The uses of earlier replies, if the settings name a file for them.
    saved: Option<UsesFile>,
    /// Chooses the one token that stands for all that were not selected.
    others: Uniforms,
    /// Every pass holds it.
    awake: Option<KeepAwake>,
    /// What reads prompts, from the first one on.
    reader: Option<prompt::Reader>,
    device: Device,
    /// Whether the last pass stored the rows of the head in BF16.
    head_rounded: bool,
    /// Whether the last pass scored every token, without estimates.
    all_scored: bool,
}

/// Whether a pass of the session cannot leave tokens with an estimate of their score:
/// penalties can lift any of them, and a wider sampler can draw any of them.
fn needs_every_score(session: &Session, settings: &Settings) -> bool {
    session.penalties.is_some() || settings.wider.is_some()
}

/// What one text has left behind.
pub struct Session {
    tokens: u32,
    window: Window,
    tape: Tape,
    memory: Memory,
    cache: Cache,
    /// Dropped after the cache, whose memory it counts.
    share: Option<Share>,
    ngram: NgramState,
    /// A place for each of the last `MOST_ROWS` tokens, with the row of every
    /// captured block one after another.
    captures: View,
    /// The tokens that the text has, for a request with penalties.
    penalties: Option<Stored>,
    /// The rows of the last `verify`, until `keep`.
    open: Option<Tree>,
    /// Set while a pass runs. It stays set after an error.
    broken: bool,
}

/// When the host did its parts of a pass, on the clock of `Stepped::times`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Clock {
    pub began: f64,
    /// Every dispatch was encoded.
    pub encoded: f64,
    /// The n-gram rows were there too.
    pub ready: f64,
    /// For each block that missed an expert, from when the host saw its route to
    /// when the experts were there.
    pub served: Vec<(f64, f64)>,
}

/// What a pass gives, and where its time went.
#[derive(Debug)]
pub struct Stepped<Best = Vec<Candidate>> {
    /// The best tokens to follow, the best first. `Engine::verify` gives such a
    /// list for each row.
    pub best: Best,
    /// From the call to the result.
    pub total: Duration,
    /// Until the last command was committed, with any wait for the n-gram rows.
    pub encode: Duration,
    /// The read of the n-gram rows, which runs beside the encoding.
    pub fetch: Duration,
    /// Groups of n-gram rows that this read from the SSD.
    pub groups: usize,
    /// When each command ran.
    pub times: Vec<Times>,
    /// With `Form::apart`, what each command computed.
    pub parts: Vec<Part>,
    /// Experts read, and the blocks that waited for them.
    pub reads: usize,
    pub waits: usize,
    /// Whether an expert came too late and the step ran twice. The times are
    /// those of the second run.
    pub repeated: bool,
    /// With `Form::clocked`.
    pub clock: Option<Clock>,
}

impl Engine {
    /// Rewrites the dense matrices in the order of the kernels, so the weights
    /// serve one engine.
    ///
    /// # Safety
    /// The weights have the order of the file, and nothing else uses them.
    pub unsafe fn new(
        device: &Device,
        weights: &Weights,
        embedding: Table,
        trunk: &Trunk<'_>,
        store: Slots,
        rows: RowStore,
        settings: Settings,
    ) -> io::Result<Self> {
        if trunk.layers.len() <= NGRAM_BLOCK
            || settings
                .captures
                .iter()
                .any(|&block| block + 1 >= trunk.layers.len())
        {
            return Err(invalid(
                "The model has too few blocks for the n-gram rows or the captured blocks".into(),
            ));
        }
        let mut arranged = Vec::new();
        for layer in &trunk.layers {
            arranged.extend([
                layer.mixer_mix.down,
                layer.mixer_mix.up,
                layer.expert_mix.down,
                layer.expert_mix.up,
            ]);
            match &layer.mixer {
                Mixer::Recurrent(own) => {
                    arranged.extend([own.qkv_gate, own.beta_alpha, own.output])
                }
                Mixer::Attention(own) => arranged.extend([
                    own.q,
                    own.k,
                    own.v,
                    own.indexer_k,
                    own.indexer_q,
                    own.output,
                ]),
            }
        }
        arranged.extend([trunk.output_mix.down, trunk.output_mix.up]);
        // SAFETY: the caller's promise, and no tensor is named twice.
        unsafe {
            prepare(weights, &arranged)?;
            parts::prepare(
                device,
                weights.view(trunk.output)?,
                Shape::of(trunk.output).inputs,
            )?;
        }
        let mut experts = settings.experts.clone();
        if settings.in_registers(Stage::Experts) {
            // An expert in the order of the file adds up in another order, so the
            // bits of a row would depend on which experts it misses.
            (experts.registers, experts.conversion) = (true, Conversion::First);
        }

        Ok(Self {
            kernels: Kernels::new(device, weights, embedding, trunk, &settings)?,
            experts: ExpertStep::new(device, &experts)?,
            form: Form::default(),
            room: None,
            lent: 0,
            window_held: false,
            growing: None,
            rows: Arc::new(Mutex::new(rows)),
            awake: Self::keeper(&store, settings.awake)?,
            settings,
            store,
            saved: None,
            others: Uniforms::new(0),
            reader: None,
            device: device.clone(),
            head_rounded: false,
            all_scored: false,
        })
    }

    /// The n-gram rows. Waits for the end of a fetch that a failed prompt left behind.
    fn table(&self) -> MutexGuard<'_, RowStore> {
        self.rows.lock().expect("a fetch does not panic")
    }

    /// From now on the store gives memory to the keys and values of the sessions
    /// and takes it back, as the plan divides it.
    pub fn with_plan(self, plan: memory::Plan) -> Self {
        Self {
            room: Some(Room::new(plan, self.store.front() / EXPERT_BYTES as usize)),
            ..self
        }
    }

    /// The engine of a loaded model on the supported machine. The store starts full,
    /// with the slots that the plan has at `tokens` tokens. The first pass gives it
    /// the size for its text.
    pub fn load(model: Model, tokens: u64, settings: Settings) -> io::Result<Self> {
        let Model {
            plan,
            dense,
            embedding,
            directory,
            device,
            ..
        } = model;
        let trunk = bind(&directory).map_err(io::Error::other)?.trunk;
        let slots = plan.slots(tokens) as usize;
        let files = ExpertFiles::open(&directory, &trunk, Reading::default())?;
        // A store that can get about as small as the memory of a prompt lends none.
        let front = if plan.slots(plan.limits.context) as usize >= 2 * prompt::FRONT * CHUNK {
            prompt::FRONT
        } else {
            0
        };
        let mut store =
            Slots::with_front(&device, files, slots, Box::new(Recent::new(slots)), front)?;
        // The file saves reads and is no part of a result, so a damaged one is as none.
        let saved = settings
            .uses
            .as_ref()
            .map(|path| {
                let model = model_mark(&directory, &trunk)?;
                UsesFile::open(path.clone(), model)
            })
            .transpose()?;
        store.fill(
            &saved
                .as_ref()
                .map(|saved| saved.uses().best())
                .unwrap_or_default(),
        )?;
        let rows = RowStore::open(
            &directory,
            &trunk.ngram,
            plan.parts.ngram_cache,
            Reads::default(),
        )?;
        // SAFETY: the model was loaded for this engine and has run nothing.
        let engine = unsafe {
            Self::new(&device, &dense, embedding, &trunk, store, rows, settings)?.with_plan(plan)
        };
        Ok(Self { saved, ..engine })
    }

    /// A session without tokens.
    pub fn session(&self) -> io::Result<Session> {
        let recurrent = self
            .kernels
            .blocks
            .iter()
            .filter(|block| matches!(block.mixer, Mix::Recurrent { .. }))
            .count();
        let capture = self.settings.captures.len().max(1) * ROW * FLOAT;
        Ok(Session {
            tokens: 0,
            window: Window::START,
            tape: Tape::new(self.form.patience),
            memory: Memory::new(&self.device, recurrent)?,
            cache: Cache::new(&self.device)?,
            share: self.room.as_ref().map(Room::share),
            ngram: NgramState::new(&self.device, MOST_ROWS)?,
            captures: self.device.buffer(MOST_ROWS * capture)?.whole(),
            penalties: None,
            open: None,
            broken: false,
        })
    }

    /// Reads one token and gives the best ones to follow. After an error the
    /// session cannot go on.
    pub fn step(&mut self, session: &mut Session, token: u32) -> io::Result<Stepped> {
        let tree = self.tree(session, &[token], &[None])?;
        let Stepped {
            mut best,
            total,
            encode,
            fetch,
            groups,
            times,
            parts,
            reads,
            waits,
            repeated,
            clock,
        } = self.pass(session, &tree, true)?;
        session.advance(&tree, &[0]);
        let best = best.pop().expect("a pass has a row");
        Ok(Stepped {
            best,
            total,
            encode,
            fetch,
            groups,
            times,
            parts,
            reads,
            waits,
            repeated,
            clock,
        })
    }

    /// Reads up to `MOST_ROWS` tokens in one pass and gives the best ones to follow
    /// each. `parents` names for each token the earlier one of the pass that it
    /// follows, or none for one that follows the text. The text stays as it was
    /// until `keep` says which of the tokens belong to it.
    ///
    /// `Session::captures` then has the captured rows of token `row` of the pass at
    /// place `row`. After an error the session cannot go on.
    pub fn verify(
        &mut self,
        session: &mut Session,
        tokens: &[u32],
        parents: &[Option<usize>],
    ) -> io::Result<Stepped<Vec<Vec<Candidate>>>> {
        let tree = self.tree(session, tokens, parents)?;
        let stepped = self.pass(session, &tree, false)?;
        session.open = Some(tree);
        Ok(stepped)
    }

    /// Adds tokens of the last `verify` to the text: a token with all those that it
    /// follows, in order, or none. The others leave no trace. The device's part goes
    /// into `command`, which may do other work beside it.
    ///
    /// # Safety
    /// The caller commits `command` before the next pass of the session, and waits
    /// for it before it reads what the session stores. Nothing can check that, and
    /// the next pass would read keys and values of other tokens.
    pub unsafe fn keep(
        &self,
        command: &mut Command,
        session: &mut Session,
        kept: &[usize],
    ) -> io::Result<()> {
        let tree = session
            .open
            .as_ref()
            .ok_or_else(|| invalid("No pass waits for its kept rows".into()))?;
        if let Some(last) = tree.end(kept)? {
            self.kernels
                .exact
                .attention
                .keep(command, &session.cache, &tree.attended, last);
        }
        let tree = session.open.take().expect("it was there");
        session.advance(&tree, kept);
        Ok(())
    }

    /// Gives the store the size that the plan has once this text holds `tokens`
    /// tokens. Every pass does it for its own rows. A caller that knows the length of
    /// a prompt calls it once before the first of them. After an error the session
    /// is as before. The store can have another size then, which the next call sets.
    pub fn make_room(&mut self, session: &mut Session, tokens: u64) -> io::Result<()> {
        if !self.window_held {
            // SAFETY: a pass waits for its commands, and the caller has no window, or it
            // would have called `lend`.
            unsafe { self.store.take_back(0) };
        }
        if let Some(Growing {
            slots,
            thread: Some(thread),
        }) = &self.growing
        {
            // A pass goes on without the slots that are still on their way, unless the
            // plan has less room for them now.
            let fits = match (&self.room, &session.share) {
                (Some(room), Some(share)) => {
                    room.slots(share, tokens, *slots + self.lent)? >= *slots + self.lent
                }
                _ => true,
            };
            if fits && !thread.is_finished() {
                if let Some(share) = &mut session.share {
                    share.take(tokens);
                }
                return Ok(());
            }
            self.grown()?;
        }
        let (Some(room), Some(share)) = (&self.room, &mut session.share) else {
            return Ok(());
        };
        let slots = room.slots(share, tokens, self.store.slots())?;
        let slots = slots
            .saturating_sub(self.lent)
            .max(slots.min(FEWEST_SLOTS as usize));
        // SAFETY: a pass waits for its commands, and no other command uses the store.
        unsafe {
            while self.store.slots() > slots {
                self.store.release_chunk()?;
            }
            if self.store.slots() + CHUNK <= slots {
                self.store.grow(slots)?;
            }
        }
        share.take(tokens);
        Ok(())
    }

    /// Until the call with 0, or the next prompt, the store leaves room for `bytes` that
    /// the caller holds beside it, as `Prompt::window`.
    pub fn lend(&mut self, bytes: usize) {
        self.window_held = bytes > 0 && self.store.lent() > 0;
        // The store has already lent slots for a window inside it.
        let beside = if self.window_held { 0 } else { bytes };
        self.lent = beside.div_ceil(CHUNK * EXPERT_BYTES as usize) * CHUNK;
    }

    /// Starts to give the store its memory back while the next pass runs.
    fn grow_later(&mut self, slots: usize) -> io::Result<()> {
        if slots == self.store.slots() {
            return Ok(());
        }
        let growth = self.store.growth(slots)?;
        let thread = std::thread::Builder::new()
            .name("expert-memory".into())
            .spawn(move || growth.allocate())?;
        self.growing = Some(Growing {
            slots,
            thread: Some(thread),
        });
        Ok(())
    }

    /// Waits for that memory, and adds it to the store. The other thread only allocates.
    /// The store changes here, on the thread of the engine and before a pass has commands.
    /// Until then nothing changes its size: `make_room` leaves the store alone while the
    /// memory is on its way, or calls this first. `attach` refuses a growth for another size.
    fn grown(&mut self) -> io::Result<()> {
        let Some(thread) = self
            .growing
            .take()
            .and_then(|mut growing| growing.thread.take())
        else {
            return Ok(());
        };
        let growth = thread.join().expect("an allocation does not panic")?;
        // SAFETY: a pass waits for its commands, and no other command uses the store.
        unsafe { self.store.attach(growth) }.map(drop)
    }

    /// The rows of the next pass, if the session can read them.
    fn tree(
        &self,
        session: &Session,
        tokens: &[u32],
        parents: &[Option<usize>],
    ) -> io::Result<Tree> {
        if session.broken {
            return Err(invalid("An earlier pass of this session failed".into()));
        }
        if session.open.is_some() {
            return Err(invalid(
                "The pass before has to say which rows it keeps".into(),
            ));
        }
        if let Some(token) = tokens
            .iter()
            .find(|&&token| token as usize >= self.kernels.vocabulary)
        {
            return Err(invalid(format!("Token {token} is outside the vocabulary")));
        }
        Tree::new(session.tokens, session.window, tokens, parents)
    }

    /// Runs a pass, a second time if an expert came too late. The caller then
    /// advances the session. A pass that `keeps` commits its only row itself.
    fn pass(
        &mut self,
        session: &mut Session,
        tree: &Tree,
        keeps: bool,
    ) -> io::Result<Stepped<Vec<Vec<Candidate>>>> {
        self.make_room(session, u64::from(session.tokens) + tree.rows() as u64)?;
        self.head_rounded = self.kernels.rounded.is_some() && tree.rows() >= self.form.rounded.head;
        self.all_scored =
            self.form.scored == Scored::All || needs_every_score(session, &self.settings);
        session.broken = true;
        let _held = self.awake.as_ref().map(KeepAwake::hold);
        let mechanism = if self.form.host_step {
            Mechanism::HostStep
        } else {
            self.experts.mechanism()
        };
        let (mut stepped, mut stalled) = self.run(session, tree, keeps, mechanism)?;
        if stalled {
            session.advance(tree, &[]);
            (stepped, stalled) = self.run(session, tree, keeps, Mechanism::HostStep)?;
            stepped.repeated = true;
        }
        if stalled {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "An expert did not arrive",
            ));
        }
        session.broken = false;
        Ok(stepped)
    }

    /// Runs a pass once. The second result tells that its outputs are wrong.
    fn run(
        &mut self,
        session: &mut Session,
        tree: &Tree,
        keeps: bool,
        mechanism: Mechanism,
    ) -> io::Result<(Stepped<Vec<Vec<Candidate>>>, bool)> {
        let start = Instant::now();
        let began = self.form.clocked.then(now);
        let Self {
            form,
            settings,
            kernels,
            experts,
            store,
            rows,
            device,
            ..
        } = self;
        let count = tree.rows();
        session.cache.prepare(device, &tree.attended)?;
        if chooses(&tree.attended) {
            kernels.choice.prepare(device, Seen::Pass(&tree.attended))?;
        }
        // SAFETY: every earlier pass has waited for its commands, and the one of
        // `keep` uses neither.
        unsafe {
            session.ngram.place(&tree.parents);
            kernels.embedding_table.place(
                &tree.tokens,
                &kernels.work.tokens,
                kernels.work.embedded.as_ref(),
            )?;
            if let Some(stored) = &mut session.penalties {
                let along = tree.along(&stored.history);
                stored.place(along);
            }
        }
        let step = session.tape.pass(&tree.parents);
        let arrived = AtomicBool::new(false);
        let plan = Plan {
            form: *form,
            settings,
            session,
            step: &step,
            attended: &tree.attended,
            rows: count,
            keeps,
            arrived: &arrived,
        };

        let packed = session.ngram.packed.part(0, count * TOKEN_BYTES)?;
        let fetch = || {
            let start = Instant::now();
            let mut rows = rows.lock().expect("a fetch does not panic");
            // SAFETY: no command that reads the rows is committed before this ends.
            let fetched = rows.fetch(&tree.windows, unsafe { packed.bytes_mut() });
            fetched.map(|fetched| {
                arrived.store(true, Ordering::Release);
                (start.elapsed(), fetched.read)
            })
        };
        // SAFETY: the chain before has finished.
        let mut chain = unsafe {
            experts.begin(
                Pass {
                    rows: count,
                    session: 0,
                    token: session.tokens as usize,
                },
                mechanism,
            )?
        };
        if form.clocked {
            chain.note();
        }
        let mut encoder = Encoder {
            chain: &mut chain,
            device,
            parts: Vec::new(),
            apart: form.apart,
            replay: None,
        };
        // These commit commands on the way.
        let mut encoded_at = None;
        let fetched = if form.apart || mechanism == Mechanism::HostStep {
            let fetched = fetch()?;
            kernels.encode(&mut encoder, experts, store, &plan)?;
            encoded_at = form.clocked.then(now);
            Ok(fetched)
        } else {
            std::thread::scope(|scope| {
                let fetching = scope.spawn(fetch);
                let encoded = kernels.encode(&mut encoder, experts, store, &plan);
                encoded_at = form.clocked.then(now);
                let fetched = fetching.join().expect("the fetch does not panic");
                encoded.and(Ok(fetched))
            })?
        };
        let parts = encoder.parts;
        let encode = start.elapsed();
        let ready = form.clocked.then(now);
        // The first command can already run, so the chain also ends when the fetch failed.
        // SAFETY: the chain is of this pass, and only it uses the store.
        let finished = unsafe { experts.finish(chain, store) };
        let (fetch, groups) = fetched?;
        let Finished {
            times,
            reads,
            waits,
            served,
            stalled,
        } = finished?;
        let clock = began
            .zip(encoded_at)
            .zip(ready)
            .map(|((began, encoded), ready)| Clock {
                began,
                encoded,
                ready,
                served,
            });
        // SAFETY: the commands of the pass have ended.
        let best = (0..count)
            .map(|row| unsafe { Selection::read(&kernels.work.best, settings.keep, row) })
            .collect();
        Ok((
            Stepped {
                best,
                total: start.elapsed(),
                encode,
                fetch,
                groups,
                times,
                parts,
                reads,
                waits,
                repeated: false,
                clock,
            },
            stalled,
        ))
    }

    /// Runs dispatches of the last pass of `last` again and gives their time and their
    /// kernels. After `verify` this comes before `keep`. The experts are those that the
    /// pass chose, whatever the rows hold now, so nothing depends on a barrier or on the
    /// order but the outputs, which are of no use. They go to `spare`. The pass must have
    /// missed no expert, and the settings need two scratches of the expert step for each
    /// block.
    pub fn replay(
        &mut self,
        last: &Session,
        spare: &mut Session,
        replay: Replay,
    ) -> io::Result<(Times, Vec<Kernel>)> {
        let blocks = self.kernels.blocks.len();
        let plain = last.open.is_none();
        if plain && last.tokens == 0 || last.broken || self.experts.scratches() < 2 * blocks {
            return Err(invalid(
                "A replay needs a finished pass and two scratches for each block".into(),
            ));
        }
        let Self {
            form,
            settings,
            kernels,
            experts,
            store,
            device,
            head_rounded,
            all_scored,
            ..
        } = self;
        *head_rounded &= !replay.rest;
        *all_scored &= !replay.rest;
        spare.tokens = last.tokens - u32::from(plain);
        // No later step may read what this leaves.
        spare.broken = true;
        let parents = last.open.as_ref().map_or(&[None][..], |tree| &tree.parents);
        let chain = attention::Rows::chain(spare.tokens, 1);
        let attended = last.open.as_ref().map_or(&chain, |tree| &tree.attended);
        let rows = parents.len();
        spare.cache.prepare(device, attended)?;
        // SAFETY: every earlier command has ended.
        unsafe { spare.ngram.place(parents) };
        let step = spare.tape.pass(parents);
        let arrived = AtomicBool::new(true);
        let form = Form {
            early: false,
            apart: false,
            ..*form
        };
        let plan = Plan {
            form,
            settings,
            session: spare,
            step: &step,
            attended,
            rows,
            keeps: plain,
            arrived: &arrived,
        };
        // SAFETY: the chain before has finished.
        let mut chain = unsafe {
            experts.begin(
                Pass {
                    rows,
                    session: 0,
                    token: spare.tokens as usize,
                },
                experts.mechanism(),
            )?
        };
        if !replay.waits {
            chain.command().without_barriers();
        }
        // SAFETY: the engine and both sessions outlive this call, which plays them. The
        // expert passes find their groups in the scratches of `last`, and the route of
        // the replay writes to the others.
        unsafe { chain.command().hold() };
        let mut encoder = Encoder {
            chain: &mut chain,
            device,
            parts: Vec::new(),
            apart: false,
            replay: Some(replay),
        };
        if replay.rest {
            kernels.encode(&mut encoder, experts, store, &plan)?;
        } else {
            for index in 0..blocks {
                encoder.command().next_block();
                kernels.experts(&mut encoder, experts, store, index, None)?;
            }
        }
        let ran = chain.command().play(replay.played);
        // SAFETY: the chain only reads the store.
        let finished = unsafe { experts.finish(chain, store)? };
        let kept: &[usize] = if plain { &[0] } else { &[] };
        spare.tape.keep(kept);
        spare.ngram.history.keep(kept.iter().copied());
        Ok((finished.times[0], ran))
    }

    /// Writes the recurrent state with every token of the session. A caller that
    /// copies or replaces the state needs this first.
    pub fn settle(&self, session: &mut Session) -> io::Result<()> {
        let Some(step) = session.tape.settle() else {
            return Ok(());
        };
        let mut command = self.device.command()?;
        for block in &self.kernels.blocks {
            if let Mix::Recurrent { index, weights, .. } = &block.mixer {
                self.kernels.recurrent(
                    &mut command,
                    &self.kernels.exact.recurrent,
                    &step,
                    &session.memory,
                    *index,
                    weights,
                );
            }
        }
        command.commit().wait().map(|_| ())
    }

    /// Changes the kernels of the mixes, those into f32 and those into BF16, and gives
    /// those before. Both norm alike. Without rows in BF16 the second stay unused. For
    /// measurements.
    pub fn replace_mixes(&mut self, [exact, mut rounded]: [StreamMixes; 2]) -> [StreamMixes; 2] {
        if let Some(pieces) = &mut self.kernels.rounded {
            std::mem::swap(&mut pieces.mixes, &mut rounded);
        }
        [
            std::mem::replace(&mut self.kernels.exact.mixes, exact),
            rounded,
        ]
    }

    /// Every later pass copies its streams between two blocks, for `streams_at`. Such a
    /// pass is not the default one: each copy stands behind a barrier, so no block
    /// overlaps the next, and the pass takes longer.
    pub fn trace(&mut self) -> io::Result<()> {
        self.kernels.trace = Some(Trace::new(&self.device, self.kernels.blocks.len())?);
        Ok(())
    }

    /// The four streams of a row of the last pass after so many blocks. Panics without `trace`.
    pub fn streams_at(&self, blocks: usize, row: usize) -> Vec<f32> {
        let trace = self.kernels.trace.as_ref().expect("`trace` comes first");
        assert!(row < MOST_ROWS, "A pass has no row {row}");
        let values = ROW_BYTES / FLOAT;
        // SAFETY: a pass waits for its commands.
        unsafe { trace.rows.read((blocks * MOST_ROWS + row) * values, values) }
    }

    /// The scores of the whole vocabulary after the last step. Panics unless
    /// `Form::scored`, the sampler of `serve` or penalties made that step score all.
    pub fn scores(&self) -> Vec<f32> {
        self.scores_after(0)
    }

    /// The same after a row of the last pass.
    pub fn scores_after(&self, row: usize) -> Vec<f32> {
        assert!(
            self.all_scored,
            "The form leaves the scores of most tokens as estimates"
        );
        // SAFETY: a pass waits for its commands.
        unsafe { self.kernels.head.scores(row) }
    }

    /// The row that the head read in the last step.
    pub fn hidden(&self) -> Vec<f32> {
        self.hidden_after(0)
    }

    /// The same for a row of the last pass.
    pub fn hidden_after(&self, row: usize) -> Vec<f32> {
        let mixed = &self.kernels.work.mixed;
        if self.head_rounded {
            // SAFETY: as above.
            let values: Vec<u16> = unsafe { mixed.read(row * ROW, ROW) };
            return values.into_iter().map(from_bf16).collect();
        }
        // SAFETY: as above.
        unsafe { mixed.read(row * ROW, ROW) }
    }

    fn keeper(store: &Slots, every: Option<Duration>) -> io::Result<Option<KeepAwake>> {
        every.map(|every| store.keep_awake(every)).transpose()
    }

    /// Changes the setting `awake` for the next pass.
    pub fn set_awake(&mut self, every: Option<Duration>) -> io::Result<()> {
        self.awake = Self::keeper(&self.store, every)?;
        self.settings.awake = every;
        Ok(())
    }

    /// Adds what the steps since the last call used to the file of the settings,
    /// for the next process. Without such a file it only forgets it. The text of a
    /// reply is not in the file, but which experts it used is.
    ///
    /// It returns before the file is written, and dropping the engine finishes the
    /// last write. The reply is complete whatever this returns: an error is that of
    /// an earlier write, comes once, and ends the writing.
    pub fn end_reply(&mut self) -> io::Result<()> {
        let reply = self.store.take_uses();
        self.saved
            .as_mut()
            .map_or(Ok(()), |saved| saved.add(&reply))
    }

    /// What the file of uses held at the load, if the settings name one.
    pub fn uses_at_start(&self) -> Option<&UsesAtStart> {
        self.saved.as_ref().map(UsesFile::start)
    }

    /// The complete blocks of four tokens that a row of the last `verify` chose in the
    /// last attention block, for comparisons. None if every row saw the whole text, or
    /// after `keep`.
    pub fn chosen(&self, session: &Session, row: usize) -> Option<Vec<u16>> {
        let rows = &session.open.as_ref()?.attended;
        // SAFETY: a pass waits for its commands.
        chooses(rows)
            .then(|| unsafe { self.kernels.choice.list(Seen::Pass(rows), row) })
            .map(|mut list| {
                // The one after the last complete block.
                list.pop();
                list
            })
    }

    /// For the commands of `keep`.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Changes how many of the best tokens the next passes give, from 1 to `MOST_KEPT`.
    pub fn set_keep(&mut self, keep: usize) -> io::Result<()> {
        if !(1..=MOST_KEPT).contains(&keep) {
            return Err(invalid(format!(
                "A pass gives 1 to {MOST_KEPT} tokens, not {keep}"
            )));
        }
        self.settings.keep = keep;
        Ok(())
    }

    /// Makes the next passes give what `odds` needs for `sampler`, and starts its
    /// random numbers from `seed`.
    pub fn serve(&mut self, sampler: &sampler::Settings, seed: u64) -> io::Result<()> {
        self.set_keep(sampler.kept())?;
        self.settings.wider = sampler.is_wider().then(|| {
            if sampler.is_uncut() {
                Wider::Uncut
            } else {
                Wider::Cut(sampler.temperature as f32)
            }
        });
        // Other numbers than those of the draws, which start from the same seed.
        self.others = Uniforms::new(!seed);
        Ok(())
    }

    /// Makes the next passes of the session change their scores by `penalties`, over
    /// the `prompt` and what follows it. The best tokens, `odds` and `scores` then all
    /// see the changed scores. Comes before the last token of the prompt is read.
    pub fn penalize(
        &self,
        session: &mut Session,
        penalties: Penalties,
        prompt: &[u32],
    ) -> io::Result<()> {
        penalties.validate()?;
        if penalties == Penalties::NONE {
            session.penalties = None;
            return Ok(());
        }
        let history = History::new(penalties, prompt);
        match &mut session.penalties {
            Some(stored) => stored.restart(history),
            none => *none = Some(Stored::new(&self.device, history, self.kernels.vocabulary)?),
        }
        Ok(())
    }

    /// The odds of the tokens after a row of the last pass, whose best tokens are
    /// `best`. `position` is the place in the text of the token to draw, so the same row
    /// gives the same odds however often it is asked. `serve` came before that pass with
    /// the same sampler. Reads the scores of the whole vocabulary only when the selected
    /// tokens do not decide the row.
    pub fn odds(
        &self,
        sampler: &sampler::Settings,
        row: usize,
        position: u32,
        best: &[Candidate],
    ) -> io::Result<Vec<sampler::Share>> {
        if !sampler.is_wider() {
            return sampler.odds(best);
        }
        if sampler.is_uncut() {
            return sampler.odds_with_one_other(
                best,
                &self.scores_after(row),
                self.others.at(position, 0),
            );
        }
        // SAFETY: a pass waits for its commands.
        let whole = unsafe { self.kernels.head.whole(row) };
        match sampler.odds_within(best, whole.into(), WHOLE_ERROR)? {
            Some(odds) => Ok(odds),
            None => sampler.odds_of(&self.scores_after(row)),
        }
    }

    pub fn slots(&self) -> usize {
        self.store.slots()
    }

    pub fn counters(&self) -> Counters {
        self.store.counters()
    }

    /// Takes another expert step of the same device and gives its own, to compare
    /// their forms on one pass.
    pub fn exchange_experts(&mut self, other: &mut ExpertStep) {
        std::mem::swap(&mut self.experts, other);
    }

    /// Takes another choice of blocks and gives its own, to compare the ways to score them on
    /// one pass. The one that comes back still has the lists of the last pass.
    pub fn exchange_choice(&mut self, other: &mut Choice) {
        std::mem::swap(&mut self.kernels.choice, other);
    }

    pub fn experts(&self) -> &ExpertStep {
        &self.experts
    }

    /// To repeat the probe of a step that waits on the host, between two passes.
    pub fn experts_mut(&mut self) -> &mut ExpertStep {
        &mut self.experts
    }
}

impl Session {
    /// Ends a pass on the host. `kept` is a path that `Tree::end` accepts.
    fn advance(&mut self, tree: &Tree, kept: &[usize]) {
        self.tape.keep(kept);
        self.ngram.history.keep(kept.iter().copied());
        if let Some(&last) = kept.last() {
            self.window = tree.windows[last];
        }
        if let Some(Stored { history, .. }) = &mut self.penalties {
            (self.tokens..)
                .zip(kept)
                .for_each(|(position, &row)| history.add(position, tree.tokens[row]));
        }
        self.tokens += kept.len() as u32;
    }

    /// Tokens read.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// The rows kept for the draft, `place` after `place`.
    pub fn captures(&self) -> &View {
        &self.captures
    }

    /// Where `captures` has the row of a token that `Engine::step` read, one of the
    /// last `MOST_ROWS`. A pass of `Engine::verify` writes over these places.
    pub fn place(token: u32) -> usize {
        token as usize % MOST_ROWS
    }

    /// The keys and values of an attention block, counted among those, for comparisons.
    pub fn stored(&self, block: usize) -> io::Result<attention::Read> {
        // SAFETY: a pass waits for its commands, and the caller has waited for `keep`.
        unsafe { self.cache.read(block, self.tokens as usize) }
    }

    /// The bits of the recurrent state of each block, for comparisons.
    pub fn state(&self, index: usize) -> Vec<f32> {
        // SAFETY: a step and `settle` wait for their commands.
        unsafe {
            self.memory
                .state(index)
                .read(0, Recurrent::STATE_BYTES / FLOAT)
        }
    }
}

/// What the kernels need to know of one pass.
struct Plan<'a> {
    form: Form,
    settings: &'a Settings,
    session: &'a Session,
    step: &'a Step,
    attended: &'a attention::Rows,
    rows: usize,
    /// Whether the pass makes its only row a token of the text.
    keeps: bool,
    /// Set once the packed n-gram rows are in their place.
    arrived: &'a AtomicBool,
}

impl Plan<'_> {
    /// Whether the host commits what it has encoded up to this block.
    fn ends_command(&self, block: usize) -> bool {
        let Form {
            early,
            blocks,
            apart,
            ..
        } = self.form;
        early
            && !apart
            && blocks > 0
            && block >= NGRAM_BLOCK
            && (block + 1 - NGRAM_BLOCK).is_multiple_of(blocks)
            && self.arrived.load(Ordering::Acquire)
    }
}

/// The chain, with what each of its commands computes when the parts run apart.
struct Encoder<'a> {
    chain: &'a mut Chain,
    device: &'a Device,
    parts: Vec<Part>,
    apart: bool,
    /// Takes the experts of the step before.
    replay: Option<Replay>,
}

impl Encoder<'_> {
    fn command(&mut self) -> &mut Command {
        self.chain.command()
    }

    /// Ends a group of `part`. What follows waits for it.
    fn end(&mut self, part: Part) -> io::Result<()> {
        if self.apart {
            return self.split(part);
        }
        self.command().barrier();
        Ok(())
    }

    /// Ends a group of `part`. What follows may run beside it.
    fn beside(&mut self, part: Part) -> io::Result<()> {
        if self.apart {
            self.split(part)
        } else {
            Ok(())
        }
    }

    fn split(&mut self, part: Part) -> io::Result<()> {
        self.parts.push(part);
        self.chain.split(self.device)
    }
}

impl Kernels {
    fn new(
        device: &Device,
        weights: &Weights,
        embedding_table: Table,
        trunk: &Trunk<'_>,
        settings: &Settings,
    ) -> io::Result<Self> {
        let matrix = |tensor| Matrix::new(weights, tensor);
        let (mut recurrent, mut attention) = (0.., 0..);
        let next =
            |counter: &mut std::ops::RangeFrom<usize>| counter.next().expect("a range without end");
        let blocks = trunk
            .layers
            .iter()
            .map(|layer| {
                Ok(Block {
                    mixer_mix: MixWeights::new(weights, &layer.mixer_mix)?,
                    mixer: match &layer.mixer {
                        Mixer::Recurrent(own) => Mix::Recurrent {
                            index: next(&mut recurrent),
                            projection: matrix(own.qkv_gate)?,
                            gates: matrix(own.beta_alpha)?,
                            weights: recurrent::Weights::new(weights, own)?,
                            output: matrix(own.output)?,
                        },
                        Mixer::Attention(own) => Mix::Attention {
                            index: next(&mut attention),
                            queries: matrix(own.q)?,
                            keys: matrix(own.k)?,
                            values: matrix(own.v)?,
                            index_keys: matrix(own.indexer_k)?,
                            index_queries: matrix(own.indexer_q)?,
                            norms: [
                                weights.view(own.q_norm)?.clone(),
                                weights.view(own.k_norm)?.clone(),
                                weights.view(own.indexer_k_norm)?.clone(),
                            ],
                            index_query_norm: weights.view(own.indexer_q_norm)?.clone(),
                            output: matrix(own.output)?,
                        },
                    },
                    expert_mix: MixWeights::new(weights, &layer.expert_mix)?,
                    experts: Matrices::new(weights, &layer.experts)?,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;

        let head = Shape::of(trunk.output);
        let mut shapes = Vec::new();
        for block in &blocks {
            let (apart, added) = block.mixer.matrices();
            shapes.extend(apart.into_iter().map(|matrix| (matrix.shape, false)));
            // A plain row, for a mix that adds it.
            shapes.extend([(added.shape, true), (added.shape, false)]);
        }
        let exact = {
            let alike = |stage| settings.in_registers(stage);
            let attention = attention::Kernels::new(device)?;
            Pieces {
                products: if alike(Stage::Products) {
                    DenseProducts::alike(device, &shapes)?
                } else {
                    DenseProducts::new(device, &shapes)?
                },
                mixes: if alike(Stage::Mixes) {
                    StreamMixes::alike(device)?
                } else {
                    StreamMixes::new(device)?
                },
                recurrent: Recurrent::new(device)?,
                attention: if alike(Stage::Attention) {
                    attention.always(attention::Form::Registers { heads: 1 })
                } else {
                    attention
                },
            }
        };
        let ngram = if settings.in_registers(Stage::Ngram) {
            NgramKernels::alike(device)?
        } else {
            NgramKernels::new(device)?
        };
        let units =
            device.name() == HARDWARE && !settings.registers && settings.register_stages.is_empty();
        let rounded = units
            .then(|| {
                io::Result::Ok(Pieces {
                    products: DenseProducts::over_bf16(device, &shapes)?,
                    mixes: StreamMixes::into_bf16(device)?,
                    recurrent: Recurrent::into_bf16(device)?,
                    attention: attention::Kernels::compile(device, &[("ROUNDED", 1)])?
                        .sharing(&exact.attention),
                })
            })
            .transpose()?;
        let rows = |bytes: usize| io::Result::Ok(device.buffer(MOST_ROWS * bytes)?.whole());
        let embedded = Some(embedding_table.staged())
            .filter(|&bytes| bytes > 0)
            .map(rows)
            .transpose()?;
        Ok(Self {
            vocabulary: head.outputs,
            embedding: Embedding::new(device)?,
            embedding_table,
            exact,
            rounded,
            choice: Choice::new(device)?,
            ngram,
            ngram_tensors: NgramTensors::new(weights, &trunk.ngram)?,
            blocks,
            output_mix: MixWeights::new(weights, &trunk.output_mix)?,
            // SAFETY: no command uses the weights before the engine is there.
            head: unsafe {
                Head::new(
                    device,
                    weights.view(trunk.output)?,
                    head,
                    MOST_ROWS,
                    settings.in_registers(Stage::Head),
                )?
            },
            work: Work {
                tokens: rows(size_of::<u32>())?,
                embedded,
                streams: rows(ROW_BYTES)?,
                mixed: rows(ROW * FLOAT)?,
                projected: rows(Recurrent::PROJECTED_BYTES)?,
                gates: rows(Recurrent::GATE_BYTES)?,
                queries: rows(OUTPUT_WIDTH * FLOAT)?,
                gated: rows(OUTPUT_WIDTH * FLOAT)?,
                scratch: Scratch::new(device)?,
                best: rows(Selection::bytes(MOST_KEPT, 1))?,
            },
            mixers: None,
            trace: None,
        })
    }

    /// The whole pass. Every group ends with a wait but the last.
    fn encode(
        &self,
        encoder: &mut Encoder<'_>,
        experts: &mut ExpertStep,
        store: &mut Slots,
        plan: &Plan<'_>,
    ) -> io::Result<()> {
        let work = &self.work;
        let (settings, ngram, count) = (plan.settings, &plan.session.ngram, plan.rows);
        // With an early first command the rows can still be on their way here.
        let rows_ready = !plan.form.early || plan.form.apart;
        self.embedding.encode(
            encoder.command(),
            self.embedding_table.matrix(work.embedded.as_ref()),
            &work.tokens,
            &work.streams,
            count,
        );
        if rows_ready {
            encoder.beside(Part::Embedding)?;
            self.ngram.decode(encoder.command(), ngram, count);
        }
        encoder.end(if rows_ready {
            Part::Ngram
        } else {
            Part::Embedding
        })?;
        if let Some(trace) = &self.trace {
            trace.encode(encoder.command(), &work.streams, 0, count)?;
        }

        let (hidden, rounded) = (
            Rows {
                view: &work.mixed,
                stride: ROW,
            },
            plan.form.rounded,
        );
        // Every set of mixes norms alike.
        let plain = if self.exact.mixes.adds(count) {
            plan.form.plain
        } else {
            Plain::None
        };
        // The row of the experts that the next mix still has to add.
        let mut left = None;
        for (index, block) in self.blocks.iter().enumerate() {
            encoder.command().next_block();
            if index == 0 && rows_ready {
                // The products read no stream.
                self.ngram
                    .products(encoder.command(), &self.ngram_tensors, ngram, count);
                encoder.beside(Part::Ngram)?;
            }
            if index == NGRAM_BLOCK {
                if !rows_ready {
                    encoder.chain.split(encoder.device)?;
                    self.ngram.decode(encoder.command(), ngram, count);
                    encoder.end(Part::Ngram)?;
                    self.ngram
                        .products(encoder.command(), &self.ngram_tensors, ngram, count);
                    encoder.end(Part::Ngram)?;
                }
                self.ngram.gate(
                    encoder.command(),
                    &self.ngram_tensors,
                    ngram,
                    &work.streams,
                    count,
                );
                encoder.end(Part::Ngram)?;
                self.ngram.add(
                    encoder.command(),
                    &self.ngram_tensors,
                    ngram,
                    &work.streams,
                    count,
                );
                encoder.end(Part::Ngram)?;
            }

            // The draft reads what this mixer reads, so the mix goes to its place
            // there. The captured rows of a token stand together.
            let captured = settings
                .captures
                .iter()
                .position(|&before| before + 1 == index);
            let mixed = match captured {
                Some(place) => {
                    let (blocks, captures) = (settings.captures.len(), &plan.session.captures);
                    let first = if plan.keeps {
                        Session::place(plan.session.tokens)
                    } else {
                        0
                    };
                    let start = (first * blocks + place) * ROW * FLOAT;
                    (
                        captures.part(start, captures.length() - start)?,
                        blocks * ROW,
                    )
                }
                None => (work.mixed.clone(), ROW),
            };
            let mixed = Rows {
                view: &mixed.0,
                stride: mixed.1,
            };
            let before = if captured.is_some() {
                &self.exact
            } else {
                self.pieces(rounded.mixed, count)
            };
            self.mix(encoder, &before.mixes, &block.mixer_mix, left, mixed, count)?;
            // The mixer has read its row by the time it writes this one.
            let branch = (plain != Plain::None).then_some(&work.mixed);
            self.mixer(encoder, plan, &block.mixer, &before.products, mixed, branch)?;

            // The router reads these in f32, and rounds them for the experts itself.
            self.mix(
                encoder,
                &self.exact.mixes,
                &block.expert_mix,
                branch,
                hidden,
                count,
            )?;
            left = (plain == Plain::All && index + 1 != NGRAM_BLOCK).then_some(&work.gated);
            self.experts(encoder, experts, store, index, left)?;
            if let Some(trace) = &self.trace {
                assert!(
                    left.is_none(),
                    "The streams still lack the experts of block {index}"
                );
                trace.encode(encoder.command(), &work.streams, index + 1, count)?;
            }
            if plan.ends_command(index) {
                encoder.chain.split(encoder.device)?;
            }
        }

        if plan.keeps {
            // Every attention block has run.
            self.exact
                .attention
                .keep(encoder.command(), &plan.session.cache, plan.attended, 0);
            encoder.beside(Part::Attention)?;
        }
        let last = self.pieces(rounded.head, count);
        self.mix(encoder, &last.mixes, &self.output_mix, left, hidden, count)?;
        let in_bf16 = self.rounded.is_some() && count >= rounded.head;
        self.encode_head(
            encoder.command(),
            hidden,
            in_bf16,
            plan.session,
            settings,
            plan.form.scored,
            count,
        );
        if encoder.apart {
            encoder.parts.push(Part::Head);
        }
        Ok(())
    }

    /// The best tokens after rows of the output mix, into `Work::best`. `rounded` says that
    /// the rows are in BF16.
    #[allow(clippy::too_many_arguments)] // The rows, and what the request asks of them.
    fn encode_head(
        &self,
        command: &mut Command,
        hidden: Rows<'_>,
        rounded: bool,
        session: &Session,
        settings: &Settings,
        scored: Scored,
        count: usize,
    ) {
        let best = &self.work.best;
        if needs_every_score(session, settings) {
            let temperature = match settings.wider {
                Some(Wider::Cut(temperature)) => Some(temperature),
                Some(Wider::Uncut) | None => None,
            };
            self.head.encode_all(
                command,
                hidden,
                rounded,
                session.penalties.as_ref(),
                temperature,
                settings.keep,
                best,
                count,
            );
        } else {
            self.head.encode(
                command,
                hidden,
                rounded,
                None,
                settings.keep,
                best,
                count,
                scored,
            );
        }
    }

    /// The expert step of a block, added into the streams, or written to `branch`.
    fn experts(
        &self,
        encoder: &mut Encoder<'_>,
        experts: &mut ExpertStep,
        store: &mut Slots,
        index: usize,
        branch: Option<&View>,
    ) -> io::Result<()> {
        let (work, matrices) = (&self.work, &self.blocks[index].experts);
        let output = if branch.is_some() {
            Output::Row
        } else {
            Output::Streams
        };
        let operands = Operands {
            input: &work.mixed,
            stream_weights: &work.scratch.weights,
            streams: branch.unwrap_or(&work.streams),
            output,
        };
        let Some(replay) = encoder.replay else {
            // SAFETY: a session steps alone, and the engine changes the store here only.
            unsafe { experts.encode(encoder.chain, store, index, matrices, operands)? };
            return encoder.end(Part::Experts);
        };
        if replay.rest {
            experts.encode_route_again(
                encoder.chain,
                store,
                index,
                self.blocks.len() + index,
                matrices,
                operands,
            );
            encoder.end(Part::Experts)?;
        }
        if replay.passes {
            experts.encode_again(encoder.chain, store, index, matrices, operands);
            encoder.end(Part::Experts)?;
        }
        Ok(())
    }

    /// Both halves, of which the first adds the output `added` of a mixer into the streams.
    #[allow(clippy::too_many_arguments)]
    fn mix(
        &self,
        encoder: &mut Encoder<'_>,
        mixes: &StreamMixes,
        weights: &MixWeights,
        added: Option<&View>,
        mixed: Rows<'_>,
        rows: usize,
    ) -> io::Result<()> {
        let Work {
            streams, scratch, ..
        } = &self.work;
        mixes.encode_down(encoder.command(), weights, streams, added, scratch, rows);
        encoder.end(Part::Mixes)?;
        mixes.encode_up(encoder.command(), weights, streams, scratch, mixed, rows);
        encoder.end(Part::Mixes)
    }

    /// The pieces for rows that are in BF16 `from` some size of a pass on.
    fn pieces(&self, from: usize, rows: usize) -> &Pieces {
        self.rounded
            .as_ref()
            .filter(|_| rows >= from)
            .unwrap_or(&self.exact)
    }

    /// The recurrent step or the attention of a block, added into the streams, or
    /// written to `branch`. `inputs` has the products that read `mixed`.
    fn mixer(
        &self,
        encoder: &mut Encoder<'_>,
        plan: &Plan<'_>,
        mixer: &Mix,
        inputs: &DenseProducts,
        mixed: Rows<'_>,
        branch: Option<&View>,
    ) -> io::Result<()> {
        let (work, count) = (&self.work, plan.rows);
        let after = self.pieces(plan.form.rounded.gated, count);
        let (products, own, output) = match mixer {
            Mix::Recurrent {
                index,
                projection,
                gates,
                weights,
                output,
            } => {
                product(encoder, inputs, projection, mixed, &work.projected, count);
                product(encoder, inputs, gates, mixed, &work.gates, count);
                encoder.end(Part::RecurrentProducts)?;
                self.recurrent(
                    encoder.command(),
                    &after.recurrent,
                    plan.step,
                    &plan.session.memory,
                    *index,
                    weights,
                );
                (Part::RecurrentProducts, Part::Recurrent, output)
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
                let span = |first: usize, width: usize| {
                    work.projected
                        .part(count * first * FLOAT, count * width * FLOAT)
                };
                let rows = [
                    span(0, QUERY_WIDTH)?,
                    span(QUERY_WIDTH, KEY_WIDTH)?,
                    span(QUERY_WIDTH + KEY_WIDTH, KEY_WIDTH)?,
                ];
                let cache = &plan.session.cache;
                for (matrix, output) in [queries, keys, values].into_iter().zip(&rows) {
                    product(encoder, inputs, matrix, mixed, output, count);
                }
                product(
                    encoder,
                    inputs,
                    index_keys,
                    mixed,
                    &cache.index_rows(*index)?,
                    count,
                );
                // Every row sees the whole text while it is short.
                let seen = chooses(plan.attended).then_some(Seen::Pass(plan.attended));
                let scoring = span(QUERY_WIDTH + 2 * KEY_WIDTH, INDEX_QUERY_WIDTH)?;
                if seen.is_some() {
                    product(encoder, inputs, index_queries, mixed, &scoring, count);
                }
                encoder.end(Part::AttentionProducts)?;
                let step = attention::Step {
                    cache,
                    block: *index,
                    rows: plan.attended,
                    products: attention::Products {
                        queries: &rows[0],
                        keys: &rows[1],
                        values: &rows[2],
                    },
                    queries: &work.queries,
                };
                self.exact
                    .attention
                    .store(encoder.command(), &step, norms.each_ref())?;
                if let Some(seen) = seen {
                    encoder.beside(Part::Attention)?;
                    self.choice.score(
                        encoder.command(),
                        cache,
                        *index,
                        seen,
                        &scoring,
                        [index_query_norm, &norms[2]],
                    )?;
                    encoder.end(Part::Choice)?;
                    self.choice.select(encoder.command(), cache, *index, seen);
                    encoder.end(Part::Choice)?;
                    self.choice
                        .attend(&after.attention, encoder.command(), &step, &work.gated);
                } else {
                    encoder.end(Part::Attention)?;
                    after
                        .attention
                        .attend(encoder.command(), &step, &work.gated);
                }
                (Part::AttentionProducts, Part::Attention, output)
            }
        };
        encoder.end(own)?;
        let input = Rows {
            view: &work.gated,
            stride: output.shape.inputs,
        };
        match branch {
            Some(branch) => product(encoder, &after.products, output, input, branch, count),
            None => after.products.encode_add(
                encoder.command(),
                output.shape,
                &output.view,
                input,
                &work.streams,
                &work.scratch.weights,
                count,
            ),
        }
        encoder.end(products)
    }

    fn recurrent(
        &self,
        command: &mut Command,
        kernel: &Recurrent,
        step: &Step,
        memory: &Memory,
        index: usize,
        weights: &recurrent::Weights,
    ) {
        let Work {
            projected,
            gates,
            gated,
            ..
        } = &self.work;
        kernel.encode(
            command, step, memory, index, weights, projected, gates, gated,
        );
    }
}

fn product(
    encoder: &mut Encoder<'_>,
    products: &DenseProducts,
    matrix: &Matrix,
    input: Rows<'_>,
    output: &View,
    rows: usize,
) {
    let output = Rows {
        view: output,
        stride: matrix.shape.outputs,
    };
    products.encode(
        encoder.command(),
        matrix.shape,
        &matrix.view,
        input,
        output,
        rows,
    );
}
