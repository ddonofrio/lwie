use super::pass::{invalid, Tree};
use super::{Part, Wait};
use crate::attention::{self, Cache, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH};
use crate::decode::from_bf16;
use crate::dense::Weights;
use crate::dense_product::{prepare, Beside, DenseProducts, Rows, Shape, Signal, MOST_ROWS};
use crate::early_mix::EarlyMix;
use crate::embedding::{Embedding, ROW_BYTES};
use crate::expert_step::{Chain, ExpertStep, Finished, Matrices, Mechanism, Operands, Options, Pass};
use crate::expert_store::{Counters, ExpertFiles, Reading, Recent, Slots};
use crate::gguf::Tensor;
use crate::metal::{Command, Device, Times, View};
use crate::ngram::kernels::{Kernels as NgramKernels, State as NgramState, Tensors as NgramTensors};
use crate::model::Model;
use crate::ngram::store::{Reads, RowStore, Window, TOKEN_BYTES};
use crate::output::{Candidate, Head, Selection};
use crate::qwen4::{bind, Mixer, Trunk, NGRAM_BLOCK, WIDTH};
use crate::recurrent::{self, Memory, Recurrent, Step, Tape};
use crate::reference::DRAFT_BLOCKS;
use crate::signals::{Count, Signals};
use crate::stream_mix::{MixWeights, Scratch, StreamMixes};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const FLOAT: usize = size_of::<f32>();
const ROW: usize = WIDTH as usize;

/// What a load fixes.
#[derive(Debug, Clone)]
pub struct Settings {
    /// Best tokens that a step gives.
    pub keep: usize,
    /// Blocks whose output a session keeps for the draft, as the next mixer reads it.
    pub captures: Vec<usize>,
    /// Computes in registers, without the matrix units, and in the same way for
    /// every size of a pass. The number of rows then no longer chooses the
    /// arithmetic, which checks for equal results need. It is slower.
    pub registers: bool,
    /// Also compiles the kernels that `Form::rounded` needs. Not with
    /// `registers` or `head_registers`.
    pub rounded: bool,
    /// The same for the product of the head alone, to tell its share of a difference.
    pub head_registers: bool,
    pub experts: Options,
    /// Compiles the kernels that `Form::early_mix` and `Form::early_state` need. Not
    /// with `registers`.
    pub overlap: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            keep: 20, captures: DRAFT_BLOCKS.to_vec(), registers: false, rounded: false, head_registers: false,
            experts: Options::default(), overlap: false,
        }
    }
}

/// The rows of the fewest tokens in a pass from which on they are stored in BF16.
/// The matrix units round the rows of a dense product anyway, so from eight rows on
/// the results keep their bits. A smaller pass has products in registers, which lose
/// precision.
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

    /// All rows of passes of `rows` tokens or more.
    pub const fn from(rows: usize) -> Self {
        Self { mixed: rows, gated: rows, head: rows }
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
    /// Needs `Settings::rounded`.
    pub rounded: Rounded,
    /// Runs each part in a command of its own, to time it. A step then takes longer.
    pub apart: bool,
    /// Starts a mix beside the product that still adds into its streams. The sums
    /// of the mix have another order, so the results differ by rounding.
    pub early_mix: bool,
    /// Starts each head of a recurrent step beside the products of its inputs.
    pub early_state: bool,
    /// Starts the products that a mixer reads beside the mix that writes their row.
    /// Each waits for the columns that it multiplies next, so the sums keep their order.
    pub early_inputs: bool,
    /// Starts the output product of a mixer beside the recurrent step or the attention
    /// before it, in the same way.
    pub early_output: bool,
    /// Starts the route of the experts beside the mix that writes its rows. Each of its
    /// SIMD groups waits for 512 columns.
    pub early_route: bool,
    /// Computes the n-gram gates and adds the stage in one dispatch.
    pub joined_gate: bool,
    /// Computes the shared expert of a block beside its route, which it does not depend
    /// on. Not with `early_route`.
    pub shared_beside: bool,
    /// In a pass that writes the recurrent state, applies the kept rows and writes
    /// it beside the mix before the step.
    pub settle_beside: bool,
    pub held: Held,
}

/// Which barriers stand although a form can go without them. Then nothing overlaps, and
/// the time shows what the kernels of the form cost. For measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Held {
    No,
    /// Those of `early_state`, `early_inputs`, `early_output` and `early_route`. The second
    /// dispatch looks at the counts and finds them complete.
    Yes,
    /// The same, before the usual kernel, which looks at no counts.
    Unread,
}

impl Form {
    /// Whether the kernels of a form look for the counts.
    fn reads(&self, form: bool) -> bool {
        form && self.held != Held::Unread
    }

    fn overlaps(&self) -> bool {
        self.early_mix || self.early_state || self.early_inputs || self.early_output || self.early_route || self.shared_beside
    }
}

impl Default for Form {
    fn default() -> Self {
        Self {
            early: true, blocks: 0, patience: recurrent::PATIENCE, host_step: false, rounded: Rounded::NEVER, apart: false,
            early_mix: false, early_state: false, early_inputs: false, early_output: false, early_route: false, shared_beside: false, settle_beside: false, joined_gate: false, held: Held::No,
        }
    }
}

/// What of the last step `Engine::replay` runs again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Replay {
    /// Whether each dispatch waits for those that it reads from.
    pub waits: bool,
    /// The only wait to leave out.
    pub without: Option<Wait>,
    /// Whether each barrier names its buffers.
    pub listed: bool,
    /// The products of the experts.
    pub passes: bool,
    /// Everything else.
    pub rest: bool,
}

struct Matrix {
    shape: Shape,
    view: View,
}

impl Matrix {
    fn new(weights: &Weights, tensor: &Tensor) -> io::Result<Self> {
        Ok(Self { shape: Shape::of(tensor), view: weights.view(tensor)?.clone() })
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
        norms: [View; 3],
        output: Matrix,
    },
}

impl Mix {
    /// The matrices whose outputs stay apart, and the one that adds into the streams.
    fn matrices(&self) -> (Vec<&Matrix>, &Matrix) {
        match self {
            Self::Recurrent { projection, gates, output, .. } => (vec![projection, gates], output),
            Self::Attention { queries, keys, values, index_keys, output, .. } => (vec![queries, keys, values, index_keys], output),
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
    streams: View,
    mixed: View,
    projected: View,
    gates: View,
    queries: View,
    /// What the output matrix of a mixer reads.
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

/// The kernels that start on what the dispatch before them has finished.
struct Overlap {
    signals: Signals,
    /// For the matrices around a mixer, those that count, those that follow, and those
    /// that do both.
    products: [DenseProducts; 3],
    mix: EarlyMix,
    /// Second halves that count, after the usual first half.
    mixes: StreamMixes,
    /// Second halves after the early one, without counts and with them.
    after_early: [StreamMixes; 2],
    /// In the same order.
    recurrent: [Recurrent; 3],
    attention: attention::Kernels,
}

const SIGNALLED: [Signal; 3] =
    [Signal { counts: true, follows: false }, Signal { counts: false, follows: true }, Signal { counts: true, follows: true }];

/// Of `kernels` in the order of `SIGNALLED`, those for a signal.
fn signalled<T>(kernels: &[T; 3], counts: bool, follows: bool) -> &T {
    &kernels[SIGNALLED.iter().position(|&signal| signal == Signal { counts, follows }).expect("something overlaps")]
}

/// What every step encodes, but for the experts.
struct Kernels {
    overlap: Option<Overlap>,
    vocabulary: usize,
    embedding: Embedding,
    embedding_matrix: View,
    exact: Pieces,
    rounded: Option<Pieces>,
    ngram: NgramKernels,
    ngram_tensors: NgramTensors,
    blocks: Vec<Block>,
    output_mix: MixWeights,
    head: Head,
    head_matrix: View,
    /// The product of the head, when it is apart from the others.
    head_product: Option<DenseProducts>,
    work: Work,
}

pub struct Engine {
    pub form: Form,
    settings: Settings,
    kernels: Kernels,
    experts: ExpertStep,
    store: Slots,
    rows: RowStore,
    device: Device,
    /// Whether the last pass stored the rows of the head in BF16.
    head_rounded: bool,
}

/// What one text has left behind.
pub struct Session {
    tokens: u32,
    window: Window,
    tape: Tape,
    memory: Memory,
    cache: Cache,
    ngram: NgramState,
    /// A place for each of the last `MOST_ROWS` tokens, with the row of every
    /// captured block one after another.
    captures: View,
    /// The rows of the last `verify`, until `keep`.
    open: Option<Tree>,
    /// Set while a pass runs. It stays set after an error.
    broken: bool,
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
}

impl Engine {
    /// Rewrites the dense matrices in the order of the kernels, so the weights
    /// serve one engine.
    ///
    /// # Safety
    /// The weights have the order of the file, and nothing else uses them.
    pub unsafe fn new(
        device: &Device, weights: &Weights, trunk: &Trunk<'_>, store: Slots, rows: RowStore, settings: Settings,
    ) -> io::Result<Self> {
        if trunk.layers.len() <= NGRAM_BLOCK || settings.captures.iter().any(|&block| block + 1 >= trunk.layers.len()) {
            return Err(invalid("The model has too few blocks for the n-gram rows or the captured blocks".into()));
        }
        if settings.rounded && (settings.registers || settings.head_registers) {
            return Err(invalid("Rows in BF16 would make the size of a pass choose the arithmetic".into()));
        }
        let mut arranged = Vec::new();
        for layer in &trunk.layers {
            arranged.extend([layer.mixer_mix.down, layer.mixer_mix.up, layer.expert_mix.down, layer.expert_mix.up]);
            match &layer.mixer {
                Mixer::Recurrent(own) => arranged.extend([own.qkv_gate, own.beta_alpha, own.output]),
                Mixer::Attention(own) => arranged.extend([own.q, own.k, own.v, own.indexer_k, own.output]),
            }
        }
        arranged.extend([trunk.output_mix.down, trunk.output_mix.up, trunk.output]);
        // SAFETY: the caller's promise, and no tensor is named twice.
        unsafe { prepare(weights, &arranged)? };
        if settings.overlap && settings.registers {
            return Err(invalid("The kernels that overlap have no form in registers alone".into()));
        }
        let experts = Options {
            registers: settings.registers || settings.experts.registers, counted: settings.overlap, ..settings.experts.clone()
        };

        Ok(Self {
            kernels: Kernels::new(device, weights, trunk, &settings)?,
            experts: ExpertStep::new(device, &experts)?,
            form: Form::default(),
            settings, store, rows,
            device: device.clone(),
            head_rounded: false,
        })
    }

    /// The engine of a loaded model on the supported machine. The store takes the
    /// slots that the plan has at `tokens` tokens, and starts full.
    pub fn load(model: Model, tokens: u64, settings: Settings) -> io::Result<Self> {
        let Model { plan, dense, directory, device, .. } = model;
        let trunk = bind(&directory).map_err(io::Error::other)?.trunk;
        let slots = plan.slots(tokens) as usize;
        let files = ExpertFiles::open(&directory, &trunk, Reading::default())?;
        let mut store = Slots::new(&device, files, slots, Box::new(Recent::new(slots)))?;
        store.fill()?;
        let rows = RowStore::open(&directory, &trunk.ngram, plan.parts.ngram_cache, Reads::default())?;
        // SAFETY: the model was loaded for this engine and has run nothing.
        unsafe { Self::new(&device, &dense, &trunk, store, rows, settings) }
    }

    /// A session without tokens.
    pub fn session(&self) -> io::Result<Session> {
        let recurrent = self.kernels.blocks.iter().filter(|block| matches!(block.mixer, Mix::Recurrent { .. })).count();
        let capture = self.settings.captures.len().max(1) * ROW * FLOAT;
        Ok(Session {
            tokens: 0,
            window: Window::START,
            tape: Tape::new(self.form.patience),
            memory: Memory::new(&self.device, recurrent)?,
            cache: Cache::new(&self.device)?,
            ngram: NgramState::new(&self.device, MOST_ROWS)?,
            captures: self.device.buffer(MOST_ROWS * capture)?.whole(),
            open: None,
            broken: false,
        })
    }

    /// Reads one token and gives the best ones to follow. After an error the
    /// session cannot go on.
    pub fn step(&mut self, session: &mut Session, token: u32) -> io::Result<Stepped> {
        let tree = self.tree(session, &[token], &[None])?;
        let Stepped { mut best, total, encode, fetch, groups, times, parts, reads, waits, repeated } = self.pass(session, &tree, true)?;
        session.advance(&tree, &[0]);
        let best = best.pop().expect("a pass has a row");
        Ok(Stepped { best, total, encode, fetch, groups, times, parts, reads, waits, repeated })
    }

    /// Reads up to `MOST_ROWS` tokens in one pass and gives the best ones to follow
    /// each. `parents` names for each token the earlier one of the pass that it
    /// follows, or none for one that follows the text. The text stays as it was
    /// until `keep` says which of the tokens belong to it.
    ///
    /// `Session::captures` then has the captured rows of token `row` of the pass at
    /// place `row`. After an error the session cannot go on.
    pub fn verify(&mut self, session: &mut Session, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<Stepped<Vec<Vec<Candidate>>>> {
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
    pub unsafe fn keep(&self, command: &mut Command, session: &mut Session, kept: &[usize]) -> io::Result<()> {
        let tree = session.open.as_ref().ok_or_else(|| invalid("No pass waits for its kept rows".into()))?;
        if let Some(last) = tree.end(kept)? {
            self.kernels.exact.attention.keep(command, &session.cache, &tree.attended, last);
        }
        let tree = session.open.take().expect("it was there");
        session.advance(&tree, kept);
        Ok(())
    }

    /// The rows of the next pass, if the session can read them.
    fn tree(&self, session: &Session, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<Tree> {
        if session.broken {
            return Err(invalid("An earlier pass of this session failed".into()));
        }
        if session.open.is_some() {
            return Err(invalid("The pass before has to say which rows it keeps".into()));
        }
        if let Some(token) = tokens.iter().find(|&&token| token as usize >= self.kernels.vocabulary) {
            return Err(invalid(format!("Token {token} is outside the vocabulary")));
        }
        Tree::new(session.tokens, session.window, tokens, parents)
    }

    /// Runs a pass, a second time if an expert came too late. The caller then
    /// advances the session. A pass that `keeps` commits its only row itself.
    fn pass(&mut self, session: &mut Session, tree: &Tree, keeps: bool) -> io::Result<Stepped<Vec<Vec<Candidate>>>> {
        let Rounded { mixed, gated, head } = self.form.rounded;
        if tree.rows() >= mixed.min(gated).min(head) && self.kernels.rounded.is_none() {
            return Err(invalid("The settings of this engine leave out the rows in BF16".into()));
        }
        if self.form.overlaps() && self.kernels.overlap.is_none() {
            return Err(invalid("The settings of this engine leave out the kernels that overlap".into()));
        }
        if self.form.overlaps() && tree.rows() >= mixed.min(gated) {
            return Err(invalid("The products that overlap have no form for rows in BF16".into()));
        }
        if self.form.early_route && self.form.shared_beside {
            return Err(invalid("The shared expert does not wait for the mix as an early route does".into()));
        }
        self.head_rounded = tree.rows() >= head;
        session.broken = true;
        let mechanism = if self.form.host_step { Mechanism::HostStep } else { self.experts.mechanism() };
        let (mut stepped, mut stalled) = self.run(session, tree, keeps, mechanism, self.form)?;
        if stalled {
            session.advance(tree, &[]);
            let form = Form { early_mix: false, early_state: false, early_inputs: false, early_output: false, early_route: false, shared_beside: false, ..self.form };
            (stepped, stalled) = self.run(session, tree, keeps, Mechanism::HostStep, form)?;
            stepped.repeated = true;
        }
        if stalled {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "An expert did not arrive"));
        }
        session.broken = false;
        Ok(stepped)
    }

    /// Runs a pass once. The second result tells that its outputs are wrong.
    fn run(
        &mut self, session: &mut Session, tree: &Tree, keeps: bool, mechanism: Mechanism, form: Form,
    ) -> io::Result<(Stepped<Vec<Vec<Candidate>>>, bool)> {
        let start = Instant::now();
        let Self { settings, kernels, experts, store, rows, device, .. } = self;
        let count = tree.rows();
        session.cache.prepare(device, &tree.attended)?;
        // SAFETY: every earlier pass has waited for its commands, and the one of
        // `keep` uses neither.
        unsafe {
            session.ngram.place(&tree.parents);
            kernels.work.tokens.write(0, &tree.tokens);
        }
        let step = session.tape.pass(&tree.parents);
        let arrived = AtomicBool::new(false);
        let plan = Plan { form, settings, session, step: &step, attended: &tree.attended, rows: count, keeps, arrived: &arrived };
        if let Some(overlap) = &kernels.overlap {
            overlap.signals.reset();
        }

        let packed = session.ngram.packed.part(0, count * TOKEN_BYTES)?;
        let mut fetch = || {
            let start = Instant::now();
            // SAFETY: no command that reads the rows is committed before this ends.
            let fetched = rows.fetch(&tree.windows, unsafe { packed.bytes_mut() });
            fetched.map(|fetched| {
                arrived.store(true, Ordering::Release);
                (start.elapsed(), fetched.read)
            })
        };
        // SAFETY: the chain before has finished.
        let mut chain = unsafe { experts.begin(Pass { rows: count, session: 0, token: session.tokens as usize }, mechanism)? };
        let mut encoder = Encoder { chain: &mut chain, device, parts: Vec::new(), apart: form.apart, replay: None };
        // These commit commands on the way.
        let fetched = if form.apart || mechanism == Mechanism::HostStep {
            let fetched = fetch()?;
            kernels.encode(&mut encoder, experts, store, &plan)?;
            Ok(fetched)
        } else {
            std::thread::scope(|scope| {
                let fetching = scope.spawn(fetch);
                let encoded = kernels.encode(&mut encoder, experts, store, &plan);
                let fetched = fetching.join().expect("the fetch does not panic");
                encoded.and(Ok(fetched))
            })?
        };
        let parts = encoder.parts;
        let encode = start.elapsed();
        // The first command can already run, so the chain also ends when the fetch failed.
        // SAFETY: the chain is of this pass, and only it uses the store.
        let finished = unsafe { experts.finish(chain, store) };
        let (fetch, groups) = fetched?;
        let Finished { times, reads, waits, stalled } = finished?;
        let stalled = stalled || kernels.overlap.as_ref().is_some_and(|overlap| overlap.signals.lost());
        // SAFETY: the commands of the pass have ended.
        let best = (0..count).map(|row| unsafe { Selection::read(&kernels.work.best, settings.keep, row) }).collect();
        Ok((Stepped { best, total: start.elapsed(), encode, fetch, groups, times, parts, reads, waits, repeated: false }, stalled))
    }

    /// Runs dispatches of the last step of `last` again and gives their time, or those
    /// of a pass that waits for `keep`. The
    /// experts are those that the step chose, whatever the rows hold now, so
    /// nothing depends on a barrier but the outputs, which are of no use. They go
    /// to `spare`. The step must have missed no expert, and the settings need two
    /// scratches of the expert step for each block.
    pub fn replay(&mut self, last: &Session, spare: &mut Session, replay: Replay) -> io::Result<Times> {
        let blocks = self.kernels.blocks.len();
        let open = last.open.as_ref();
        if open.is_none() && last.tokens == 0 || last.broken || self.experts.scratches() < 2 * blocks {
            return Err(invalid("A replay needs a finished step and two scratches for each block".into()));
        }
        let Self { settings, kernels, experts, store, device, head_rounded, .. } = self;
        *head_rounded &= !replay.rest;
        spare.tokens = if open.is_some() { last.tokens } else { last.tokens - 1 };
        // No later step may read what this leaves.
        spare.broken = true;
        let parents = open.map_or(&[None][..], |tree| &tree.parents);
        let rows = parents.len();
        let attended = attention::Rows::new(spare.tokens, parents);
        spare.cache.prepare(device, &attended)?;
        // SAFETY: every earlier command has ended.
        unsafe { spare.ngram.place(parents) };
        let step = spare.tape.pass(parents);
        let arrived = AtomicBool::new(true);
        let plan = Plan { form: Form { early: false, ..Form::default() }, settings, session: spare, step: &step, attended: &attended, rows, keeps: open.is_none(), arrived: &arrived };
        // SAFETY: the chain before has finished.
        let mut chain = unsafe { experts.begin(Pass { rows, session: 0, token: spare.tokens as usize }, experts.mechanism())? };
        if !replay.waits {
            chain.command().without_barriers();
        }
        if replay.listed {
            chain.command().list_barriers();
        }
        let mut encoder = Encoder { chain: &mut chain, device, parts: Vec::new(), apart: false, replay: Some(replay) };
        if replay.rest {
            kernels.encode(&mut encoder, experts, store, &plan)?;
        } else {
            for index in 0..blocks {
                kernels.experts(&mut encoder, experts, store, index, false, plan.form)?;
            }
        }
        // SAFETY: the chain only reads the store.
        let finished = unsafe { experts.finish(chain, store)? };
        // The path of the last row, as if its tokens belonged to the text.
        let mut kept: Vec<_> = std::iter::successors(Some(rows - 1), |&row| parents[row]).collect();
        kept.reverse();
        spare.tape.keep(&kept);
        spare.ngram.history.keep(kept);
        Ok(finished.times[0])
    }

    /// Writes the recurrent state with every token of the session. A caller that
    /// copies or replaces the state needs this first.
    pub fn settle(&self, session: &mut Session) -> io::Result<()> {
        let Some(step) = session.tape.settle() else { return Ok(()) };
        let mut command = self.device.command()?;
        for block in &self.kernels.blocks {
            if let Mix::Recurrent { index, weights, .. } = &block.mixer {
                self.kernels.recurrent(&mut command, &self.kernels.exact.recurrent, &step, &session.memory, *index, weights);
            }
        }
        command.commit().wait().map(|_| ())
    }

    /// The scores of the whole vocabulary after the last step.
    pub fn scores(&self) -> Vec<f32> {
        self.scores_after(0)
    }

    /// The same after a row of the last pass.
    pub fn scores_after(&self, row: usize) -> Vec<f32> {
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

    /// For the commands of `keep`.
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn slots(&self) -> usize {
        self.store.slots()
    }

    pub fn counters(&self) -> Counters {
        self.store.counters()
    }

    /// Exchanges the expert step for another of the same device, to compare their forms
    /// in whole passes. Both read the shared expert in the same order.
    pub fn exchange_experts(&mut self, other: &mut ExpertStep) {
        std::mem::swap(&mut self.experts, other);
    }

    pub fn experts(&self) -> &ExpertStep {
        &self.experts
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
        unsafe { self.memory.state(index).read(0, Recurrent::STATE_BYTES / FLOAT) }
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
        let Form { early, blocks, apart, .. } = self.form;
        early && !apart && blocks > 0 && block >= NGRAM_BLOCK && (block + 1 - NGRAM_BLOCK).is_multiple_of(blocks)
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
    fn end(&mut self, part: Part, wait: Wait) -> io::Result<()> {
        if self.apart {
            return self.split(part);
        }
        if self.replay.is_some_and(|replay| replay.without == Some(wait)) {
            return Ok(());
        }
        self.command().barrier();
        Ok(())
    }

    /// Ends a group of `part`. What follows may run beside it.
    fn beside(&mut self, part: Part) -> io::Result<()> {
        if self.apart { self.split(part) } else { Ok(()) }
    }

    fn split(&mut self, part: Part) -> io::Result<()> {
        self.parts.push(part);
        self.chain.split(self.device)
    }
}

impl Kernels {
    fn new(device: &Device, weights: &Weights, trunk: &Trunk<'_>, settings: &Settings) -> io::Result<Self> {
        let matrix = |tensor| Matrix::new(weights, tensor);
        let (mut recurrent, mut attention) = (0.., 0..);
        let next = |counter: &mut std::ops::RangeFrom<usize>| counter.next().expect("a range without end");
        let blocks = trunk.layers.iter().map(|layer| Ok(Block {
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
                    norms: [weights.view(own.q_norm)?.clone(), weights.view(own.k_norm)?.clone(), weights.view(own.indexer_k_norm)?.clone()],
                    output: matrix(own.output)?,
                },
            },
            expert_mix: MixWeights::new(weights, &layer.expert_mix)?,
            experts: Matrices::new(weights, &layer.experts)?,
        })).collect::<io::Result<Vec<_>>>()?;

        let head = Shape::of(trunk.output);
        let mut shapes = vec![(head, false)];
        for block in &blocks {
            let (apart, added) = block.mixer.matrices();
            shapes.extend(apart.into_iter().map(|matrix| (matrix.shape, false)));
            shapes.push((added.shape, true));
        }
        let (products, mixes, ngram) = if settings.registers {
            (DenseProducts::alike(device, &shapes)?, StreamMixes::alike(device)?, NgramKernels::alike(device)?)
        } else {
            (DenseProducts::new(device, &shapes)?, StreamMixes::new(device)?, NgramKernels::new(device)?)
        };
        let attends = |macros: &[_]| {
            let kernels = attention::Kernels::compile(device, macros)?;
            io::Result::Ok(if settings.registers { kernels.always(attention::Form::Registers { heads: 1 }) } else { kernels })
        };
        let exact = Pieces { products, mixes, recurrent: Recurrent::new(device)?, attention: attends(&[])? };
        let rounded = settings.rounded.then(|| io::Result::Ok(Pieces {
            products: DenseProducts::over_bf16(device, &shapes)?,
            mixes: StreamMixes::into_bf16(device)?,
            recurrent: Recurrent::into_bf16(device)?,
            attention: attends(&[("ROUNDED", 1)])?,
        })).transpose()?;
        let rows = |bytes: usize| io::Result::Ok(device.buffer(MOST_ROWS * bytes)?.whole());
        fn each<T>(mut build: impl FnMut(Signal) -> io::Result<T>) -> io::Result<[T; 3]> {
            let [count, follow, both] = SIGNALLED;
            Ok([build(count)?, build(follow)?, build(both)?])
        }
        let overlap = settings.overlap.then(|| io::Result::Ok(Overlap {
            signals: Signals::new(device)?,
            products: each(|signal| DenseProducts::overlapping(device, &shapes[1..], signal))?,
            mix: EarlyMix::new(device)?,
            mixes: StreamMixes::counted(device)?,
            after_early: [StreamMixes::after_early(device, false)?, StreamMixes::after_early(device, true)?],
            recurrent: each(|signal| Recurrent::overlapping(device, signal))?,
            attention: attention::Kernels::counted(device)?,
        })).transpose()?;
        Ok(Self {
            overlap,
            vocabulary: head.outputs,
            embedding: Embedding::new(device)?,
            embedding_matrix: weights.view(trunk.embedding)?.clone(),
            exact,
            rounded,
            ngram,
            ngram_tensors: NgramTensors::new(weights, &trunk.ngram)?,
            blocks,
            output_mix: MixWeights::new(weights, &trunk.output_mix)?,
            head: Head::new(device, head, MOST_ROWS)?,
            head_matrix: weights.view(trunk.output)?.clone(),
            head_product: settings.head_registers.then(|| DenseProducts::alike(device, &shapes[..1])).transpose()?,
            work: Work {
                tokens: rows(size_of::<u32>())?,
                streams: rows(ROW_BYTES)?,
                mixed: rows(ROW * FLOAT)?,
                projected: rows(Recurrent::PROJECTED_BYTES)?,
                gates: rows(Recurrent::GATE_BYTES)?,
                queries: rows(OUTPUT_WIDTH * FLOAT)?,
                gated: rows(OUTPUT_WIDTH * FLOAT)?,
                scratch: Scratch::new(device)?,
                best: rows(Selection::bytes(settings.keep, 1))?,
            },
        })
    }

    /// The whole pass. Every group ends with a wait but the last.
    fn encode(&self, encoder: &mut Encoder<'_>, experts: &mut ExpertStep, store: &mut Slots, plan: &Plan<'_>) -> io::Result<()> {
        let work = &self.work;
        let (settings, ngram, count) = (plan.settings, &plan.session.ngram, plan.rows);
        // With an early first command the rows can still be on their way here.
        let rows_ready = !plan.form.early || plan.form.apart;
        self.embedding.encode(encoder.command(), &self.embedding_matrix, &work.tokens, &work.streams, count);
        if rows_ready {
            encoder.beside(Part::Embedding)?;
            self.ngram.decode(encoder.command(), ngram, count);
        }
        encoder.end(if rows_ready { Part::Ngram } else { Part::Embedding }, Wait::Ngram)?;
        // Whether the dispatches before still add into the streams.
        let mut adding = false;

        let (hidden, rounded) = (Rows { view: &work.mixed, stride: ROW }, plan.form.rounded);
        for (index, block) in self.blocks.iter().enumerate() {
            if index == 0 && rows_ready {
                // The products read no stream.
                self.ngram.products(encoder.command(), &self.ngram_tensors, ngram, count);
                encoder.beside(Part::Ngram)?;
            }
            if index == NGRAM_BLOCK {
                if !rows_ready {
                    encoder.chain.split(encoder.device)?;
                    self.ngram.decode(encoder.command(), ngram, count);
                    encoder.end(Part::Ngram, Wait::Ngram)?;
                    self.ngram.products(encoder.command(), &self.ngram_tensors, ngram, count);
                    encoder.end(Part::Ngram, Wait::Ngram)?;
                }
                if plan.form.joined_gate {
                    self.ngram.gate_and_add(encoder.command(), &self.ngram_tensors, ngram, &work.streams, count);
                } else {
                    self.ngram.gate(encoder.command(), &self.ngram_tensors, ngram, &work.streams, count);
                    encoder.end(Part::Ngram, Wait::Ngram)?;
                    self.ngram.add(encoder.command(), &self.ngram_tensors, ngram, &work.streams, count);
                }
                encoder.end(Part::Ngram, Wait::Ngram)?;
            }

            // The draft reads what this mixer reads, so the mix goes to its place
            // there. The captured rows of a token stand together.
            let captured = settings.captures.iter().position(|&before| before + 1 == index);
            let mixed = match captured {
                Some(place) => {
                    let (blocks, captures) = (settings.captures.len(), &plan.session.captures);
                    let first = if plan.keeps { Session::place(plan.session.tokens) } else { 0 };
                    let start = (first * blocks + place) * ROW * FLOAT;
                    (captures.part(start, captures.length() - start)?, blocks * ROW)
                }
                None => (work.mixed.clone(), ROW),
            };
            let mixed = Rows { view: &mixed.0, stride: mixed.1 };
            let before = if captured.is_some() { &self.exact } else { self.pieces(rounded.mixed, count) };
            let settled = plan.form.settle_beside.then(|| plan.step.split()).flatten();
            if let (Some((settle, _)), Mix::Recurrent { index, weights, .. }) = (&settled, &block.mixer) {
                self.recurrent(encoder.command(), &self.exact.recurrent, settle, &plan.session.memory, *index, weights);
                encoder.beside(Part::Recurrent)?;
            }
            let step = settled.as_ref().map_or(plan.step, |(_, step)| step);
            self.mix(encoder, &before.mixes, &block.mixer_mix, mixed, count, adding, plan.form.early_inputs, plan.form.held, Wait::MixUp)?;
            adding = plan.form.early_mix;
            self.mixer(encoder, plan, step, &block.mixer, &before.products, mixed)?;

            // The router reads these in f32, and rounds them for the experts itself.
            self.mix(encoder, &self.exact.mixes, &block.expert_mix, hidden, count, adding, plan.form.early_route, plan.form.held, Wait::ExpertMix)?;
            // The n-gram stage reads whole streams.
            adding = plan.form.early_mix && index + 1 != NGRAM_BLOCK;
            self.experts(encoder, experts, store, index, adding, plan.form)?;
            if plan.ends_command(index) {
                encoder.chain.split(encoder.device)?;
            }
        }

        if plan.keeps {
            // Every attention block has run.
            self.exact.attention.keep(encoder.command(), &plan.session.cache, plan.attended, 0);
            encoder.beside(Part::Attention)?;
        }
        let last = self.pieces(rounded.head, count);
        self.mix(encoder, &last.mixes, &self.output_mix, hidden, count, adding, false, Held::No, Wait::MixUp)?;
        self.head.encode(encoder.command(), self.head_product.as_ref().unwrap_or(&last.products), &self.head_matrix, hidden, None, settings.keep, &work.best, count);
        if encoder.apart {
            encoder.parts.push(Part::Head);
        }
        Ok(())
    }

    /// The kernels that overlap. `pass` has checked that they are there.
    fn overlap(&self) -> &Overlap {
        self.overlap.as_ref().expect("the engine was loaded with them")
    }

    /// The expert step of a block, added into the streams. With `early`, the next
    /// mix starts beside it. `form` tells what starts beside its route.
    fn experts(
        &self, encoder: &mut Encoder<'_>, experts: &mut ExpertStep, store: &mut Slots, index: usize, early: bool, form: Form,
    ) -> io::Result<()> {
        let (work, matrices) = (&self.work, &self.blocks[index].experts);
        let operands = Operands {
            input: &work.mixed, stream_weights: &work.scratch.weights, streams: &work.streams,
            counts: early.then(|| &self.overlap().signals.streams),
            after: form.reads(form.early_route).then(|| &self.overlap().signals).map(|signals| (&signals.mixed, signals)),
            shared_beside: form.shared_beside,
        };
        let Some(replay) = encoder.replay else {
            // SAFETY: a session steps alone, and the engine changes the store here only.
            unsafe { experts.encode(encoder.chain, store, index, matrices, operands)? };
            return if early { encoder.beside(Part::Experts) } else { encoder.end(Part::Experts, Wait::Experts) };
        };
        if replay.rest {
            experts.encode_route_again(encoder.chain, store, index, self.blocks.len() + index, matrices, operands);
            encoder.end(Part::Experts, Wait::Route)?;
        }
        if replay.passes {
            experts.encode_again(encoder.chain, store, index, matrices, operands);
            encoder.end(Part::Experts, Wait::Experts)?;
        }
        Ok(())
    }

    /// With `adding`, the dispatches before still add into the streams. With `followed`,
    /// what reads the mixed row starts beside the mix, and otherwise after `wait`.
    #[allow(clippy::too_many_arguments)] // The operands of one mix.
    fn mix(
        &self, encoder: &mut Encoder<'_>, mixes: &StreamMixes, weights: &MixWeights, mixed: Rows<'_>, rows: usize, adding: bool, followed: bool,
        held: Held, wait: Wait,
    ) -> io::Result<()> {
        let Work { streams, scratch, .. } = &self.work;
        if adding {
            let Overlap { mix, signals, .. } = self.overlap();
            mix.encode(encoder.command(), weights, streams, scratch, signals, rows);
        } else {
            mixes.encode_down(encoder.command(), weights, streams, scratch, rows);
        }
        encoder.end(Part::Mixes, Wait::MixDown)?;
        if followed {
            let Overlap { mixes, after_early, signals, .. } = self.overlap();
            let mixes = if adding { &after_early[1] } else { mixes };
            let counts = signals.mixed.expect(ROW);
            mixes.encode_up_counted(encoder.command(), weights, streams, scratch, mixed, counts, rows);
            return if held == Held::No { encoder.beside(Part::Mixes) } else { encoder.end(Part::Mixes, wait) };
        }
        let mixes = if adding { &self.overlap().after_early[0] } else { mixes };
        mixes.encode_up(encoder.command(), weights, streams, scratch, mixed, rows);
        encoder.end(Part::Mixes, wait)
    }

    /// The pieces for rows that are in BF16 `from` some size of a pass on.
    fn pieces(&self, from: usize, rows: usize) -> &Pieces {
        if rows < from { &self.exact } else { self.rounded.as_ref().expect("the pass checked the form") }
    }

    /// The recurrent step or the attention of a block, added into the streams.
    /// `inputs` has the products that read `mixed`. With `Form::early_mix`, the next
    /// mix starts beside the last product.
    fn mixer(
        &self, encoder: &mut Encoder<'_>, plan: &Plan<'_>, step: &Step, mixer: &Mix, inputs: &DenseProducts, mixed: Rows<'_>,
    ) -> io::Result<()> {
        let (work, count, form) = (&self.work, plan.rows, plan.form);
        let after = self.pieces(form.rounded.gated, count);
        // The products of the row that the mix before leaves.
        let read = |encoder: &mut Encoder<'_>, matrix: &Matrix, output: &View, counts: Option<&Count>| {
            let follows = form.reads(form.early_inputs);
            if counts.is_none() && !follows {
                return product(encoder, inputs, matrix, mixed, output, count);
            }
            let signals = &self.overlap().signals;
            let beside = Beside {
                counts: counts.map(|counts| counts.expect(matrix.shape.outputs)),
                after: follows.then_some((&signals.mixed, signals)),
            };
            signalled(&self.overlap().products, counts.is_some(), follows)
                .encode_beside(encoder.command(), matrix.shape, &matrix.view, mixed, Rows { view: output, stride: matrix.shape.outputs }, beside, count);
        };
        // The attention counts in registers only.
        let early_output = form.early_output && match mixer {
            Mix::Recurrent { .. } => true,
            Mix::Attention { .. } => self.overlap().attention.counts(plan.attended),
        };
        let (products, own, output) = match mixer {
            Mix::Recurrent { index, projection, gates, weights, output } => {
                let counted = |of: fn(&Signals) -> &Count| form.early_state.then(|| of(&self.overlap().signals));
                read(encoder, projection, &work.projected, counted(|signals| &signals.inputs));
                read(encoder, gates, &work.gates, counted(|signals| &signals.gates));
                if form.early_state && form.held == Held::No { encoder.beside(Part::RecurrentProducts)? } else { encoder.end(Part::RecurrentProducts, Wait::Inputs)? }
                if form.reads(form.early_state) || early_output {
                    let Overlap { signals, recurrent, .. } = self.overlap();
                    let rows = [&work.projected, &work.gates, &work.gated];
                    signalled(recurrent, early_output, form.reads(form.early_state))
                        .encode_beside(encoder.command(), step, &plan.session.memory, *index, weights, rows, signals);
                } else {
                    self.recurrent(encoder.command(), &after.recurrent, step, &plan.session.memory, *index, weights);
                }
                (Part::RecurrentProducts, (Part::Recurrent, Wait::Recurrent), output)
            }
            Mix::Attention { index, queries, keys, values, index_keys, norms, output } => {
                let span = |first: usize, width: usize| work.projected.part(count * first * FLOAT, count * width * FLOAT);
                let rows = [span(0, QUERY_WIDTH)?, span(QUERY_WIDTH, KEY_WIDTH)?, span(QUERY_WIDTH + KEY_WIDTH, KEY_WIDTH)?];
                let cache = &plan.session.cache;
                for (matrix, output) in [queries, keys, values].into_iter().zip(&rows) {
                    read(encoder, matrix, output, None);
                }
                read(encoder, index_keys, &cache.index_rows(*index)?, None);
                encoder.end(Part::AttentionProducts, Wait::Inputs)?;
                let step = attention::Step {
                    cache, block: *index, rows: plan.attended,
                    products: attention::Products { queries: &rows[0], keys: &rows[1], values: &rows[2] },
                    queries: &work.queries,
                };
                self.exact.attention.store(encoder.command(), &step, norms.each_ref())?;
                encoder.end(Part::Attention, Wait::Store)?;
                if early_output {
                    let Overlap { signals, attention, .. } = self.overlap();
                    attention.attend_counted(encoder.command(), &step, &work.gated, &signals.gated);
                } else {
                    after.attention.attend(encoder.command(), &step, &work.gated);
                }
                (Part::AttentionProducts, (Part::Attention, Wait::Attention), output)
            }
        };
        if early_output && form.held == Held::No { encoder.beside(own.0)? } else { encoder.end(own.0, own.1)? }
        let input = Rows { view: &work.gated, stride: output.shape.inputs };
        let (streams, weights) = (&work.streams, &work.scratch.weights);
        let follows = form.reads(early_output);
        if form.early_mix || follows {
            let signals = &self.overlap().signals;
            let beside = Beside {
                counts: form.early_mix.then(|| signals.streams.expect(output.shape.outputs)),
                after: follows.then_some((&signals.gated, signals)),
            };
            signalled(&self.overlap().products, form.early_mix, follows)
                .encode_add_beside(encoder.command(), output.shape, &output.view, input, streams, weights, beside, count);
        } else {
            after.products.encode_add(encoder.command(), output.shape, &output.view, input, streams, weights, count);
        }
        if form.early_mix { encoder.beside(products) } else { encoder.end(products, Wait::Output) }
    }

    fn recurrent(&self, command: &mut Command, kernel: &Recurrent, step: &Step, memory: &Memory, index: usize, weights: &recurrent::Weights) {
        let Work { projected, gates, gated, .. } = &self.work;
        kernel.encode(command, step, memory, index, weights, projected, gates, gated);
    }
}

fn product(encoder: &mut Encoder<'_>, products: &DenseProducts, matrix: &Matrix, input: Rows<'_>, output: &View, rows: usize) {
    let output = Rows { view: output, stride: matrix.shape.outputs };
    products.encode(encoder.command(), matrix.shape, &matrix.view, input, output, rows);
}
