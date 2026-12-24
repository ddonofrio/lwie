use super::{Part, Wait};
use crate::attention::{self, Cache, ATTENDED, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH};
use crate::dense::Weights;
use crate::dense_product::{prepare, DenseProducts, Rows, Shape, MOST_ROWS};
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
use crate::signals::Signals;
use crate::stream_mix::{MixWeights, Scratch, StreamMixes};
use std::io;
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
    pub experts: Options,
    /// Compiles the kernels that `Form::early_mix` and `Form::early_state` need.
    pub overlap: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self { keep: 20, captures: DRAFT_BLOCKS.to_vec(), experts: Options::default(), overlap: false }
    }
}

/// How the engine runs a step. It can change between two steps, and the results do not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Form {
    /// Commits the embedding and block 0 while the host still encodes the rest
    /// and reads the n-gram rows. Without it a step is one command.
    pub early: bool,
    /// Kept rows that may wait before the recurrent state is written. A session
    /// has the value of its start.
    pub patience: usize,
    /// Lets the host serve every block, on a device whose kernels could wait.
    pub host_step: bool,
    /// Runs each part in a command of its own, to time it. A step then takes longer.
    pub apart: bool,
    /// Starts a mix beside the product that still adds into its streams. The sums
    /// of the mix have another order, so the results differ by rounding.
    pub early_mix: bool,
    /// Starts each head of a recurrent step beside the products of its inputs.
    pub early_state: bool,
    /// In a pass that writes the recurrent state, applies the kept rows and writes
    /// it beside the mix before the step.
    pub settle_beside: bool,
}

impl Form {
    fn overlaps(&self) -> bool {
        self.early_mix || self.early_state
    }
}

impl Default for Form {
    fn default() -> Self {
        Self {
            early: false, patience: recurrent::ROWS, host_step: false, apart: false,
            early_mix: false, early_state: false, settle_beside: false,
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

/// The kernels that start on what the dispatch before them has finished.
struct Overlap {
    signals: Signals,
    /// For the matrices around a mixer that a later dispatch does not wait for.
    products: DenseProducts,
    mix: EarlyMix,
    recurrent: Recurrent,
}

/// What every step encodes, but for the experts.
struct Kernels {
    overlap: Option<Overlap>,
    vocabulary: usize,
    embedding: Embedding,
    embedding_matrix: View,
    products: DenseProducts,
    mixes: StreamMixes,
    recurrent: Recurrent,
    attention: attention::Kernels,
    ngram: NgramKernels,
    ngram_tensors: NgramTensors,
    blocks: Vec<Block>,
    output_mix: MixWeights,
    head: Head,
    head_matrix: View,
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
    /// Set while a step runs. It stays set after an error.
    broken: bool,
}

/// What a step gives, and where its time went.
#[derive(Debug)]
pub struct Stepped {
    /// The best tokens to follow, the best first.
    pub best: Vec<Candidate>,
    /// From the call to the result.
    pub total: Duration,
    /// Until the last command was committed, with any wait for the n-gram rows.
    pub encode: Duration,
    /// The read of the n-gram rows, which runs beside the encoding.
    pub fetch: Duration,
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
            return Err(invalid("The model has too few blocks for the n-gram rows or the captured blocks"));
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

        Ok(Self {
            kernels: Kernels::new(device, weights, trunk, settings.keep, settings.overlap)?,
            experts: ExpertStep::new(device, &Options { counted: settings.overlap, ..settings.experts.clone() })?,
            form: Form::default(),
            settings, store, rows,
            device: device.clone(),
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
            broken: false,
        })
    }

    /// Reads one token and gives the best ones to follow. After an error the
    /// session cannot go on.
    pub fn step(&mut self, session: &mut Session, token: u32) -> io::Result<Stepped> {
        if session.broken {
            return Err(invalid("An earlier step of this session failed"));
        }
        if session.tokens >= ATTENDED {
            let message = format!("This version reads at most {ATTENDED} tokens");
            return Err(io::Error::new(io::ErrorKind::Unsupported, message));
        }
        if token as usize >= self.kernels.vocabulary {
            return Err(invalid(&format!("Token {token} is outside the vocabulary")));
        }
        if self.form.overlaps() && self.kernels.overlap.is_none() {
            return Err(invalid("The engine has no kernels that overlap: `Settings::overlap` is off"));
        }
        session.broken = true;
        let mechanism = if self.form.host_step { Mechanism::HostStep } else { self.experts.mechanism() };
        let (mut stepped, mut stalled) = self.run(session, token, mechanism, self.form)?;
        if stalled {
            let form = Form { early_mix: false, early_state: false, ..self.form };
            (stepped, stalled) = self.run(session, token, Mechanism::HostStep, form)?;
            stepped.repeated = true;
        }
        if stalled {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "An expert did not arrive"));
        }
        session.window = session.window.then(token);
        session.tokens += 1;
        session.broken = false;
        Ok(stepped)
    }

    /// Runs the pass of a step. The second result tells that its outputs are
    /// wrong. The session is then as before, and the pass can run again.
    fn run(&mut self, session: &mut Session, token: u32, mechanism: Mechanism, form: Form) -> io::Result<(Stepped, bool)> {
        let start = Instant::now();
        let Self { settings, kernels, experts, store, rows, device, .. } = self;
        let attended = attention::Rows::chain(session.tokens, 1);
        session.cache.prepare(device, &attended)?;
        // SAFETY: every earlier step has waited for its commands.
        unsafe {
            session.ngram.place(&[None]);
            kernels.work.tokens.write(0, &[token]);
        }
        let step = session.tape.pass(&[None]);
        let plan = Plan { form, settings, session, step: &step, attended: &attended };
        if let Some(overlap) = &kernels.overlap {
            overlap.signals.reset();
        }

        let packed = session.ngram.packed.part(0, TOKEN_BYTES)?;
        let window = [session.window.then(token)];
        let mut fetch = || {
            let start = Instant::now();
            // SAFETY: no command that reads the rows is committed before this ends.
            let fetched = rows.fetch(&window, unsafe { packed.bytes_mut() });
            fetched.map(|_| start.elapsed())
        };
        // SAFETY: the chain before has finished.
        let mut chain = unsafe { experts.begin(Pass { rows: 1, session: 0, token: session.tokens as usize }, mechanism)? };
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
        // SAFETY: the chain is of this step, and only it uses the store.
        let finished = unsafe { experts.finish(chain, store) };
        let fetch = fetched?;
        let Finished { times, reads, waits, stalled } = finished?;
        let stalled = stalled || kernels.overlap.as_ref().is_some_and(|overlap| overlap.signals.lost());
        if stalled {
            session.tape.keep(&[]);
        } else {
            session.tape.keep(&[0]);
            session.ngram.history.keep([0]);
        }
        // SAFETY: the commands of the step have ended.
        let best = unsafe { Selection::read(&kernels.work.best, settings.keep, 0) };
        Ok((Stepped { best, total: start.elapsed(), encode, fetch, times, parts, reads, waits, repeated: false }, stalled))
    }

    /// Runs dispatches of the last step of `last` again and gives their time. The
    /// experts are those that the step chose, whatever the rows hold now, so
    /// nothing depends on a barrier but the outputs, which are of no use. They go
    /// to `spare`. The step must have missed no expert, and the settings need two
    /// scratches of the expert step for each block.
    pub fn replay(&mut self, last: &Session, spare: &mut Session, replay: Replay) -> io::Result<Times> {
        let blocks = self.kernels.blocks.len();
        if last.tokens == 0 || last.broken || self.experts.scratches() < 2 * blocks {
            return Err(invalid("A replay needs a finished step and two scratches for each block"));
        }
        let Self { settings, kernels, experts, store, device, .. } = self;
        spare.tokens = last.tokens - 1;
        // No later step may read what this leaves.
        spare.broken = true;
        let attended = attention::Rows::chain(spare.tokens, 1);
        spare.cache.prepare(device, &attended)?;
        // SAFETY: every earlier command has ended.
        unsafe { spare.ngram.place(&[None]) };
        let step = spare.tape.pass(&[None]);
        let plan = Plan { form: Form::default(), settings, session: spare, step: &step, attended: &attended };
        // SAFETY: the chain before has finished.
        let mut chain = unsafe { experts.begin(Pass { rows: 1, session: 0, token: spare.tokens as usize }, experts.mechanism())? };
        if !replay.waits {
            chain.command().without_barriers();
        }
        let mut encoder = Encoder { chain: &mut chain, device, parts: Vec::new(), apart: false, replay: Some(replay) };
        if replay.rest {
            kernels.encode(&mut encoder, experts, store, &plan)?;
        } else {
            for index in 0..blocks {
                kernels.experts(&mut encoder, experts, store, index, false)?;
            }
        }
        // SAFETY: the chain only reads the store.
        let finished = unsafe { experts.finish(chain, store)? };
        spare.tape.keep(&[0]);
        spare.ngram.history.keep([0]);
        Ok(finished.times[0])
    }

    /// Writes the recurrent state with every token of the session. A caller that
    /// copies or replaces the state needs this first.
    pub fn settle(&self, session: &mut Session) -> io::Result<()> {
        let Some(step) = session.tape.settle() else { return Ok(()) };
        let mut command = self.device.command()?;
        for block in &self.kernels.blocks {
            if let Mix::Recurrent { index, weights, .. } = &block.mixer {
                self.kernels.recurrent(&mut command, &step, &session.memory, *index, weights);
            }
        }
        command.commit().wait().map(|_| ())
    }

    /// The scores of the whole vocabulary after the last step.
    pub fn scores(&self) -> Vec<f32> {
        // SAFETY: a step waits for its commands.
        unsafe { self.kernels.head.scores(0) }
    }

    /// The row that the head read in the last step.
    pub fn hidden(&self) -> Vec<f32> {
        // SAFETY: as above.
        unsafe { self.kernels.work.mixed.read(0, ROW) }
    }

    pub fn slots(&self) -> usize {
        self.store.slots()
    }

    pub fn counters(&self) -> Counters {
        self.store.counters()
    }

    pub fn experts(&self) -> &ExpertStep {
        &self.experts
    }
}

impl Session {
    /// Tokens read.
    pub fn tokens(&self) -> u32 {
        self.tokens
    }

    /// The rows kept for the draft, `place` after `place`.
    pub fn captures(&self) -> &View {
        &self.captures
    }

    /// Where `captures` has the row of a token, one of the last `MOST_ROWS`.
    pub fn place(token: u32) -> usize {
        token as usize % MOST_ROWS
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
    fn new(device: &Device, weights: &Weights, trunk: &Trunk<'_>, keep: usize, overlap: bool) -> io::Result<Self> {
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
        let mut counted: Vec<_> = blocks.iter().map(|block| (block.mixer.matrices().1.shape, true)).collect();
        counted.extend(blocks.iter().filter(|block| matches!(block.mixer, Mix::Recurrent { .. })).flat_map(|block| {
            block.mixer.matrices().0.into_iter().map(|matrix| (matrix.shape, false))
        }));
        let mut shapes = vec![(head, false)];
        for block in &blocks {
            let (apart, added) = block.mixer.matrices();
            shapes.extend(apart.into_iter().map(|matrix| (matrix.shape, false)));
            shapes.push((added.shape, true));
        }
        let rows = |bytes: usize| io::Result::Ok(device.buffer(MOST_ROWS * bytes)?.whole());
        let overlap = overlap.then(|| io::Result::Ok(Overlap {
            signals: Signals::new(device)?,
            products: DenseProducts::counted(device, &counted)?,
            mix: EarlyMix::new(device)?,
            recurrent: Recurrent::beside(device)?,
        })).transpose()?;
        Ok(Self {
            overlap,
            vocabulary: head.outputs,
            embedding: Embedding::new(device)?,
            embedding_matrix: weights.view(trunk.embedding)?.clone(),
            products: DenseProducts::new(device, &shapes)?,
            mixes: StreamMixes::new(device)?,
            recurrent: Recurrent::new(device)?,
            attention: attention::Kernels::new(device)?,
            ngram: NgramKernels::new(device)?,
            ngram_tensors: NgramTensors::new(weights, &trunk.ngram)?,
            blocks,
            output_mix: MixWeights::new(weights, &trunk.output_mix)?,
            head: Head::new(device, head, MOST_ROWS)?,
            head_matrix: weights.view(trunk.output)?.clone(),
            work: Work {
                tokens: rows(size_of::<u32>())?,
                streams: rows(ROW_BYTES)?,
                mixed: rows(ROW * FLOAT)?,
                projected: rows(Recurrent::PROJECTED_BYTES)?,
                gates: rows(Recurrent::GATE_BYTES)?,
                queries: rows(OUTPUT_WIDTH * FLOAT)?,
                gated: rows(OUTPUT_WIDTH * FLOAT)?,
                scratch: Scratch::new(device)?,
                best: rows(Selection::bytes(keep, 1))?,
            },
        })
    }

    /// The whole pass. Every group ends with a wait but the last.
    fn encode(&self, encoder: &mut Encoder<'_>, experts: &mut ExpertStep, store: &mut Slots, plan: &Plan<'_>) -> io::Result<()> {
        let work = &self.work;
        let (settings, ngram) = (plan.settings, &plan.session.ngram);
        // With an early first command the rows can still be on their way here.
        let rows_ready = !plan.form.early || plan.form.apart;
        self.embedding.encode(encoder.command(), &self.embedding_matrix, &work.tokens, &work.streams, 1);
        if rows_ready {
            encoder.beside(Part::Embedding)?;
            self.ngram.decode(encoder.command(), ngram, 1);
        }
        encoder.end(if rows_ready { Part::Ngram } else { Part::Embedding }, Wait::Ngram)?;
        // Whether the dispatches before still add into the streams.
        let mut adding = false;

        for (index, block) in self.blocks.iter().enumerate() {
            if index == 0 && rows_ready {
                // The products read no stream.
                self.ngram.products(encoder.command(), &self.ngram_tensors, ngram, 1);
                encoder.beside(Part::Ngram)?;
            }
            if index == NGRAM_BLOCK {
                if !rows_ready {
                    encoder.chain.split(encoder.device)?;
                    self.ngram.decode(encoder.command(), ngram, 1);
                    encoder.end(Part::Ngram, Wait::Ngram)?;
                    self.ngram.products(encoder.command(), &self.ngram_tensors, ngram, 1);
                    encoder.end(Part::Ngram, Wait::Ngram)?;
                }
                self.ngram.gate(encoder.command(), &self.ngram_tensors, ngram, &work.streams, 1);
                encoder.end(Part::Ngram, Wait::Ngram)?;
                self.ngram.add(encoder.command(), &self.ngram_tensors, ngram, &work.streams, 1);
                encoder.end(Part::Ngram, Wait::Ngram)?;
            }

            // The draft reads what this mixer reads, so the mix goes to its place there.
            let captured = settings.captures.iter().position(|&before| before + 1 == index);
            let mixed = match captured {
                Some(place) => {
                    let row = Session::place(plan.session.tokens) * settings.captures.len() + place;
                    plan.session.captures.part(row * ROW * FLOAT, ROW * FLOAT)?
                }
                None => work.mixed.clone(),
            };
            let settled = plan.form.settle_beside.then(|| plan.step.split()).flatten();
            if let (Some((settle, _)), Mix::Recurrent { index, weights, .. }) = (&settled, &block.mixer) {
                self.recurrent(encoder.command(), settle, &plan.session.memory, *index, weights);
                encoder.beside(Part::Recurrent)?;
            }
            let step = settled.as_ref().map_or(plan.step, |(_, step)| step);
            self.mix(encoder, &block.mixer_mix, &mixed, adding)?;
            adding = plan.form.early_mix;
            self.mixer(encoder, plan, step, &block.mixer, &mixed, adding)?;

            self.mix(encoder, &block.expert_mix, &work.mixed, adding)?;
            // The n-gram stage reads whole streams.
            adding = plan.form.early_mix && index + 1 != NGRAM_BLOCK;
            self.experts(encoder, experts, store, index, adding)?;
        }

        // Every attention block has run, and a plain step keeps its row.
        self.attention.keep(encoder.command(), &plan.session.cache, plan.attended, 0);
        encoder.beside(Part::Attention)?;
        self.mix(encoder, &self.output_mix, &work.mixed, adding)?;
        let hidden = Rows { view: &work.mixed, stride: ROW };
        self.head.encode(encoder.command(), &self.products, &self.head_matrix, hidden, None, settings.keep, &work.best, 1);
        if encoder.apart {
            encoder.parts.push(Part::Head);
        }
        Ok(())
    }

    /// The kernels that overlap. `step` has checked that they are there.
    fn overlap(&self) -> &Overlap {
        self.overlap.as_ref().expect("the engine was loaded with them")
    }

    /// The expert step of a block, added into the streams. With `early`, the next
    /// mix starts beside it.
    fn experts(&self, encoder: &mut Encoder<'_>, experts: &mut ExpertStep, store: &mut Slots, index: usize, early: bool) -> io::Result<()> {
        let (work, matrices) = (&self.work, &self.blocks[index].experts);
        let operands = Operands { input: &work.mixed, stream_weights: &work.scratch.weights, streams: &work.streams, counts: early.then(|| &self.overlap().signals.streams) };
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

    /// With `adding`, the dispatches before still add into the streams.
    fn mix(&self, encoder: &mut Encoder<'_>, weights: &MixWeights, mixed: &View, adding: bool) -> io::Result<()> {
        let Work { streams, scratch, .. } = &self.work;
        if adding {
            let Overlap { mix, signals, .. } = self.overlap();
            mix.encode(encoder.command(), weights, streams, scratch, signals, 1);
        } else {
            self.mixes.encode_down(encoder.command(), weights, streams, scratch, 1);
        }
        encoder.end(Part::Mixes, Wait::MixDown)?;
        self.mixes.encode_up(encoder.command(), weights, streams, scratch, mixed, 1);
        encoder.end(Part::Mixes, Wait::MixUp)
    }

    /// The recurrent step or the attention of a block, added into the streams. With
    /// `early`, the next mix starts beside the last product.
    fn mixer(
        &self, encoder: &mut Encoder<'_>, plan: &Plan<'_>, step: &Step, mixer: &Mix, mixed: &View, early: bool,
    ) -> io::Result<()> {
        let work = &self.work;
        let (products, own, output) = match mixer {
            Mix::Recurrent { index, projection, gates, weights, output } if plan.form.early_state => {
                let Overlap { signals, products, recurrent, .. } = self.overlap();
                for (matrix, output, count) in [(projection, &work.projected, &signals.inputs), (gates, &work.gates, &signals.gates)] {
                    let rows = |view, stride| Rows { view, stride };
                    let Shape { inputs, outputs, .. } = matrix.shape;
                    products.encode_counted(
                        encoder.command(), matrix.shape, &matrix.view, rows(mixed, inputs), rows(output, outputs), count.expect(outputs), 1,
                    );
                }
                encoder.beside(Part::RecurrentProducts)?;
                let rows = [&work.projected, &work.gates, &work.gated];
                recurrent.encode_beside(encoder.command(), step, &plan.session.memory, *index, weights, rows, signals);
                (Part::RecurrentProducts, (Part::Recurrent, Wait::Recurrent), output)
            }
            Mix::Recurrent { index, projection, gates, weights, output } => {
                self.product(encoder, projection, mixed, &work.projected);
                self.product(encoder, gates, mixed, &work.gates);
                encoder.end(Part::RecurrentProducts, Wait::Inputs)?;
                self.recurrent(encoder.command(), step, &plan.session.memory, *index, weights);
                (Part::RecurrentProducts, (Part::Recurrent, Wait::Recurrent), output)
            }
            Mix::Attention { index, queries, keys, values, index_keys, norms, output } => {
                let span = |first: usize, width: usize| work.projected.part(first * FLOAT, width * FLOAT);
                let rows = [span(0, QUERY_WIDTH)?, span(QUERY_WIDTH, KEY_WIDTH)?, span(QUERY_WIDTH + KEY_WIDTH, KEY_WIDTH)?];
                let cache = &plan.session.cache;
                for (matrix, output) in [queries, keys, values].into_iter().zip(&rows) {
                    self.product(encoder, matrix, mixed, output);
                }
                self.product(encoder, index_keys, mixed, &cache.index_rows(*index)?);
                encoder.end(Part::AttentionProducts, Wait::Inputs)?;
                let step = attention::Step {
                    cache, block: *index, rows: plan.attended,
                    products: attention::Products { queries: &rows[0], keys: &rows[1], values: &rows[2] },
                    queries: &work.queries,
                };
                self.attention.store(encoder.command(), &step, norms.each_ref())?;
                encoder.end(Part::Attention, Wait::Store)?;
                self.attention.attend(encoder.command(), &step, &work.gated);
                (Part::AttentionProducts, (Part::Attention, Wait::Attention), output)
            }
        };
        encoder.end(own.0, own.1)?;
        let input = Rows { view: &work.gated, stride: output.shape.inputs };
        let (streams, weights) = (&work.streams, &work.scratch.weights);
        if early {
            let Overlap { signals, products: counted, .. } = self.overlap();
            let counts = signals.streams.expect(output.shape.outputs);
            counted.encode_add_counted(encoder.command(), output.shape, &output.view, input, streams, weights, counts, 1);
            return encoder.beside(products);
        }
        self.products.encode_add(encoder.command(), output.shape, &output.view, input, streams, weights, 1);
        encoder.end(products, Wait::Output)
    }

    fn recurrent(&self, command: &mut Command, step: &Step, memory: &Memory, index: usize, weights: &recurrent::Weights) {
        let Work { projected, gates, gated, .. } = &self.work;
        self.recurrent.encode(command, step, memory, index, weights, projected, gates, gated);
    }

    fn product(&self, encoder: &mut Encoder<'_>, matrix: &Matrix, input: &View, output: &View) {
        let (input, output) = (Rows { view: input, stride: matrix.shape.inputs }, Rows { view: output, stride: matrix.shape.outputs });
        self.products.encode(encoder.command(), matrix.shape, &matrix.view, input, output, 1);
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.to_owned())
}
