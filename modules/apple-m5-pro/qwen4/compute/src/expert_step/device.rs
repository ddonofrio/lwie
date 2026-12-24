//! The kernels of the step on the device, and the host's part of a wait.

use super::ahead::{Planner, ReadAhead, Trace};
use super::shared::{Arrival, Guess, Guesses, Product, Record, Step, Tiles, MOST_USED, PLACES};
use super::{probe, Mechanism, SOURCE};
use crate::decode::IQ4_VALUES;
use crate::dense::Weights;
use crate::dense_product::{row_class, MOST_ROWS};
use crate::expert_store::{Place, Placed, Slots, SLOTS_SOURCE, STAGED, STAGE_BYTES};
use crate::metal::{Buffer, Command, Device, Event, Library, Pipeline, Running, Times, View, HARDWARE};
use crate::qwen4::{Experts, EXPERT_WIDTH, STREAMS, WIDTH};
use crate::routing::store::Load;
use crate::routing::{BLOCKS, EXPERTS, USED};
use std::io;
use std::sync::atomic::Ordering;

const PASS_SOURCE: &str = include_str!("../expert_pass.metal");
const THREADS: usize = 128;
const CHAINED_THREADS: usize = 64;
const ROUTE_GROUPS: usize = 16;
const SUM_GROUPS: usize = 16;
/// The kernels of the router are compiled for these rows, and those of the
/// passes for one row and for more.
const CLASSES: [usize; 5] = [1, 2, 4, 8, 16];
/// How often a threadgroup looks for its expert before the pass gives up. A look
/// takes about 0.23 µs on this chip (Splash, `runtime/metal/MetalBackend.mm:165`),
/// so this is about a quarter of a second.
const POLLS: u32 = 1 << 20;
/// Bytes from the record of one block to the next, on lines of their own.
const RECORD_STRIDE: usize = 1024;
const GUESS_STRIDE: usize = 1280;
/// The matrix units read 16 rows, also from the last row on.
const SPARE_ROWS: usize = 15;
const INNER: usize = EXPERT_WIDTH as usize;
const ROW: usize = WIDTH as usize;

/// Writes an expert into its slot in the order `tiles`: the room that has its
/// three matrices, where they start in it, and the slot.
pub type Convert = fn(&[u8], Place, &mut [u8]);

/// Who rearranges a missing expert, and when. A block that misses more experts
/// than `STAGED` has the device do it first, unless the host does it.
#[derive(Debug, Clone, Copy)]
pub enum Conversion {
    /// The device multiplies with the bytes as the file has them, and rearranges
    /// them beside the products of down.
    Later,
    /// The threadgroups that waited for the expert, before their products.
    First,
    /// The threads that read it. With `Spin` only.
    Host(Convert),
}

/// Which blocks compute both products of their experts in one dispatch, whose
/// down starts beside the last threadgroups of gate and up. Others wait between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chaining {
    Never,
    /// Those that miss no expert. The route decides.
    Resident,
    /// All. A missing expert runs in the order of the file, as with
    /// `Conversion::Later`, unless the host converts it.
    Always,
}

#[derive(Debug, Clone)]
pub struct Options {
    /// `None` takes `Spin` where it works.
    pub mechanism: Option<Mechanism>,
    /// Whether the choice of the experts and the sum run inside the dispatches
    /// before them.
    pub joined: bool,
    /// Leaves out the matrix units, so that passes of every size round alike.
    pub registers: bool,
    /// Blocks that keep their routes apart. More than one serves measurements only.
    pub scratches: usize,
    /// A block whose kernels never look for a missing expert, so that the pass is
    /// lost there if the block misses one. For tests only.
    pub loses_at: Option<usize>,
    /// The most that the routes can guess for reading ahead. Without a rule,
    /// which [`ExpertStep::read_ahead`] sets, they write it and nobody reads it.
    pub guesses: Guesses,
    pub conversion: Conversion,
    pub chaining: Chaining,
    /// A copy of all slots, one after another, which the passes read in place of
    /// the store. For measurements without misses only.
    pub one_buffer: Option<View>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mechanism: None, joined: true, registers: false, scratches: 1, loses_at: None, guesses: Guesses::Off, conversion: Conversion::First,
            chaining: Chaining::Resident, one_buffer: None,
        }
    }
}

/// The dense matrices of a block's step, all in the order of the file:
/// `dense_product::prepare` must not get them.
#[derive(Debug, Clone)]
pub struct Matrices {
    pub router: View,
    pub shared_router: View,
    pub shared_gate: View,
    pub shared_up: View,
    pub shared_down: View,
    /// The router of the next block, for `Guesses::Both`.
    pub next_router: Option<View>,
}

impl Matrices {
    pub fn new(weights: &Weights, experts: &Experts<'_>) -> io::Result<Self> {
        let view = |tensor| weights.view(tensor).cloned();
        Ok(Self {
            router: view(experts.router)?,
            shared_router: view(experts.shared_router)?,
            shared_gate: view(experts.shared_gate)?,
            shared_up: view(experts.shared_up)?,
            shared_down: view(experts.shared_down)?,
            next_router: None,
        })
    }

    /// Adds the router of the next block, to guess its experts.
    pub fn with_next(self, weights: &Weights, next: &Experts<'_>) -> io::Result<Self> {
        Ok(Self { next_router: Some(weights.view(next.router)?.clone()), ..self })
    }
}

/// The rows of a pass, one after another in f32.
#[derive(Debug, Clone, Copy)]
pub struct Operands<'a> {
    /// The mixed row of each, 2,048 values.
    pub input: &'a View,
    /// Four weights for each row.
    pub stream_weights: &'a View,
    /// Four streams of 2,048 values for each row. The step adds to them.
    pub streams: &'a View,
}

/// What the replacement of experts knows of a pass, and its size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pass {
    pub rows: usize,
    pub session: usize,
    /// The first token of the pass.
    pub token: usize,
}

/// The commands of a pass.
pub struct Chain {
    command: Command,
    running: Vec<Running>,
    pass: Pass,
    mechanism: Mechanism,
    /// The blocks whose steps are encoded, with their tickets, and whether the
    /// route also guesses for the next block.
    steps: Vec<(usize, u32, bool)>,
    reads: usize,
    waits: usize,
}

impl Chain {
    /// Where the caller encodes the rest of the pass.
    pub fn command(&mut self) -> &mut Command {
        &mut self.command
    }

    /// Commits what is encoded, and goes on in another command.
    pub fn split(&mut self, device: &Device) -> io::Result<()> {
        let command = std::mem::replace(&mut self.command, device.command()?);
        self.running.push(command.commit());
        Ok(())
    }
}

#[derive(Debug)]
pub struct Finished {
    /// When each command of the pass ran.
    pub times: Vec<Times>,
    /// Experts read, and the blocks that waited for them.
    pub reads: usize,
    pub waits: usize,
    /// Whether an expert came too late. The caller then runs the pass again with
    /// `Mechanism::HostStep`. Every other kernel of the chain has run, on wrong
    /// rows, so what they wrote is wrong too: the caller starts from the state
    /// and the streams of before the pass. The store is whole. It has counted
    /// the uses of the blocks before the wait, and counts them again.
    pub stalled: bool,
}

struct Passes {
    gate_up: Pipeline,
    down: Pipeline,
}

/// Both products of the resident experts, and of the missing ones.
struct Chained {
    resident: Pipeline,
    missing: Pipeline,
}

/// The kernels of the routes, for each class of rows.
struct Routes {
    route: Vec<Pipeline>,
    /// The choice of the experts when the step is not joined.
    choose: Option<Pipeline>,
}

impl Routes {
    fn new(libraries: &[Library], joined: bool) -> io::Result<Self> {
        Ok(Self {
            route: libraries.iter().map(|library| library.pipeline("lwie_expert_route", THREADS)).collect::<io::Result<_>>()?,
            choose: if joined { None } else { Some(libraries[0].pipeline("lwie_expert_choose", THREADS)?) },
        })
    }
}

struct Kernels {
    routes: Routes,
    /// Those that also guess, if the options ask for them.
    guessing: Option<Routes>,
    passes: [Passes; 2],
    chained: Option<Chained>,
    /// The sum when the step is not joined.
    sum: Option<Pipeline>,
}

struct Scratch {
    step: Buffer,
    rounded: Buffer,
    scores: Buffer,
    hidden: Buffer,
    outputs: Buffer,
}

impl Scratch {
    fn new(device: &Device) -> io::Result<Self> {
        let places = MOST_ROWS * PLACES;
        Ok(Self {
            step: device.buffer(size_of::<Step>())?,
            rounded: device.buffer(MOST_ROWS * ROW * 2)?,
            // Those of the next block come after those of this one.
            scores: device.buffer(MOST_ROWS * (2 * EXPERTS + 1) * 4)?,
            hidden: device.buffer((places + SPARE_ROWS) * INNER * 2)?,
            outputs: device.buffer(places * ROW * 4)?,
        })
    }
}

/// One block of a pass.
#[derive(Clone, Copy)]
struct At<'a> {
    block: usize,
    /// Where its route and its rows go.
    scratch: usize,
    /// How often its kernels look for a missing expert.
    polls: u32,
    ticket: u32,
    rows: usize,
    matrices: &'a Matrices,
    operands: Operands<'a>,
    /// Whether the route also guesses for the next block.
    next: bool,
}

impl At<'_> {
    /// `Pass` of the source.
    fn constants(&self, tiles: Tiles) -> [u32; 6] {
        [self.ticket, self.rows as u32, (self.block * EXPERTS) as u32, self.polls, tiles as u32, self.next.into()]
    }
}

/// Experts that a waiting kernel converts. They count as stored once it has.
struct Pending {
    ticket: u32,
    /// Each with its place among the experts that the load misses.
    reads: Vec<(usize, Placed)>,
}

impl Pending {
    fn experts(&self) -> Vec<Placed> {
        self.reads.iter().map(|(_, one)| *one).collect()
    }
}

/// Where a missing expert is announced.
struct Expected {
    view: View,
    ticket: u32,
    arrival: Arrival,
    place: Place,
    staging: View,
    slot: View,
    convert: Option<Convert>,
}

impl Expected {
    /// Its bytes are in the room that starts there in the staging memory.
    fn arrive(&self, room: usize) {
        let mut arrival = self.arrival;
        if let Some(convert) = self.convert {
            let room = self.staging.part(room, STAGE_BYTES).expect("the staging memory has the room");
            // SAFETY: the reads of this room have ended, and no kernel uses the slot
            // before the arrival.
            unsafe { convert(room.bytes_mut(), self.place, self.slot.bytes_mut()) };
        } else {
            arrival.staged = Some((room, self.place));
        }
        arrival.write(self.view.words(), self.ticket);
    }
}

pub struct ExpertStep {
    device: Device,
    kernels: Kernels,
    scratches: Vec<Scratch>,
    pairs: Buffer,
    records: Buffer,
    arrivals: Buffer,
    guessed: Buffer,
    guesses: Guesses,
    /// What the routes of the last pass wrote.
    level: Guesses,
    /// None until a rule is set or taken away.
    planner: Option<Planner>,
    chances: Vec<f32>,
    trace: Option<Trace>,
    loses_at: Option<usize>,
    /// For each missing expert, the ticket once its room is free again.
    freed: Buffer,
    /// Rises with the tickets of the routes that wait for a host step.
    routed: Event,
    ticket: u32,
    /// Whether the last pass has not reached its end.
    unfinished: bool,
    mechanism: Mechanism,
    reason: Option<String>,
    convert: Option<Convert>,
    chaining: Chaining,
    one_buffer: Option<View>,
}

/// `chained` gives the library of the chained kernels, for any number of rows.
fn compile(device: &Device, system: bool, options: &Options, guesses: Guesses, rows: usize, chained: bool) -> io::Result<Library> {
    // Other chips lack the matrix units, and registers then do every product.
    let units = device.name() == HARDWARE && !options.registers;
    let macros = [
        ("ROWS", rows as i64),
        ("SYSTEM", system.into()),
        ("JOINED", options.joined.into()),
        ("LATER", (chained || matches!(options.conversion, Conversion::Later)).into()),
        ("PLAIN", matches!(options.conversion, Conversion::Host(_)).into()),
        ("FORMS", options.chaining as i64),
        ("GUESSES", guesses as i64),
        ("ONE_BUFFER", options.one_buffer.is_some().into()),
        // `tiles-walk-split4` of ../../expert-pass.md, and its form for one row, or
        // `tiles-walk-chained-once-split2`.
        ("LAYOUT", 4),
        ("METHOD", 1),
        ("LOCAL_TABLE", 1),
        ("PIECES", if chained { 2 } else { 4 }),
        ("SIMDS", if chained { 2 } else { 4 }),
        ("CHAINED", if chained { 2 } else { 0 }),
        ("STAGED", chained.into()),
        ("ROW_ONCE", chained.into()),
        ("MATRIX_FROM", if units { 3 } else { 9 }),
        ("NIBBLE_FROM", if chained { 1 } else if !units { 9 } else if rows == 1 { 2 } else { 1 }),
    ];
    device.library(&format!("{SLOTS_SOURCE}{PASS_SOURCE}{SOURCE}"), &macros)
}

impl Kernels {
    /// Also gives the library for the probe.
    fn new(device: &Device, system: bool, options: &Options) -> io::Result<(Self, Library)> {
        let (libraries, guessing, chained) = std::thread::scope(|scope| {
            let chained = (options.chaining != Chaining::Never)
                .then(|| scope.spawn(move || compile(device, system, options, Guesses::Off, MOST_ROWS, true)));
            let start = |guesses| CLASSES.map(|rows| scope.spawn(move || compile(device, system, options, guesses, rows, false)));
            let all = [Some(Guesses::Off), (options.guesses != Guesses::Off).then_some(options.guesses)].map(|guesses| guesses.map(start));
            let [libraries, guessing] = all.map(|own| own.map(|own| {
                own.into_iter().map(|one| one.join().expect("compilation does not panic")).collect::<io::Result<Vec<_>>>()
            }).transpose());
            io::Result::Ok((libraries?.expect("every step has routes"), guessing?, chained.map(|one| one.join().expect("compilation does not panic")).transpose()?))
        })?;
        let chained = chained.map(|library| io::Result::Ok(Chained {
            resident: library.pipeline("lwie_expert_step_resident", CHAINED_THREADS)?,
            missing: library.pipeline("lwie_expert_step_missing", CHAINED_THREADS)?,
        })).transpose()?;
        let passes = |library: &Library| io::Result::Ok(Passes {
            gate_up: library.pipeline("lwie_expert_step_in", THREADS)?,
            down: library.pipeline("lwie_expert_step_out", THREADS)?,
        });
        let kernels = Self {
            routes: Routes::new(&libraries, options.joined)?,
            guessing: guessing.map(|libraries| Routes::new(&libraries, options.joined)).transpose()?,
            passes: [passes(&libraries[0])?, passes(&libraries[1])?],
            chained,
            sum: if options.joined { None } else { Some(libraries[0].pipeline("lwie_expert_sum", THREADS)?) },
        };
        Ok((kernels, libraries.into_iter().next().expect("there are five")))
    }

    /// The kernels that wait, if they do on this machine.
    fn waiting(device: &Device, options: &Options) -> io::Result<Self> {
        let (kernels, library) = Self::new(device, true, options)?;
        probe::host_writes_reach_a_running_kernel(device, &library, POLLS)?;
        Ok(kernels)
    }
}

/// The two code values of each byte of IQ4_XS, in FP16.
fn pairs() -> Vec<u16> {
    let half = |value: i8| {
        let size = u16::from(value.unsigned_abs());
        let top = size.ilog2() as u16; // No value is zero.
        u16::from(value < 0) << 15 | (top + 15) << 10 | (size << (10 - top) & 0x3FF)
    };
    (0..256).flat_map(|byte| [half(IQ4_VALUES[byte & 15]), half(IQ4_VALUES[byte >> 4])]).collect()
}

/// Looks until `read` finds something, or the command has ended without it.
fn until<T>(running: &Running, mut read: impl FnMut() -> Option<T>) -> Option<T> {
    loop {
        for _ in 0..256 {
            if let Some(found) = read() {
                return Some(found);
            }
            std::hint::spin_loop();
        }
        if running.ended() {
            return read();
        }
    }
}

impl ExpertStep {
    /// An error of `Spin` is one only when the options ask for it.
    pub fn new(device: &Device, options: &Options) -> io::Result<Self> {
        let host_step = |reason| {
            let kernels = Kernels::new(device, false, options)?.0;
            io::Result::Ok((kernels, Mechanism::HostStep, reason))
        };
        let (kernels, mechanism, reason) = match options.mechanism {
            Some(Mechanism::HostStep) => host_step(None)?,
            Some(Mechanism::Spin) => (Kernels::waiting(device, options)?, Mechanism::Spin, None),
            None => match Kernels::waiting(device, options) {
                Ok(kernels) => (kernels, Mechanism::Spin, None),
                Err(error) => host_step(Some(error.to_string()))?,
            },
        };
        if matches!(options.conversion, Conversion::Host(_)) && mechanism != Mechanism::Spin {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "Only a step that waits lets the host convert"));
        }
        Ok(Self {
            kernels, mechanism, reason,
            convert: if let Conversion::Host(convert) = options.conversion { Some(convert) } else { None },
            chaining: options.chaining,
            one_buffer: options.one_buffer.clone(),
            scratches: (0..options.scratches.max(1)).map(|_| Scratch::new(device)).collect::<io::Result<_>>()?,
            pairs: device.buffer_of(&pairs())?,
            records: device.buffer(BLOCKS * RECORD_STRIDE)?,
            arrivals: device.buffer(MOST_USED * Arrival::WORDS * 4)?,
            guessed: device.buffer(BLOCKS * GUESS_STRIDE)?,
            guesses: options.guesses,
            level: options.guesses,
            planner: None,
            chances: Vec::new(),
            trace: None,
            loses_at: options.loses_at,
            freed: device.buffer(MOST_USED * 4)?,
            routed: device.event()?,
            ticket: 0,
            unfinished: false,
            device: device.clone(),
        })
    }

    pub fn mechanism(&self) -> Mechanism {
        self.mechanism
    }

    /// Why this machine does not run `Spin`, for the information of the engine.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Reads experts ahead by a rule from the next pass on, or no longer. The
    /// store needs rooms for the guesses, and each block but the last the router
    /// of the next one if the rule reads it. A pass with `HostStep` reads none ahead.
    pub fn read_ahead(&mut self, rule: Option<ReadAhead>) -> io::Result<()> {
        if rule.is_some_and(|rule| rule.guesses() > self.guesses) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "The routes of this expert step do not write these guesses"));
        }
        self.planner = Some(Planner::new(rule));
        Ok(())
    }

    /// The chance of each row of the next passes to stay in the text, for the
    /// rules that use it. Without them every row counts as sure.
    pub fn chances(&mut self, chances: &[f32]) {
        self.chances = chances.to_vec();
    }

    /// Records from now on what the routes guess and the blocks miss, and returns
    /// what was recorded before. The routes then write all that they can.
    pub fn record_guesses(&mut self, records: bool) -> Option<Trace> {
        std::mem::replace(&mut self.trace, records.then(Trace::default))
    }

    /// Starts a pass. `mechanism` is that of the step, or `HostStep`.
    ///
    /// # Safety
    /// Every earlier chain of this step has finished.
    pub unsafe fn begin(&mut self, pass: Pass, mechanism: Mechanism) -> io::Result<Chain> {
        if mechanism == Mechanism::Spin && self.mechanism != Mechanism::Spin {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "The kernels of this expert step do not wait for the host"));
        }
        assert!((1..=MOST_ROWS).contains(&pass.rows), "A pass has 1 to {MOST_ROWS} rows, and this one {}", pass.rows);
        if std::mem::replace(&mut self.unfinished, true) {
            // The pass that failed can have left counts behind.
            for scratch in &self.scratches {
                // SAFETY: the caller's promise.
                unsafe { scratch.step.whole().bytes_mut().fill(0) };
            }
        }
        let level = self.planner.as_mut().map_or(self.guesses, |planner| planner.begin(&self.chances));
        self.level = if self.trace.is_some() { self.guesses } else { level };
        Ok(Chain { command: self.device.command()?, running: Vec::new(), pass, mechanism, steps: Vec::new(), reads: 0, waits: 0 })
    }

    fn scratch(&self, block: usize) -> &Scratch {
        &self.scratches[block % self.scratches.len()]
    }

    fn record(&self, block: usize) -> View {
        self.records.view(block * RECORD_STRIDE, Record::WORDS * 4).expect("every block has a record")
    }

    fn guessed(&self, block: usize) -> View {
        self.guessed.view(block * GUESS_STRIDE, GUESS_STRIDE).expect("every block has its guesses")
    }

    fn encode_route(&self, command: &mut Command, store: &Slots, at: At<'_>) {
        let scratch = self.scratch(at.scratch);
        let class = CLASSES.iter().position(|&class| class == row_class(at.rows)).expect("every class has a kernel");
        let table = store.table().part(at.block * EXPERTS * 4, EXPERTS * 4).expect("the table has every block");
        let constants = at.constants(Tiles::All);
        let (rounded, scores, step) = (scratch.rounded.whole(), scratch.scores.whole(), scratch.step.whole());
        let (record, guessed) = (self.record(at.block), self.guessed(at.block));
        let mut views = vec![
            &at.matrices.router, &at.matrices.shared_router, at.operands.input, &table, &rounded, &scores, &step, &record,
        ];
        let guessing = self.kernels.guessing.as_ref().filter(|_| self.level != Guesses::Off);
        if guessing.is_some() {
            // The last block has no next one, and the kernel then reads none.
            views.extend([&guessed, at.matrices.next_router.as_ref().unwrap_or(&at.matrices.router)]);
        }
        let routes = guessing.unwrap_or(&self.kernels.routes);
        command.dispatch(&routes.route[class], &views, &constants, ROUTE_GROUPS);
        if let Some(choose) = &routes.choose {
            command.barrier();
            command.dispatch(choose, &views, &constants, 1);
        }
    }

    fn encode_products(&self, command: &mut Command, store: &Slots, at: At<'_>, tiles: Tiles) {
        let scratch = self.scratch(at.scratch);
        let passes = &self.kernels.passes[usize::from(at.rows > 1)];
        let constants = at.constants(tiles);
        let step = scratch.step.whole();
        let experts = &self.one_buffer.clone().unwrap_or_else(|| store.chunks());
        let groups = |tiles, product| step.part(Step::groups(tiles, product), 12).expect("the step has every size");
        if let Some(chained) = &self.kernels.chained {
            // The two dispatches run beside each other, and beside the next one: the
            // route gives a block either these or the two passes below.
            for (own, pipeline) in [(Tiles::Resident, &chained.resident), (Tiles::Missing, &chained.missing)] {
                let runs = tiles == Tiles::All || tiles == own;
                if !runs || own == Tiles::Missing && self.chaining == Chaining::Resident {
                    continue;
                }
                command.dispatch_indirect(
                    pipeline,
                    &[
                        experts, &at.matrices.shared_gate, &at.matrices.shared_up, &at.matrices.shared_down, &scratch.rounded.whole(),
                        &scratch.hidden.whole(), &scratch.outputs.whole(), &self.pairs.whole(), &step, at.operands.stream_weights,
                        at.operands.streams, &store.table(), &self.arrivals.whole(), &store.staging(), &self.freed.whole(),
                    ],
                    &at.constants(own), &groups(own, Product::Chained),
                );
            }
            if self.chaining == Chaining::Always {
                return;
            }
        }
        command.dispatch_indirect(
            &passes.gate_up,
            &[
                experts, &at.matrices.shared_gate, &at.matrices.shared_up, &scratch.rounded.whole(), &scratch.hidden.whole(),
                &self.pairs.whole(), &step, &store.table(), &self.arrivals.whole(), &store.staging(), &self.freed.whole(),
            ],
            &constants, &groups(tiles, Product::GateUp),
        );
        command.barrier();
        command.dispatch_indirect(
            &passes.down,
            &[
                experts, &at.matrices.shared_down, &scratch.hidden.whole(), &scratch.outputs.whole(), &step,
                at.operands.stream_weights, at.operands.streams, &store.table(), &self.arrivals.whole(), &store.staging(),
                &self.freed.whole(),
            ],
            &constants, &groups(tiles, Product::Down),
        );
    }

    /// The sum when it is a dispatch of its own.
    fn encode_sum(&self, command: &mut Command, at: At<'_>) {
        let Some(sum) = &self.kernels.sum else { return };
        let scratch = self.scratch(at.scratch);
        let (outputs, step) = (scratch.outputs.whole(), scratch.step.whole());
        command.barrier();
        // The kernel has no use for the first three places.
        let views = [&outputs, &outputs, &outputs, &outputs, &step, at.operands.stream_weights, at.operands.streams];
        command.dispatch(sum, &views, &at.constants(Tiles::All), SUM_GROUPS);
    }

    /// Adds the experts of a block into the streams. The caller puts a barrier
    /// before it and after it. With `HostStep` this waits for the route. After an
    /// error no command of the chain runs, and the pass is lost.
    ///
    /// # Safety
    /// Only commands of this chain use the store until the chain has finished,
    /// and the host changes the store through this step only.
    pub unsafe fn encode(
        &mut self, chain: &mut Chain, store: &mut Slots, block: usize, matrices: &Matrices, operands: Operands<'_>,
    ) -> io::Result<()> {
        let rows = chain.pass.rows;
        let streams = STREAMS as usize;
        assert!(rows * ROW * 4 <= operands.input.length() && rows * streams * 4 <= operands.stream_weights.length());
        assert!(rows * streams * ROW * 4 <= operands.streams.length());
        let own = [&matrices.router, &matrices.shared_router, &matrices.shared_gate, &matrices.shared_up, &matrices.shared_down];
        assert!(
            own.into_iter().chain(&matrices.next_router).all(|matrix| matrix.arranged() != Some(true)),
            "The expert step reads the matrices of block {block} in the order of the file",
        );
        self.ticket += 1;
        let ticket = self.ticket;
        let next = self.guesses_next(matrices);
        chain.steps.push((block, ticket, next));
        // After a host step the expert is there, so only a kernel that waits can lose it.
        let loses = chain.mechanism == Mechanism::Spin && self.loses_at == Some(block);
        let at = At { block, scratch: block, polls: if loses { 0 } else { POLLS }, ticket, rows, matrices, operands, next };
        self.encode_route(&mut chain.command, store, at);
        if chain.mechanism == Mechanism::Spin {
            chain.command.barrier();
            self.encode_products(&mut chain.command, store, at, Tiles::All);
            self.encode_sum(&mut chain.command, at);
            return Ok(());
        }
        let route = std::mem::replace(&mut chain.command, self.device.command()?).commit_and_signal(&self.routed, ticket.into());
        self.encode_products(&mut chain.command, store, at, Tiles::Resident);
        chain.running.push(route);
        chain.split(&self.device)?;
        // SAFETY: the caller's promise. The commands that run use the experts of
        // this block only, which the load names.
        let missed = unsafe { self.host_step(chain, store, block, ticket) }.inspect_err(|_| {
            chain.running.drain(..).for_each(|running| drop(running.wait()));
        })?;
        if missed {
            self.encode_products(&mut chain.command, store, at, Tiles::Missing);
        }
        self.encode_sum(&mut chain.command, at);
        Ok(())
    }

    /// The passes of a block whose route is still there from an earlier chain and
    /// missed nothing. For measurements.
    pub fn encode_again(&self, chain: &mut Chain, store: &Slots, block: usize, matrices: &Matrices, operands: Operands<'_>) {
        let at = At { block, scratch: block, polls: POLLS, ticket: 0, rows: chain.pass.rows, matrices, operands, next: false };
        self.encode_products(&mut chain.command, store, at, Tiles::All);
        self.encode_sum(&mut chain.command, at);
    }

    /// The route of a block over whatever `operands` hold. It goes to `scratch`, so
    /// that `encode_again` still finds the one of the earlier chain. For measurements.
    pub fn encode_route_again(
        &self, chain: &mut Chain, store: &Slots, block: usize, scratch: usize, matrices: &Matrices, operands: Operands<'_>,
    ) {
        let at = At { block, scratch, polls: POLLS, ticket: 0, rows: chain.pass.rows, matrices, operands, next: self.guesses_next(matrices) };
        self.encode_route(&mut chain.command, store, at);
    }

    fn guesses_next(&self, matrices: &Matrices) -> bool {
        self.level == Guesses::Both && matrices.next_router.is_some()
    }

    /// Blocks that keep their routes apart.
    pub fn scratches(&self) -> usize {
        self.scratches.len()
    }

    fn load(pass: Pass, block: usize, record: &Record) -> Load {
        Load {
            uses: 0..record.uses.len(), session: pass.session, token: pass.token, rows: pass.rows, block, counted: true, clock: 0,
        }
    }

    /// Where the kernels look for a missing expert.
    fn arrival(&self, missing: usize) -> View {
        self.arrivals.view(missing * Arrival::WORDS * 4, Arrival::WORDS * 4).expect("every missing expert has a place")
    }

    /// Serves the route of a block that the device has just run. Whether an
    /// expert was missing.
    ///
    /// # Safety
    /// As for `encode`.
    unsafe fn host_step(&mut self, chain: &mut Chain, store: &mut Slots, block: usize, ticket: u32) -> io::Result<bool> {
        let route = &chain.running[chain.running.len() - 2];
        until(route, || (self.routed.value() >= ticket.into()).then_some(()));
        let record = Record::read(self.record(block).words(), ticket)
            .ok_or_else(|| io::Error::other(format!("The device did not route block {block}")))?;
        // SAFETY: the caller's promise.
        let change = unsafe { store.begin(&Self::load(chain.pass, block, &record), &record.uses) };
        if change.reads.len() != record.missing {
            return Err(disagree(block, change.reads.len(), record.missing));
        }
        if change.reads.is_empty() {
            return Ok(false);
        }
        chain.reads += change.reads.len();
        chain.waits += 1;
        // The next command converts the last ones as it computes them. Others
        // have to leave the staging memory before.
        let last = (change.reads.len() - 1) / STAGED * STAGED;
        for (turn, part) in change.reads.chunks(STAGED).enumerate() {
            let first = turn * STAGED;
            // SAFETY: every command that converts has ended.
            unsafe { store.read_staged(part)? };
            if first < last {
                let mut command = self.device.command()?;
                store.encode_staged(&mut command, part)?;
                command.commit().wait()?;
                // SAFETY: their conversion has ended, and every reader comes after it.
                unsafe { store.publish(part) };
            } else {
                // SAFETY: the next command converts them, and every reader comes after it.
                unsafe { store.name(part) };
            }
            for (index, one) in part.iter().enumerate() {
                let staged = (first == last).then(|| (index * STAGE_BYTES, store.place(one.key)));
                let arrival = Arrival { key: one.key, slot: one.slot, evicted: change.evicted.get(first + index).copied(), staged };
                arrival.write(self.arrival(first + index).words(), ticket);
            }
        }
        Ok(true)
    }

    /// Commits the rest of the pass, serves the experts that it misses, and
    /// returns when the device has run it.
    ///
    /// # Safety
    /// As for `encode`.
    pub unsafe fn finish(&mut self, chain: Chain, store: &mut Slots) -> io::Result<Finished> {
        let Chain { command, mut running, pass, mechanism, steps, mut reads, mut waits } = chain;
        running.push(command.commit());
        let mut pending = None;
        let mut stalled = false;
        let mut served = Ok(());
        if mechanism == Mechanism::Spin {
            for (block, ticket, next) in steps {
                let last = running.last().expect("the last command is there");
                let record = self.record(block);
                let Some(record) = until(last, || Record::read(record.words(), ticket)) else {
                    served = Err(io::Error::other(format!("The device did not route block {block}")));
                    break;
                };
                // The kernels of the block before have ended.
                // SAFETY: the caller's promise.
                pending = unsafe { self.settle(store, pending) };
                // Blocks with a scratch of their own do not see that an earlier one stalled.
                stalled = record.stalled || pending.is_some();
                if stalled {
                    break;
                }
                reads += record.missing;
                waits += usize::from(record.missing > 0);
                // SAFETY: the caller's promise. The device waits for this load.
                served = unsafe { self.serve(store, last, Self::load(pass, block, &record), &record, ticket, &mut pending) };
                if served.is_err() {
                    break;
                }
                // SAFETY: the record is there, and the block's guesses came before it.
                unsafe { self.guess(store, block, pass.rows, next, pending.as_ref()) };
            }
        }
        // Every command ends, because a kernel that waits gives up at last.
        let times: Vec<_> = running.into_iter().map(Running::wait).collect();
        // SAFETY: as above, and no command runs.
        unsafe {
            if let Some(lost) = self.settle(store, pending) {
                let lost = lost.experts();
                store.leave(&lost);
                store.withdraw(&lost);
                stalled = true;
            }
        }
        // An error of the device explains one of the wait.
        let times = times.into_iter().collect::<io::Result<_>>()?;
        served?;
        // SAFETY: no command runs.
        let gave_up = |scratch: &Scratch| unsafe { scratch.step.whole().read::<u32>(Step::STALLED / 4, 1) }[0] != 0;
        if !stalled && self.scratches.iter().any(gave_up) {
            return Err(io::Error::other("A kernel of the expert step did not find an expert that the host had read"));
        }
        self.unfinished = stalled;
        if let Some(planner) = self.planner.as_mut().filter(|_| !stalled) {
            planner.end(reads);
        }
        Ok(Finished { times, reads, waits, stalled })
    }

    /// Counts the experts that the device has converted as stored, and returns
    /// those that it has not.
    ///
    /// # Safety
    /// The kernels that converted them have ended.
    unsafe fn settle(&self, store: &mut Slots, pending: Option<Pending>) -> Option<Pending> {
        let Pending { ticket, reads } = pending?;
        let view = self.freed.whole();
        let freed = view.words();
        let (done, lost): (Vec<_>, Vec<_>) = reads.into_iter()
            .partition(|(index, _)| freed[*index].load(Ordering::Acquire) == ticket);
        let done = Pending { ticket, reads: done }.experts();
        store.leave(&done);
        // SAFETY: the caller's promise. The table already has what this writes.
        unsafe { store.name(&done) };
        (!lost.is_empty()).then_some(Pending { ticket, reads: lost })
    }

    /// Reads ahead what the rule takes from the guesses of a block that has just
    /// been served. `pending` has the experts that it missed.
    ///
    /// # Safety
    /// The route has written its guesses.
    unsafe fn guess(&mut self, store: &Slots, block: usize, rows: usize, next: bool, pending: Option<&Pending>) {
        let active = self.planner.as_ref().is_some_and(Planner::active);
        if !active && self.trace.is_none() {
            return;
        }
        // SAFETY: the caller's promise.
        let rows = unsafe { self.guesses(block, rows, next) };
        let absent = |key: u32| store.expert(key).is_none();
        if let Some(trace) = &mut self.trace {
            if block == 0 {
                trace.begin(&self.chances);
            }
            let missing = pending.map_or(&[][..], |pending| &pending.reads);
            trace.block(block, missing.iter().map(|(_, one)| one.key), &rows, absent);
        }
        if let Some(planner) = self.planner.as_mut().filter(|_| active) {
            store.pass(block);
            planner.choose(block, &rows, absent).into_iter().for_each(|key| store.guess(key));
        }
    }

    /// Gives the store the load of a block, and reads what it misses while the
    /// device waits. On an error the device gives up at once.
    ///
    /// # Safety
    /// The device waits for this load, or misses nothing.
    unsafe fn serve(
        &self, store: &mut Slots, running: &Running, load: Load, record: &Record, ticket: u32, pending: &mut Option<Pending>,
    ) -> io::Result<()> {
        // SAFETY: the caller's promise.
        let change = unsafe { store.begin(&load, &record.uses) };
        let refuse = || for missing in 0..record.missing {
            let view = self.arrival(missing);
            if view.words()[0].load(Ordering::Acquire) != ticket {
                Arrival::refuse(view.words(), ticket);
            }
        };
        if change.reads.len() != record.missing {
            refuse();
            return Err(disagree(load.block, change.reads.len(), record.missing));
        }
        if change.reads.is_empty() {
            return Ok(());
        }
        // The kernel takes one expert out of the table for each that it stores.
        assert!(change.evicted.len() <= change.reads.len(), "a load evicts no more experts than it reads");
        *pending = Some(Pending { ticket, reads: change.reads.iter().copied().enumerate().collect() });
        for (turn, part) in change.reads.chunks(STAGED).enumerate() {
            let first = turn * STAGED;
            if turn > 0 {
                // The kernels have to leave the rooms of the turn before.
                let view = self.freed.view((first - STAGED) * 4, STAGED * 4)?;
                let empty = || view.words().iter().all(|word| word.load(Ordering::Acquire) == ticket).then_some(());
                if until(running, empty).is_none() {
                    return Ok(()); // The device gave up, and `finish` sees it.
                }
            }
            // Those that nobody guessed go to the first rooms, one after another.
            let (mut reads, mut expected) = (Vec::new(), Vec::new());
            for (index, one) in part.iter().enumerate() {
                let expert = Expected {
                    view: self.arrival(first + index),
                    ticket,
                    arrival: Arrival { key: one.key, slot: one.slot, evicted: change.evicted.get(first + index).copied(), staged: None },
                    place: store.place(one.key),
                    staging: store.staging(),
                    slot: store.slot(one.slot),
                    convert: self.convert,
                };
                if !store.guessed(one.key) {
                    reads.push(*one);
                    expected.push(expert);
                    continue;
                }
                let answer = move |room: Option<usize>| match room {
                    Some(room) => expert.arrive(room),
                    // The pass is lost, and the next one reads the expert itself.
                    None => Arrival::refuse(expert.view.words(), expert.ticket),
                };
                assert!(store.ask(one.key, Box::new(answer)).is_ok(), "only this thread takes a guess away");
            }
            let arrived = Box::new(move |index: usize| expected[index].arrive(index * STAGE_BYTES));
            // SAFETY: the rooms are free, and the kernels wait for `arrived`.
            if let Err(error) = unsafe { store.read_staged_each(&reads, arrived) } {
                refuse();
                return Err(error);
            }
        }
        Ok(())
    }

    /// The experts of each row of a block that the last chain ran, best first,
    /// and their weights with the one of the shared expert after them.
    ///
    /// # Safety
    /// No command uses this step, and no later block has taken its place.
    pub unsafe fn routes(&self, block: usize, rows: usize) -> (Vec<u32>, Vec<f32>) {
        let step = self.scratch(block).step.whole();
        // SAFETY: the caller's promise.
        unsafe { (step.read(Step::CHOSEN / 4, rows * USED), step.read(Step::WEIGHTS / 4, rows * PLACES)) }
    }

    /// What the last route of a block guessed for each row. `next` says whether
    /// its matrices had the router of the next block. Empty if the options ask
    /// for no guesses.
    ///
    /// # Safety
    /// The route has ended: the host has seen its record, or the chain has finished.
    pub unsafe fn guesses(&self, block: usize, rows: usize, next: bool) -> Vec<Guess> {
        if self.level == Guesses::Off {
            return Vec::new();
        }
        let view = self.guessed(block);
        view.words().chunks(Guess::WORDS).take(rows).map(|words| Guess::read(words, next && self.level == Guesses::Both)).collect()
    }
}

fn disagree(block: usize, host: usize, device: usize) -> io::Error {
    io::Error::other(format!("Block {block} misses {device} experts on the device and {host} in the account of the store"))
}
