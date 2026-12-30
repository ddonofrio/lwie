//! The kernels of the step on the device, and the host's part of a wait.

use super::ahead::{Planner, ReadAhead, Trace};
use super::shared::{Arrival, Guess, Guesses, Product, Record, Step, Tiles, MOST_USED, PLACES};
use super::{probe, Mechanism, SOURCE};
use crate::decode::IQ4_VALUES;
use crate::dense::Weights;
use crate::dense_product::{row_class, MOST_ROWS};
use crate::expert_store::{Placed, Slots, SLOTS_SOURCE, STAGED, STAGE_BYTES};
use crate::metal::{now, Buffer, Command, Device, Event, Library, ByteOrder, Pipeline, Running, Times, View, HARDWARE};
use crate::qwen4::{Experts, EXPERT_WIDTH, STREAMS, WIDTH};
use crate::routing::store::Load;
use crate::routing::{BLOCKS, EXPERTS, USED};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Duration;

const PASS_SOURCE: &str = include_str!("../expert_pass.metal");
const THREADS: usize = 128;
const CHAINED_THREADS: usize = 64;
/// Rows that a threadgroup of the router takes with `Sharing::sliced`.
const SLICE: usize = 4;
/// Threadgroups of the router product for each slice, and for all with `Sharing::spread`.
const ROUTE_GROUPS: usize = 16;
const SPREAD_GROUPS: usize = 64;
const SUM_GROUPS: usize = 16;
/// The kernels of the router are compiled for these rows, and those of the
/// passes for the first three, of which the last serves all others.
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

/// When the device rearranges a missing expert. Two passes that miss more experts
/// than `STAGED` always do it first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conversion {
    /// The device multiplies with the bytes as the file has them, and rearranges
    /// them beside the products of down.
    Later,
    /// The threadgroups that waited for the expert, before their products. The
    /// outputs of a row then have the same bits whether its experts were in the
    /// store or not.
    First,
}

/// Which blocks compute both products of their experts in one dispatch, whose
/// down starts beside the last threadgroups of gate and up. Others wait between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chaining {
    Never,
    /// Those that miss no expert. The route decides.
    Resident,
    /// All.
    Always,
}

/// How the products of the experts compute. Only `rounded` changes a bit on an Apple
/// M5 Pro. Whole passes take 0.2 to 0.6 ms less with the default than with `PLAIN`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Form {
    /// Codes and scales take less arithmetic (`NARROW` of the source).
    pub narrow: bool,
    /// Lanes load the next codes early (`AHEAD`).
    pub ahead: bool,
    /// The matrix units take 32 inputs at a time (`STEP`).
    pub wide: bool,
    /// The outputs of the experts are BF16 until their sum (`OUTPUT_BF16`).
    /// Passes of 1, 2, 4 and 8 rows stay within the fidelity marks with it.
    pub rounded: bool,
    /// Less code chooses the experts and writes their lists, in passes of up to 4 rows
    /// (`SHORT_ROUTE`). Larger passes gain nothing from it.
    pub short_route: bool,
}

impl Form {
    /// Without any of these changes. For comparisons.
    pub const PLAIN: Self = Self { narrow: false, ahead: false, wide: false, rounded: false, short_route: false };
}

impl Default for Form {
    fn default() -> Self {
        Self { narrow: true, ahead: true, wide: true, rounded: true, short_route: true }
    }
}

#[derive(Debug, Clone)]
pub struct Options {
    /// `None` takes `Spin` where it works.
    pub mechanism: Option<Mechanism>,
    /// Whether the choice of the experts and the sum run inside the dispatches
    /// before them.
    pub joined: bool,
    /// Leaves out the matrix units and takes the same kernels for passes of every
    /// size, which then have the same bits.
    pub registers: bool,
    /// Blocks that keep their routes apart. More than one serves measurements only.
    pub scratches: usize,
    /// A block whose kernels never look for a missing expert, so that the pass is
    /// lost there if the block misses one. For tests only.
    pub loses_at: Option<usize>,
    /// For checks: the probe at the start fails, as on a device that is busy.
    pub fails_probe: bool,
    /// The most that the routes can guess for reading ahead. Without a rule,
    /// which [`ExpertStep::read_ahead`] sets, they write it and nobody reads it.
    pub guesses: Guesses,
    pub conversion: Conversion,
    pub chaining: Chaining,
    pub sharing: Sharing,
    /// A copy of all slots, one after another, which the passes read in place of
    /// the store. For measurements without misses only.
    pub one_buffer: Option<View>,
    pub form: Form,
}

/// How the threadgroups share the rows of a pass around its products. No choice
/// changes a bit of the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sharing {
    /// From three rows on, a row goes into its streams once its last expert has
    /// ended, and not after the last expert of the pass.
    pub each_row: bool,
    /// The router product has threadgroups of its own for each four rows, from five on.
    pub sliced: bool,
    /// The router product adds the lanes of four rows in one reduction.
    pub packed: bool,
    /// The router product has 64 threadgroups for up to eight rows, and not 16 for each
    /// slice. Why this is faster has not been shown.
    pub spread: bool,
}

impl Sharing {
    /// The slices of the router product in a kernel compiled for `class` rows.
    fn slices(self, class: usize) -> usize {
        if self.sliced { class.div_ceil(SLICE) } else { 1 }
    }

    /// The threadgroups that share the experts of a router, for each slice.
    fn route_groups(self, class: usize) -> usize {
        if self.spread { SPREAD_GROUPS / self.slices(class) } else { ROUTE_GROUPS }
    }

    /// One threadgroup scores all rows, and one adds them all. For comparisons.
    pub const NONE: Self = Self { each_row: false, sliced: false, packed: false, spread: false };
}

impl Default for Sharing {
    /// The fastest on an Apple M5 Pro from 4 rows on. At 1 and 2 the difference is noise.
    fn default() -> Self {
        Self { each_row: true, sliced: true, packed: true, spread: true }
    }
}

impl Options {
    /// Whether blocks that miss experts take two passes that round as the chained one.
    fn rounds_alike(&self) -> bool {
        self.chaining == Chaining::Resident && self.conversion == Conversion::First
    }

    /// The rows that the kernels for passes of `class` rows are compiled for. With
    /// `registers` all have one form, so that a row has the same bits in every pass.
    fn compiled(&self, class: usize) -> usize {
        if self.registers { MOST_ROWS } else { class }
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mechanism: None, joined: true, registers: false, scratches: 1, loses_at: None, fails_probe: false, guesses: Guesses::Off, conversion: Conversion::First,
            chaining: Chaining::Resident, sharing: Sharing::default(), one_buffer: None,
            form: Form::default(),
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

/// Where the output of a row goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Output {
    /// Times its weights into the four streams of the row.
    #[default]
    Streams,
    /// As it is into `Operands::streams`, which then has 2,048 values for each row.
    /// A kernel after the step adds them into the streams.
    Row,
}

/// The rows of a pass, one after another in f32.
#[derive(Debug, Clone, Copy)]
pub struct Operands<'a> {
    /// The mixed row of each, 2,048 values.
    pub input: &'a View,
    /// Four weights for each row.
    pub stream_weights: &'a View,
    /// Four streams of 2,048 values for each row. The step adds to them, unless
    /// `output` is `Output::Row`.
    pub streams: &'a View,
    pub output: Output,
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
    /// When the host served each block that missed an expert, once asked for.
    served: Option<Vec<(f64, f64)>>,
}

impl Chain {
    /// Has the chain note when the host serves missing experts.
    pub fn note(&mut self) {
        self.served = Some(Vec::new());
    }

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
    /// After `Chain::note`, from when the host saw the route of each of these
    /// blocks to when its experts were there, on the clock of `times`.
    pub served: Vec<(f64, f64)>,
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
    choose: Option<Vec<Pipeline>>,
}

impl Routes {
    fn new(libraries: &[Library], joined: bool) -> io::Result<Self> {
        Ok(Self {
            route: libraries.iter().map(|library| library.pipeline("lwie_expert_route", THREADS)).collect::<io::Result<_>>()?,
            choose: if joined {
                None
            } else {
                Some(libraries.iter().map(|library| library.pipeline("lwie_expert_choose", THREADS)).collect::<io::Result<_>>()?)
            },
        })
    }
}

struct Kernels {
    routes: Routes,
    /// Those that also guess, if the options ask for them.
    guessing: Option<Routes>,
    passes: [Passes; 3],
    /// For one or two rows, and for more.
    chained: Option<[Chained; 2]>,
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
    fn constants(&self, tiles: Tiles) -> [u32; 7] {
        [self.ticket, self.rows as u32, (self.block * EXPERTS) as u32, self.polls, tiles as u32, self.next.into(), (self.operands.output == Output::Row).into()]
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
    /// Tokens after the prompt when the next pass begins, and whether the store can take
    /// guesses then.
    after: u32,
    rooms: bool,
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
    unproven: Option<Unproven>,
    /// A probe that runs beside the caller. It holds what `unproven` had.
    trial: Option<Trial>,
    chaining: Chaining,
    sharing: Sharing,
    /// The threadgroups for a slice of the router, for each of `CLASSES`.
    route_groups: [usize; CLASSES.len()],
    one_buffer: Option<View>,
    form: Form,
}

/// `chained` gives the library of the chained kernels, which serve one and two
/// rows if compiled for two, and otherwise any larger number.
fn compile(device: &Device, system: bool, options: &Options, guesses: Guesses, rows: usize, chained: bool) -> io::Result<Library> {
    // Other chips lack the matrix units, and registers then do every product.
    let known = device.name() == HARDWARE;
    let units = known && !options.registers;
    // The arithmetic of the chained kernels, whichever way a block takes.
    let alike = chained || options.rounds_alike();
    let form = options.form;
    let macros = [
        ("NARROW", (form.narrow && alike).into()),
        ("AHEAD", form.ahead.into()),
        ("STEP", if form.wide && alike { 32 } else { 16 }),
        ("OUTPUT_BF16", form.rounded.into()),
        ("SHORT_ROUTE", (form.short_route && rows <= 4).into()),
        ("ROWS", rows as i64),
        ("SYSTEM", system.into()),
        ("JOINED", options.joined.into()),
        ("LATER", (options.conversion == Conversion::Later).into()),
        ("FORMS", options.chaining as i64),
        ("GUESSES", guesses as i64),
        ("EACH_ROW", (options.sharing.each_row && rows > 2).into()),
        ("ROUTE_GROUPS", options.sharing.route_groups(rows) as i64),
        ("SLICED", options.sharing.sliced.into()),
        ("PACKED", options.sharing.packed.into()),
        ("ONE_BUFFER", options.one_buffer.is_some().into()),
        // `tiles-walk-split4` of ../../expert-pass.md, and its form for one row, or
        // `tiles-walk-chained-once-split2`.
        ("LAYOUT", 4),
        ("METHOD", 1),
        ("LOCAL_TABLE", 1),
        ("PIECES", if alike { 2 } else { 4 }),
        ("SIMDS", if alike { 2 } else { 4 }),
        ("CHAINED", if chained { 2 } else { 0 }),
        ("STAGED", alike.into()),
        ("ROW_ONCE", alike.into()),
        ("COHERENT_BF16", known.into()),
        ("MATRIX_FROM", if units { 3 } else { 9 }),
        ("ONE_FORM", options.registers.into()),
        ("NIBBLE_FROM", if alike { 0 } else if !units { 9 } else if rows == 1 { 2 } else { 1 }),
    ];
    let source = format!("{SLOTS_SOURCE}{PASS_SOURCE}{SOURCE}");
    // If the chained passes and the two rounded apart, the bits of a row would tell
    // whether its experts were in the store.
    device.library_alike(&source, &macros)
}

impl Kernels {
    /// Also gives the library for the probe.
    fn new(device: &Device, system: bool, options: &Options) -> io::Result<(Self, Library)> {
        let (libraries, guessing, chained) = std::thread::scope(|scope| {
            let chained = (options.chaining != Chaining::Never)
                .then(|| [2, MOST_ROWS].map(|rows| scope.spawn(move || compile(device, system, options, Guesses::Off, options.compiled(rows), true))));
            let start = |guesses| CLASSES.map(|rows| scope.spawn(move || compile(device, system, options, guesses, options.compiled(rows), false)));
            let all = [Some(Guesses::Off), (options.guesses != Guesses::Off).then_some(options.guesses)].map(|guesses| guesses.map(start));
            let [libraries, guessing] = all.map(|own| own.map(|own| {
                own.into_iter().map(|one| one.join().expect("compilation does not panic")).collect::<io::Result<Vec<_>>>()
            }).transpose());
            io::Result::Ok((
                libraries?.expect("every step has routes"), guessing?,
                chained.map(|both| both.map(|one| one.join().expect("compilation does not panic"))),
            ))
        })?;
        let both = |library: io::Result<Library>| {
            let library = library?;
            io::Result::Ok(Chained {
                resident: library.pipeline("lwie_expert_step_resident", CHAINED_THREADS)?,
                missing: library.pipeline("lwie_expert_step_missing", CHAINED_THREADS)?,
            })
        };
        let chained = chained.map(|[few, more]| io::Result::Ok([both(few)?, both(more)?])).transpose()?;
        let threads = if options.rounds_alike() { CHAINED_THREADS } else { THREADS };
        let passes = |library: &Library| io::Result::Ok(Passes {
            gate_up: library.pipeline("lwie_expert_step_in", threads)?,
            down: library.pipeline("lwie_expert_step_out", threads)?,
        });
        let kernels = Self {
            routes: Routes::new(&libraries, options.joined)?,
            guessing: guessing.map(|libraries| Routes::new(&libraries, options.joined)).transpose()?,
            passes: [passes(&libraries[0])?, passes(&libraries[1])?, passes(&libraries[2])?],
            chained,
            sum: if options.joined { None } else { Some(libraries[0].pipeline("lwie_expert_sum", THREADS)?) },
        };
        Ok((kernels, libraries.into_iter().next().expect("there are five")))
    }

}

fn probe_start(device: &Device, library: &Library, options: &Options) -> io::Result<()> {
    if options.fails_probe {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "the options ask for a probe that fails"));
    }
    probe::host_writes_reach_a_running_kernel(device, library, POLLS, &AtomicBool::new(false))
}

/// The kernels that wait and the library of their probe, after a probe that failed.
type Unproven = (Kernels, Library);

#[derive(Default)]
struct Signs {
    stop: AtomicBool,
    passed: AtomicBool,
}

struct Trial {
    signs: Arc<Signs>,
    /// None once it has ended.
    thread: Option<JoinHandle<(Unproven, io::Result<()>)>>,
}

impl Trial {
    fn runs(&self) -> bool {
        self.thread.as_ref().is_some_and(|thread| !thread.is_finished())
    }

    /// None after a panic, which leaves the step as it was, for good.
    fn end(mut self) -> Option<(Unproven, io::Result<()>)> {
        self.signs.stop.store(true, Ordering::Relaxed);
        self.thread.take()?.join().ok()
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        if let Some(thread) = self.thread.take() {
            self.signs.stop.store(true, Ordering::Relaxed);
            let _ = thread.join();
        }
    }
}

/// The two code values of each byte of IQ4_XS, in FP16.
pub(crate) fn pairs() -> Vec<u16> {
    let half = |value: i8| {
        let size = u16::from(value.unsigned_abs());
        let top = size.ilog2() as u16; // No value is zero.
        u16::from(value < 0) << 15 | (top + 15) << 10 | (size << (10 - top) & 0x3FF)
    };
    (0..256).flat_map(|byte| [half(IQ4_VALUES[byte & 15]), half(IQ4_VALUES[byte >> 4])]).collect()
}

/// The block that the host serves while its kernels wait.
struct Turn<'a> {
    /// The last command of the pass.
    running: &'a Running,
    ticket: u32,
    /// The block after it and its ticket. Its route runs once the kernels of this one
    /// have ended.
    next: Option<(usize, u32)>,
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
        let mut unproven = None;
        let (kernels, mechanism, reason) = match options.mechanism {
            Some(Mechanism::HostStep) => host_step(None)?,
            Some(Mechanism::Spin) => {
                let (kernels, library) = Kernels::new(device, true, options)?;
                probe_start(device, &library, options)?;
                (kernels, Mechanism::Spin, None)
            }
            None => match Kernels::new(device, true, options) {
                Ok((kernels, library)) => match probe_start(device, &library, options) {
                    Ok(()) => (kernels, Mechanism::Spin, None),
                    Err(error) => {
                        unproven = Some((kernels, library));
                        host_step(Some(error.to_string()))?
                    }
                },
                Err(error) => host_step(Some(error.to_string()))?,
            },
        };
        Ok(Self {
            kernels, mechanism, reason, unproven, trial: None,
            chaining: options.chaining,
            sharing: options.sharing,
            route_groups: CLASSES.map(|class| options.sharing.route_groups(options.compiled(class))),
            one_buffer: options.one_buffer.clone(),
            form: options.form,
            scratches: (0..options.scratches.max(1)).map(|_| Scratch::new(device)).collect::<io::Result<_>>()?,
            pairs: device.buffer_of(&pairs())?,
            records: device.buffer(BLOCKS * RECORD_STRIDE)?,
            arrivals: device.buffer(MOST_USED * Arrival::WORDS * 4)?,
            guessed: device.buffer(BLOCKS * GUESS_STRIDE)?,
            guesses: options.guesses,
            level: options.guesses,
            planner: None,
            chances: Vec::new(),
            after: 0,
            rooms: true,
            trace: None,
            loses_at: options.loses_at,
            freed: device.buffer(MOST_USED * 4)?,
            routed: device.event()?,
            ticket: 0,
            unfinished: false,
            device: device.clone(),
        })
    }

    pub fn form(&self) -> Form {
        self.form
    }

    pub fn mechanism(&self) -> Mechanism {
        self.mechanism
    }

    /// Why the step does not run `Spin`, for the information of the engine.
    pub fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }

    /// Whether a probe failed that can still pass. A device that was busy can fail it.
    pub fn unproven(&self) -> bool {
        self.unproven.is_some() || self.trial.is_some()
    }

    /// Repeats a probe that failed, on a thread of its own, so that nothing waits for it.
    /// The step stays as it is until `end_probe`, and no pass may run before that.
    pub fn start_probe(&mut self) {
        let Some(unproven) = self.unproven.take() else {
            return;
        };
        let signs = Arc::new(Signs::default());
        let (device, shared) = (self.device.clone(), signs.clone());
        let thread = std::thread::spawn(move || {
            let result = probe::host_writes_reach_a_running_kernel(&device, &unproven.1, POLLS, &shared.stop);
            shared.passed.store(result.is_ok(), Ordering::Release);
            (unproven, result)
        });
        self.trial = Some(Trial { signs, thread: Some(thread) });
    }

    /// Whether the probe that `start_probe` began has passed. The step runs `Spin` from
    /// `end_probe` on.
    pub fn proven(&self) -> bool {
        self.trial.as_ref().is_some_and(|trial| trial.signs.passed.load(Ordering::Acquire))
    }

    /// Ends the probe of `start_probe` and cuts its wait for a busy device short. The
    /// step runs `Spin` from now on if it passed, and otherwise `reason` tells why not.
    /// None if there was no probe or it was cut.
    pub fn end_probe(&mut self) -> Option<io::Result<()>> {
        let (unproven, result) = self.trial.take()?.end()?;
        match &result {
            Ok(()) => (self.kernels, self.mechanism, self.reason) = (unproven.0, Mechanism::Spin, None),
            Err(error) => {
                self.unproven = Some(unproven);
                if error.kind() == io::ErrorKind::Interrupted {
                    return None;
                }
                self.reason = Some(error.to_string());
            }
        }
        Some(result)
    }

    /// `start_probe` and its whole wait, a second or two where it fails.
    pub fn probe_again(&mut self) -> Option<io::Result<()>> {
        self.start_probe();
        while self.trial.as_ref().is_some_and(Trial::runs) {
            std::thread::sleep(Duration::from_millis(1));
        }
        self.end_probe()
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

    /// Tells that a prompt has ended, so the next passes are the first of a reply.
    pub fn begin_reply(&mut self) {
        if let Some(planner) = &mut self.planner {
            planner.restart();
        }
    }

    /// Whether the rule can read ahead in a pass that begins `after` tokens behind the
    /// prompt. Later ones never do again before the next prompt. `HostStep` never does,
    /// so it takes no slots for guesses.
    pub fn reads_ahead(&self, after: u32) -> bool {
        self.mechanism == Mechanism::Spin && self.planner.as_ref().and_then(Planner::rule).is_some_and(|rule| rule.reaches(after))
    }

    /// Where the next pass begins, in tokens after the prompt. Without `rooms` its
    /// routes guess nothing.
    pub fn place(&mut self, after: u32, rooms: bool) {
        (self.after, self.rooms) = (after, rooms);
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
        let level = self.planner.as_mut().map_or(self.guesses, |planner| planner.begin(&self.chances, self.rooms.then_some(self.after)));
        self.level = if self.trace.is_some() { self.guesses } else { level };
        Ok(Chain { command: self.device.command()?, running: Vec::new(), pass, mechanism, steps: Vec::new(), reads: 0, waits: 0, served: None })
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
        let groups = self.sharing.slices(at.rows) * self.route_groups[class];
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
        command.dispatch(&routes.route[class], &views, &constants, groups);
        if let Some(choose) = &routes.choose {
            command.barrier();
            command.dispatch(&choose[class], &views, &constants, 1);
        }
    }

    fn encode_products(&self, command: &mut Command, store: &Slots, at: At<'_>, tiles: Tiles) {
        let scratch = self.scratch(at.scratch);
        let passes = &self.kernels.passes[at.rows.min(3) - 1];
        let constants = at.constants(tiles);
        let step = scratch.step.whole();
        let experts = &self.one_buffer.clone().unwrap_or_else(|| store.chunks());
        let groups = |tiles, product| step.part(Step::groups(tiles, product), 12).expect("the step has every size");
        if let Some(chained) = &self.kernels.chained {
            let chained = &chained[usize::from(at.rows > 2)];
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
        let outputs = if operands.output == Output::Row { 1 } else { streams };
        assert!(rows * outputs * ROW * 4 <= operands.streams.length());
        let own = [&matrices.router, &matrices.shared_router, &matrices.shared_gate, &matrices.shared_up, &matrices.shared_down];
        assert!(
            own.into_iter().chain(&matrices.next_router).all(|matrix| matches!(matrix.order(), None | Some(ByteOrder::File))),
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
        let began = chain.served.is_some().then(now);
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
        if let (Some(served), Some(began)) = (&mut chain.served, began) {
            served.push((began, now()));
        }
        Ok(true)
    }

    /// Commits the rest of the pass, serves the experts that it misses, and
    /// returns when the device has run it.
    ///
    /// # Safety
    /// As for `encode`.
    pub unsafe fn finish(&mut self, chain: Chain, store: &mut Slots) -> io::Result<Finished> {
        let Chain { command, mut running, pass, mechanism, steps, mut reads, mut waits, mut served } = chain;
        running.push(command.commit());
        let mut pending = None;
        let mut stalled = false;
        let mut outcome = Ok(());
        if mechanism == Mechanism::Spin {
            let mut steps = steps.into_iter().peekable();
            while let Some((block, ticket, next)) = steps.next() {
                let last = running.last().expect("the last command is there");
                let record = self.record(block);
                let Some(record) = until(last, || Record::read(record.words(), ticket)) else {
                    outcome = Err(io::Error::other(format!("The device did not route block {block}")));
                    break;
                };
                // The kernels of the block before have ended.
                // SAFETY: the caller's promise.
                pending = unsafe { self.settle(store, pending) };
                stalled = record.stalled || pending.is_some();
                if stalled {
                    self.refuse(&record, ticket);
                    break;
                }
                reads += record.missing;
                waits += usize::from(record.missing > 0);
                let began = (record.missing > 0 && served.is_some()).then(now);
                // SAFETY: the caller's promise. The device waits for this load.
                outcome = unsafe { self.serve(store, &Turn { running: last, ticket, next: steps.peek().map(|&(block, ticket, _)| (block, ticket)) }, Self::load(pass, block, &record), &record, &mut pending) };
                if outcome.is_err() {
                    break;
                }
                if let (Some(served), Some(began)) = (&mut served, began) {
                    served.push((began, now()));
                }
                // SAFETY: the record is there, and the block's guesses came before it.
                unsafe { self.guess(store, block, pass.rows, next, pending.as_ref()) };
            }
            // The pass is lost. Blocks with a scratch of their own do not see that, and
            // would look for their experts until they give up. A slow device ends a
            // command that takes so long.
            for (block, ticket, _) in steps {
                let last = running.last().expect("the last command is there");
                let record = self.record(block);
                let Some(record) = until(last, || Record::read(record.words(), ticket)) else { break };
                self.refuse(&record, ticket);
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
        outcome?;
        // SAFETY: no command runs.
        let gave_up = |scratch: &Scratch| unsafe { scratch.step.whole().read::<u32>(Step::STALLED / 4, 1) }[0] != 0;
        if !stalled && self.scratches.iter().any(gave_up) {
            return Err(io::Error::other("A kernel of the expert step did not find an expert that the host had read"));
        }
        // SAFETY: no command runs.
        let left = |scratch: &Scratch| unsafe { scratch.step.whole().read::<u32>(Step::COUNTS.start / 4, Step::COUNTS.len() / 4) }.iter().any(|&count| count != 0);
        if !stalled && self.scratches.iter().any(left) {
            return Err(io::Error::other("The expert step did not add every row"));
        }
        self.unfinished = stalled;
        if let Some(planner) = self.planner.as_mut().filter(|_| !stalled) {
            planner.end(reads);
        }
        Ok(Finished { times, reads, waits, served: served.unwrap_or_default(), stalled })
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

    /// Tells the kernels of a block that the experts they still wait for will not come.
    fn refuse(&self, record: &Record, ticket: u32) {
        for missing in 0..record.missing {
            let view = self.arrival(missing);
            if view.words()[0].load(Ordering::Acquire) != ticket {
                Arrival::refuse(view.words(), ticket);
            }
        }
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
                trace.begin(&self.chances, self.after);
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
        &self, store: &mut Slots, turn: &Turn<'_>, load: Load, record: &Record, pending: &mut Option<Pending>,
    ) -> io::Result<()> {
        let &Turn { running, ticket, next } = turn;
        // SAFETY: the caller's promise.
        let change = unsafe { store.begin(&load, &record.uses) };
        if change.reads.len() != record.missing {
            self.refuse(record, ticket);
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
                let empty = || view.words().iter().all(|word| word.load(Ordering::Acquire) == ticket);
                // The kernels end without these experts only if they gave up.
                let lost = || next.is_some_and(|(block, ticket)| Record::read(self.record(block).words(), ticket).is_some());
                // They may leave between the two looks, so a loss is only sure after a second one.
                let emptied = || if empty() { Some(true) } else { lost().then(empty) };
                if until(running, emptied) != Some(true) {
                    return Ok(()); // `finish` sees that the pass is lost.
                }
            }
            // Those that nobody guessed go to the first rooms, one after another.
            let (mut reads, mut arrivals) = (Vec::new(), Vec::new());
            for (index, one) in part.iter().enumerate() {
                let (view, place) = (self.arrival(first + index), store.place(one.key));
                let arrival = Arrival { key: one.key, slot: one.slot, evicted: change.evicted.get(first + index).copied(), staged: None };
                if !store.guessed(one.key) {
                    arrivals.push((view, Arrival { staged: Some((reads.len() * STAGE_BYTES, place)), ..arrival }));
                    reads.push(*one);
                    continue;
                }
                let answer = move |room: Option<usize>| match room {
                    Some(room) => Arrival { staged: Some((room, place)), ..arrival }.write(view.words(), ticket),
                    // The pass is lost, and the next one reads the expert itself.
                    None => Arrival::refuse(view.words(), ticket),
                };
                assert!(store.ask(one.key, Box::new(answer)).is_ok(), "only this thread takes a guess away");
            }
            let arrived = Box::new(move |index: usize| {
                let (view, arrival) = &arrivals[index];
                arrival.write(view.words(), ticket);
            });
            // SAFETY: the rooms are free, and the kernels wait for `arrived`.
            if let Err(error) = unsafe { store.read_staged_each(&reads, arrived) } {
                self.refuse(record, ticket);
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

    /// The router's scores of every expert for each row of such a block, which the
    /// choice of `routes` comes from.
    ///
    /// # Safety
    /// As for `routes`.
    pub unsafe fn scores(&self, block: usize, rows: usize) -> Vec<f32> {
        // The score of the shared expert's gate follows those of a row.
        // SAFETY: the caller's promise.
        let all: Vec<f32> = unsafe { self.scratch(block).scores.whole().read(0, rows * (EXPERTS + 1)) };
        all.chunks(EXPERTS + 1).flat_map(|row| &row[..EXPERTS]).copied().collect()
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
