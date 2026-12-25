//! The kernels of the step on the device, and the host's part of a wait.

use super::shared::{Arrival, Guess, Guesses, Product, Record, Step, Tiles, MOST_USED, PLACES};
use super::{probe, Mechanism, SOURCE};
use crate::decode::{Format, IQ4_VALUES};
use crate::dense::Weights;
use crate::dense_product::{Sizes, MOST_ROWS};
use crate::expert::{arrange_shared, Matrix};
use crate::expert_store::{Placed, Slots, SLOTS_SOURCE, STAGED, STAGE_BYTES};
use crate::metal::{now, Buffer, Command, Device, Event, Library, Pipeline, Running, Times, View, HARDWARE};
use crate::qwen4::{Experts, EXPERT_WIDTH, STREAMS, WIDTH};
use crate::routing::store::Load;
use crate::signals::{Signals, SOURCE as SIGNALS};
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
    /// The shared expert has 32 rows side by side (`SHARED_TILES`). Its matrices
    /// need `Matrices::tile_shared`. Not timed in a whole pass.
    pub tiled_shared: bool,
    /// `SHARED_LATE` of the source.
    pub shared_late: u8,
    /// The matrix units take 32 inputs at a time (`STEP`).
    pub wide: bool,
    /// The outputs of the experts are BF16 until their sum (`OUTPUT_BF16`).
    /// Passes of 1, 2, 4 and 8 rows stay within the fidelity marks with it.
    pub rounded: bool,
}

impl Form {
    /// Without any of these changes. For comparisons.
    pub const PLAIN: Self = Self { narrow: false, ahead: false, tiled_shared: false, shared_late: 0, wide: false, rounded: false };
}

impl Default for Form {
    fn default() -> Self {
        Self { narrow: true, ahead: true, wide: true, rounded: true, ..Self::PLAIN }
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
    /// The numbers of rows that have a router kernel. The passes have one for one
    /// row and one for more.
    pub sizes: Sizes,
    /// Lets a tile hold up to 16 rows in passes of more than 8, so that the shared
    /// expert is read once there. It needs the matrix units and kernels that round
    /// alike, and has no effect without them.
    pub wide_tiles: bool,
    /// Blocks that keep their routes apart. More than one serves measurements only.
    pub scratches: usize,
    /// A block whose kernels never look for a missing expert, so that the pass is
    /// lost there if the block misses one. For tests only.
    pub loses_at: Option<usize>,
    /// For checks: the probe at the start fails, as on a device that is busy.
    pub fails_probe: bool,
    /// What the route guesses for reading ahead. Nothing reads ahead yet.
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

    /// The threadgroups that share the experts of a router, for each slice. They are a
    /// power of two, because each takes as many of the 256 experts.
    fn route_groups(self, class: usize) -> usize {
        if self.spread { 1 << (SPREAD_GROUPS / self.slices(class)).ilog2() } else { ROUTE_GROUPS }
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

    /// The rows that the kernels for passes of `class` rows are compiled for.
    fn compiled(&self, class: usize) -> usize {
        if self.registers { MOST_ROWS } else { class }
    }

    /// Whether passes of this many rows have tiles of up to 16.
    fn wide(&self, device: &Device, rows: usize) -> bool {
        self.wide_tiles && rows > 8 && self.rounds_alike() && !self.registers && device.name() == HARDWARE
    }
}

impl Default for Options {
    fn default() -> Self {
        Self {
            mechanism: None, joined: true, registers: false, sizes: Sizes::default(), wide_tiles: false, scratches: 1, loses_at: None, fails_probe: false,
            guesses: Guesses::Off, conversion: Conversion::First, chaining: Chaining::Resident, sharing: Sharing::default(), one_buffer: None,
            form: Form::default(),
        }
    }
}

/// The dense matrices of a block's step, all in the order of the file:
/// `dense_product::prepare` must not get them. Only `tile_shared` may change it.
#[derive(Debug, Clone)]
pub struct Matrices {
    pub router: View,
    pub shared_router: View,
    pub shared_gate: View,
    pub shared_up: View,
    pub shared_down: View,
    /// The router of the next block, for `Guesses::Both`.
    pub next_router: Option<View>,
    /// Whether the shared expert has the order of `expert::arrange_shared`.
    pub tiled_shared: bool,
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
            tiled_shared: false,
        })
    }

    /// Rewrites the shared expert where it lies, in the order of `Form::tiled_shared`.
    ///
    /// # Safety
    /// No command, no other thread and no other `Matrices` uses it.
    pub unsafe fn tile_shared(&mut self) -> io::Result<()> {
        if self.tiled_shared {
            return Ok(());
        }
        let (inner, width) = (EXPERT_WIDTH as usize, WIDTH as usize);
        for (view, inputs, rows) in [(&self.shared_gate, width, inner), (&self.shared_up, width, inner), (&self.shared_down, inner, width)] {
            // SAFETY: the caller leaves the matrix to this call.
            let bytes = unsafe { view.bytes_mut() };
            let tiled = arrange_shared(Matrix { format: Format::Q8_0, inputs, rows }, bytes)?;
            bytes.copy_from_slice(&tiled);
        }
        self.tiled_shared = true;
        Ok(())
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
    /// The mix that writes `input` runs beside the route: its counts, and what they
    /// reach with it. For 3 or 4 rows and kernels that wait. The caller asks
    /// `Signals::lost` once the pass has ended.
    pub beside: Option<(&'a Signals, u32)>,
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
    /// The blocks whose steps are encoded, with their tickets.
    steps: Vec<(usize, u32)>,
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

    /// Commits the last command.
    pub fn commit(self) -> Committed {
        let Self { command, mut running, pass, mechanism, steps, reads, waits, served } = self;
        running.push(command.commit());
        Committed { running, pass, mechanism, steps, reads, waits, served }
    }
}

/// A chain that the device has. With `Mechanism::Spin` it needs `ExpertStep::finish_when`
/// to go on.
pub struct Committed {
    running: Vec<Running>,
    pass: Pass,
    mechanism: Mechanism,
    steps: Vec<(usize, u32)>,
    reads: usize,
    waits: usize,
    served: Option<Vec<(f64, f64)>>,
}

impl Committed {
    pub fn last(&self) -> &Running {
        self.running.last().expect("the last command is there")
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

struct Kernels {
    route: Vec<Pipeline>,
    /// The route of 3 or 4 rows that starts beside the mix. Only kernels that wait have it.
    early_route: Option<Pipeline>,
    /// For one row, for two, for more, and for passes with tiles of 16.
    passes: Vec<Passes>,
    /// For one or two rows, for more, and for passes with tiles of 16.
    chained: Vec<Chained>,
    /// The kernels of their own when the step is not joined.
    apart: Option<(Vec<Pipeline>, Pipeline)>,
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
}

impl At<'_> {
    /// `Pass` of the source.
    fn constants(&self, tiles: Tiles) -> [u32; 8] {
        [self.ticket, self.rows as u32, (self.block * EXPERTS) as u32, self.polls, tiles as u32, self.matrices.next_router.is_some().into(), (self.operands.output == Output::Row).into(), self.operands.beside.map_or(0, |(_, wanted)| wanted)]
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
    sizes: Sizes,
    /// The threadgroups for a slice of the router, for each size of a pass.
    route_groups: Vec<usize>,
    wide_tiles: bool,
    one_buffer: Option<View>,
    form: Form,
}

/// `chained` gives the library of the chained kernels, which serve one and two
/// rows if compiled for two, and otherwise any larger number that has tiles of the
/// same size. `early` gives the one whose route awaits its rows.
fn compile(device: &Device, system: bool, options: &Options, rows: usize, chained: bool, wide: bool, early: bool) -> io::Result<Library> {
    // Other chips lack the matrix units, and registers then do every product.
    let known = device.name() == HARDWARE;
    let units = known && !options.registers;
    // The arithmetic of the chained kernels, whichever way a block takes.
    let alike = chained || options.rounds_alike();
    let form = options.form;
    let macros = [
        ("NARROW", (form.narrow && alike).into()),
        ("AHEAD", form.ahead.into()),
        ("SHARED_TILES", form.tiled_shared.into()),
        ("SHARED_LATE", form.shared_late.into()),
        ("STEP", if form.wide && alike { 32 } else { 16 }),
        ("OUTPUT_BF16", form.rounded.into()),
        ("ROWS", rows as i64),
        ("SYSTEM", system.into()),
        ("JOINED", options.joined.into()),
        ("LATER", (options.conversion == Conversion::Later).into()),
        ("FORMS", options.chaining as i64),
        ("GUESSES", options.guesses as i64),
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
        ("WIDE", wide.into()),
        ("MATRIX_FROM", if units { 3 } else { 9 }),
        ("ONE_FORM", options.registers.into()),
        ("NIBBLE_FROM", if alike { 0 } else if !units { 9 } else if rows == 1 { 2 } else { 1 }),
    ];
    let signals = if early { SIGNALS } else { "" };
    let source = format!("{signals}{SLOTS_SOURCE}{PASS_SOURCE}{SOURCE}");
    if known {
        device.library(&source, &macros)
    } else {
        // In fast math an Apple M1 rounds the chained passes and the two apart, so
        // the bits of a row would tell whether its experts were in the store.
        device.safe_library(&format!("#pragma METAL fp contract(off)\n{source}"), &macros)
    }
}

impl Kernels {
    /// Also gives the library for the probe.
    fn new(device: &Device, system: bool, options: &Options) -> io::Result<(Self, Library)> {
        // One form for passes of every size, which then have the same bits.
        let size = |rows| options.compiled(rows);
        let wide = options.wide(device, MOST_ROWS);
        let (libraries, chained, early) = std::thread::scope(|scope| {
            let forms: &[(usize, bool)] = match options.chaining {
                Chaining::Never => &[],
                _ if wide => &[(2, false), (MOST_ROWS, false), (MOST_ROWS, true)],
                _ => &[(2, false), (MOST_ROWS, false)],
            };
            let start = |rows, chained, wide| scope.spawn(move || compile(device, system, options, size(rows), chained, wide, false));
            let early = (system && options.joined).then(|| scope.spawn(move || compile(device, system, options, size(4), false, false, true)));
            let chained: Vec<_> = forms.iter().map(|&(rows, wide)| start(rows, true, wide)).collect();
            let libraries: Vec<_> = options.sizes.all().iter().map(|&rows| start(rows, false, options.wide(device, rows))).collect();
            let [libraries, chained] = [libraries, chained].map(|all| {
                all.into_iter().map(|one| one.join().expect("compilation does not panic")).collect::<io::Result<Vec<_>>>()
            });
            io::Result::Ok((libraries?, chained?, early.map(|one| one.join().expect("compilation does not panic"))))
        })?;
        let chained = chained.iter().map(|library| io::Result::Ok(Chained {
            resident: library.pipeline("lwie_expert_step_resident", CHAINED_THREADS)?,
            missing: library.pipeline("lwie_expert_step_missing", CHAINED_THREADS)?,
        })).collect::<io::Result<_>>()?;
        let route = libraries.iter().map(|library| library.pipeline("lwie_expert_route", THREADS)).collect::<io::Result<_>>()?;
        let early_route = early.map(|library| library?.pipeline("lwie_expert_route", THREADS)).transpose()?;
        let threads = if options.rounds_alike() { CHAINED_THREADS } else { THREADS };
        let passes = |library: &Library| io::Result::Ok(Passes {
            gate_up: library.pipeline("lwie_expert_step_in", threads)?,
            down: library.pipeline("lwie_expert_step_out", threads)?,
        });
        let apart = if options.joined {
            None
        } else {
            let choose = libraries.iter().map(|library| library.pipeline("lwie_expert_choose", THREADS)).collect::<io::Result<_>>()?;
            Some((choose, libraries[0].pipeline("lwie_expert_sum", THREADS)?))
        };
        let own = libraries[..3].iter().chain(libraries.last().filter(|_| wide));
        let kernels = Self { route, early_route, passes: own.map(passes).collect::<io::Result<_>>()?, chained, apart };
        Ok((kernels, libraries.into_iter().next().expect("one row has a kernel")))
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
            sizes: options.sizes,
            route_groups: options.sizes.all().iter().map(|&class| options.sharing.route_groups(options.compiled(class))).collect(),
            wide_tiles: options.wide(device, MOST_ROWS),
            one_buffer: options.one_buffer.clone(),
            form: options.form,
            scratches: (0..options.scratches.max(1)).map(|_| Scratch::new(device)).collect::<io::Result<_>>()?,
            pairs: device.buffer_of(&pairs())?,
            records: device.buffer(BLOCKS * RECORD_STRIDE)?,
            arrivals: device.buffer(MOST_USED * Arrival::WORDS * 4)?,
            guessed: device.buffer(BLOCKS * GUESS_STRIDE)?,
            guesses: options.guesses,
            loses_at: options.loses_at,
            freed: device.buffer(MOST_USED * 4)?,
            routed: device.event()?,
            ticket: 0,
            unfinished: false,
            device: device.clone(),
        })
    }

    /// Whether the route of a pass that waits in its kernels can start beside the mix.
    pub fn early_route(&self, rows: usize) -> bool {
        self.kernels.early_route.is_some() && matches!(rows, 3 | 4)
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
        let class = self.sizes.all().iter().position(|&size| size >= at.rows).expect("the last size is the most rows");
        let table = store.table().part(at.block * EXPERTS * 4, EXPERTS * 4).expect("the table has every block");
        let constants = at.constants(Tiles::All);
        let groups = self.sharing.slices(at.rows) * self.route_groups[class];
        let (rounded, scores, step) = (scratch.rounded.whole(), scratch.scores.whole(), scratch.step.whole());
        let (record, guessed) = (self.record(at.block), self.guessed(at.block));
        let mut views = vec![
            &at.matrices.router, &at.matrices.shared_router, at.operands.input, &table, &rounded, &scores, &step, &record,
        ];
        if self.guesses != Guesses::Off {
            // The last block has no next one, and the kernel then reads none.
            views.extend([&guessed, at.matrices.next_router.as_ref().unwrap_or(&at.matrices.router)]);
        }
        let Some((signals, _)) = at.operands.beside else {
            command.dispatch(&self.kernels.route[class], &views, &constants, groups);
            return self.encode_choice(command, class, &views, &constants);
        };
        assert!(matches!(at.rows, 3 | 4), "Only a route of 3 or 4 rows starts beside the mix, and this one has {}", at.rows);
        let counts = signals.view();
        views.push(&counts);
        command.dispatch(self.kernels.early_route.as_ref().expect("kernels that wait have it"), &views, &constants, groups);
    }

    /// The choice of the experts, if the route does not make it.
    fn encode_choice(&self, command: &mut Command, class: usize, views: &[&View], constants: &[u32]) {
        if let Some((choose, _)) = &self.kernels.apart {
            command.barrier();
            command.dispatch(&choose[class], views, constants, 1);
        }
    }

    fn encode_products(&self, command: &mut Command, store: &Slots, at: At<'_>, tiles: Tiles) {
        let scratch = self.scratch(at.scratch);
        // The route has made tiles of 16 rows where the last kernels expect them.
        let wide = self.wide_tiles && at.rows > 8;
        let passes = &self.kernels.passes[if wide { 3 } else { at.rows.min(3) - 1 }];
        let constants = at.constants(tiles);
        let step = scratch.step.whole();
        let experts = &self.one_buffer.clone().unwrap_or_else(|| store.chunks());
        let groups = |tiles, product| step.part(Step::groups(tiles, product), 12).expect("the step has every size");
        if let Some(chained) = self.kernels.chained.get(if wide { 2 } else { usize::from(at.rows > 2) }) {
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
        let Some((_, sum)) = &self.kernels.apart else { return };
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
            own.into_iter().chain(&matrices.next_router).all(|matrix| matrix.arranged() != Some(true)),
            "The expert step reads the matrices of block {block} in the order of the file",
        );
        assert_eq!(matrices.tiled_shared, self.form.tiled_shared, "The shared expert of block {block} has another order");
        self.ticket += 1;
        let ticket = self.ticket;
        chain.steps.push((block, ticket));
        // After a host step the expert is there, so only a kernel that waits can lose it.
        assert!(operands.beside.is_none() || chain.mechanism == Mechanism::Spin && self.early_route(rows), "This route waits for the whole mix");
        let loses = chain.mechanism == Mechanism::Spin && self.loses_at == Some(block);
        let at = At { block, scratch: block, polls: if loses { 0 } else { POLLS }, ticket, rows, matrices, operands };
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
        assert_eq!(matrices.tiled_shared, self.form.tiled_shared, "The shared expert of block {block} has another order");
        let at = At { block, scratch: block, polls: POLLS, ticket: 0, rows: chain.pass.rows, matrices, operands };
        self.encode_products(&mut chain.command, store, at, Tiles::All);
        self.encode_sum(&mut chain.command, at);
    }

    /// The route of a block over whatever `operands` hold. It goes to `scratch`, so
    /// that `encode_again` still finds the one of the earlier chain. For measurements.
    pub fn encode_route_again(
        &self, chain: &mut Chain, store: &Slots, block: usize, scratch: usize, matrices: &Matrices, operands: Operands<'_>,
    ) {
        let at = At { block, scratch, polls: POLLS, ticket: 0, rows: chain.pass.rows, matrices, operands };
        self.encode_route(&mut chain.command, store, at);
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
        // SAFETY: the caller's promise.
        unsafe { self.finish_when(chain.commit(), store, || false, |_| false) }.map(|(finished, _)| finished)
    }

    /// As `finish`, for a chain that is committed. `done` tells that the device has
    /// run every kernel of the pass, or false if it never will. If it does, this
    /// returns without waiting for the commands and gives them back. Their times
    /// are then missing, and they have to end before the next chain begins.
    ///
    /// Once `lost` holds, the device computes for nothing. It gets no more experts,
    /// and the store does not count the ones that it asks for. The chain then ends
    /// like one that has stalled.
    ///
    /// # Safety
    /// As for `encode`.
    pub unsafe fn finish_when(
        &mut self, chain: Committed, store: &mut Slots, lost: impl Fn() -> bool, done: impl FnOnce(&Running) -> bool,
    ) -> io::Result<(Finished, Vec<Running>)> {
        let Committed { running, pass, mechanism, steps, mut reads, mut waits, mut served } = chain;
        let last = running.last().expect("the last command is there");
        let mut pending = None;
        let mut stalled = false;
        let mut outcome = Ok(());
        if mechanism == Mechanism::Spin {
            let mut steps = steps.into_iter().peekable();
            while let Some((block, ticket)) = steps.next() {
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
                if lost() {
                    // Kernels that miss nothing go on to the next route.
                    stalled = record.missing > 0;
                    self.refuse(&record, ticket);
                    if stalled { break } else { continue }
                }
                reads += record.missing;
                waits += usize::from(record.missing > 0);
                let began = (record.missing > 0 && served.is_some()).then(now);
                // SAFETY: the caller's promise. The device waits for this load.
                outcome = unsafe { self.serve(store, &Turn { running: last, ticket, next: steps.peek().copied() }, Self::load(pass, block, &record), &record, &mut pending) };
                if outcome.is_err() {
                    break;
                }
                if let (Some(served), Some(began)) = (&mut served, began) {
                    served.push((began, now()));
                }
            }
            // The pass is lost. Blocks with a scratch of their own do not see that, and
            // would look for their experts until they give up. A slow device ends a
            // command that takes so long.
            for (block, ticket) in steps {
                let record = self.record(block);
                let Some(record) = until(last, || Record::read(record.words(), ticket)) else { break };
                self.refuse(&record, ticket);
            }
        }
        // Every command ends, because a kernel that waits gives up at last.
        let (left, times) = if outcome.is_ok() && !stalled && done(last) {
            (running, Ok(Vec::new()))
        } else {
            let times: Vec<_> = running.into_iter().map(Running::wait).collect();
            (Vec::new(), times.into_iter().collect::<io::Result<_>>())
        };
        // SAFETY: as above, and no kernel of the pass runs.
        unsafe {
            if let Some(lost) = self.settle(store, pending) {
                store.withdraw(&lost.experts());
                stalled = true;
            }
        }
        // An error of the device explains one of the wait.
        let times = times?;
        outcome?;
        // SAFETY: every kernel of the pass has run.
        let gave_up = |scratch: &Scratch| unsafe { scratch.step.whole().read::<u32>(Step::STALLED / 4, 1) }[0] != 0;
        if !stalled && self.scratches.iter().any(gave_up) {
            return Err(io::Error::other("A kernel of the expert step did not find an expert that the host had read"));
        }
        // Before a command has ended, the host may still see an old count.
        // SAFETY: no command runs.
        let unadded = |scratch: &Scratch| unsafe { scratch.step.whole().read::<u32>(Step::COUNTS.start / 4, Step::COUNTS.len() / 4) }.iter().any(|&count| count != 0);
        if !stalled && left.is_empty() && self.scratches.iter().any(unadded) {
            return Err(io::Error::other("The expert step did not add every row"));
        }
        self.unfinished = stalled;
        Ok((Finished { times, reads, waits, served: served.unwrap_or_default(), stalled }, left))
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
        // SAFETY: the caller's promise. The table already has what this writes.
        unsafe { store.name(&Pending { ticket, reads: done }.experts()) };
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
            let arrivals: Vec<_> = part.iter().enumerate().map(|(index, one)| {
                let arrival = Arrival {
                    key: one.key,
                    slot: one.slot,
                    evicted: change.evicted.get(first + index).copied(),
                    staged: Some((index * STAGE_BYTES, store.place(one.key))),
                };
                (self.arrival(first + index), arrival)
            }).collect();
            let arrived = Box::new(move |index: usize| {
                let (view, arrival) = &arrivals[index];
                arrival.write(view.words(), ticket);
            });
            // SAFETY: the rooms are free, and the kernels wait for `arrived`.
            if let Err(error) = unsafe { store.read_staged_each(part, arrived) } {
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
        if self.guesses == Guesses::Off {
            return Vec::new();
        }
        let view = self.guessed(block);
        view.words().chunks(Guess::WORDS).take(rows).map(|words| Guess::read(words, next && self.guesses == Guesses::Both)).collect()
    }
}

fn disagree(block: usize, host: usize, device: usize) -> io::Error {
    io::Error::other(format!("Block {block} misses {device} experts on the device and {host} in the account of the store"))
}
