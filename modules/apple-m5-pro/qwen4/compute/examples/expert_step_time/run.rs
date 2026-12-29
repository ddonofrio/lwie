use lwie_qwen4_metal::dense::{Layout, Weights};
use lwie_qwen4_metal::dense_product::{prepare, Rows};
use lwie_qwen4_metal::expert_step::{
    Chaining, Conversion, ExpertStep, Finished, Matrices, Mechanism, Operands, Options, Output,
    Pass, Sharing,
};
use lwie_qwen4_metal::expert_store::{ExpertFiles, KeepAwake, Reading, Recent, Slots};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::{self, Directory, Tensor};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::{energy, footprint, Device, View};
use lwie_qwen4_metal::qwen4::{self, ModelLayout, STREAMS, WIDTH};
use lwie_qwen4_metal::routing::store::Replay;
use lwie_qwen4_metal::routing::{read, Session, BLOCKS, EXPERTS, USED};
use lwie_qwen4_metal::stream_mix::{MixWeights, Norm, Scratch, StreamMixes};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};

const ROW: usize = WIDTH as usize;
const NOT_SHARED: &str = "spin, no rows shared";
/// The step whose passes read one buffer.
const ONE_BUFFER: usize = 3;
/// Commands before the timed ones of a visit, and those.
const VISIT: (usize, usize) = (1, 3);

struct Arguments {
    paths: Vec<String>,
    options: HashMap<String, Vec<usize>>,
}

impl Arguments {
    fn parse() -> Result<Self, Box<dyn Error>> {
        const KNOWN: [&str; 10] = [
            "--keep",
            "--prompts",
            "--rows",
            "--rounds",
            "--resident-slots",
            "--arms",
            "--slots",
            "--miss-rows",
            "--miss-arms",
            "--tokens",
        ];
        let (mut paths, mut options, mut arguments) =
            (Vec::new(), HashMap::new(), std::env::args().skip(1));
        while let Some(argument) = arguments.next() {
            if !argument.starts_with("--") {
                paths.push(argument);
                continue;
            }
            if !KNOWN.contains(&argument.as_str()) {
                return Err(
                    format!("Unknown option {argument}. Options: {}", KNOWN.join(", ")).into(),
                );
            }
            let value = arguments
                .next()
                .ok_or_else(|| format!("{argument} needs a value"))?;
            options.insert(
                argument,
                value.split(',').map(str::parse).collect::<Result<_, _>>()?,
            );
        }
        if paths.len() < 2 {
            return Err(
                "Pass the first file of the model and at least one folder of recorded routes"
                    .into(),
            );
        }
        Ok(Self { paths, options })
    }

    fn get(&self, name: &str, default: &[usize]) -> Vec<usize> {
        self.options.get(name).cloned().unwrap_or(default.to_vec())
    }
}

/// How an arm runs a pass.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Whole,
    /// With the next mix after each block, which norms so. It adds a plain output first.
    Mixed(Norm, Output),
    /// Without the route, which the arm before has left.
    PassesAlone,
}

/// The time of a pass from its first command to its last one, and in it the time
/// without a command on the device. Both in ms.
#[derive(Clone, Copy)]
struct Span {
    whole: f64,
    idle: f64,
}

impl Span {
    fn of(finished: &Finished) -> Self {
        let mut times = finished.times.clone();
        times.sort_by(|a, b| a.start.total_cmp(&b.start));
        let (first, mut end, mut idle) = (times[0].start, times[0].end, 0.0);
        for time in &times[1..] {
            idle += (time.start - end).max(0.0);
            end = end.max(time.end);
        }
        Self {
            whole: (end - first) * 1000.0,
            idle: idle * 1000.0,
        }
    }
}

struct Bench<'a> {
    device: &'a Device,
    matrices: Vec<Matrices>,
    stream_weights: View,
    streams: View,
    /// Where a step with `Output::Row` writes.
    row: View,
    /// The mix after the experts of each block, and its kernels for each norm.
    mixes: Vec<MixWeights>,
    kernels: Vec<(Norm, StreamMixes)>,
    scratch: Scratch,
    /// Where the mixes write. The next step does not read it.
    mixed: View,
}

impl<'a> Bench<'a> {
    /// The shared experts of the model, and routers that score expert `e` with
    /// value `e` of a row. Every block has its own, so the reads are real.
    fn new(device: &'a Device, directory: &Directory, model: &ModelLayout<'_>) -> io::Result<Self> {
        let files = ModelFiles::open(directory)?;
        let view = |tensor: &Tensor| {
            let mut bytes = vec![0_u8; tensor.bytes as usize];
            files.read(tensor, 0, &mut bytes)?;
            Ok::<View, io::Error>(device.buffer_of(&bytes)?.whole())
        };
        let mut router = vec![0.0_f32; EXPERTS * ROW];
        (0..EXPERTS).for_each(|expert| router[expert * ROW + expert] = 1.0);
        let matrices = model
            .trunk
            .layers
            .iter()
            .map(|layer| {
                let own = &layer.experts;
                Ok(Matrices {
                    router: device.buffer_of(&router)?.whole(),
                    shared_router: device.buffer_of(&vec![0.0_f32; ROW])?.whole(),
                    shared_gate: view(own.shared_gate)?,
                    shared_up: view(own.shared_up)?,
                    shared_down: view(own.shared_down)?,
                    next_router: None,
                })
            })
            .collect::<io::Result<_>>()?;
        // The first mix stands in for the one of the output.
        let next: Vec<_> = model
            .trunk
            .layers
            .iter()
            .cycle()
            .skip(1)
            .take(BLOCKS)
            .map(|layer| &layer.mixer_mix)
            .collect();
        let weights = Weights::load(device, &files, &Layout::new(&model.trunk))?;
        // SAFETY: nothing else uses the weights yet.
        unsafe {
            prepare(
                &weights,
                &next
                    .iter()
                    .flat_map(|mix| [mix.down, mix.up])
                    .collect::<Vec<_>>(),
            )?
        };
        let kernels = [Norm::Once, Norm::Given, Norm::Before]
            .map(|norm| {
                StreamMixes::with(device, |half, norm, rows| half.choice(norm, rows), |_| norm)
                    .map(|kernels| (norm, kernels))
            })
            .into_iter()
            .collect::<io::Result<_>>()?;
        Ok(Self {
            device,
            matrices,
            stream_weights: device.buffer_of(&[1e-3_f32; 64])?.whole(),
            streams: device.buffer(16 * STREAMS as usize * ROW * 4)?.whole(),
            row: device.buffer(16 * ROW * 4)?.whole(),
            mixes: next
                .iter()
                .map(|mix| MixWeights::new(&weights, mix))
                .collect::<io::Result<_>>()?,
            kernels,
            scratch: Scratch::new(device)?,
            mixed: device.buffer(16 * ROW * 4)?.whole(),
        })
    }

    /// The rows of a pass that takes the routes of `rows` tokens from `token` on.
    fn inputs(&self, session: &Session, token: usize, rows: usize) -> io::Result<Vec<View>> {
        (0..BLOCKS)
            .map(|block| {
                let mut values: Vec<f32> = (0..rows * ROW)
                    .map(|at| ((at * 7919 + block) % 257) as f32 / 128.0 - 1.0)
                    .collect();
                for (row, values) in values.as_chunks_mut::<ROW>().0.iter_mut().enumerate() {
                    values[..EXPERTS].fill(-4.0);
                    for (place, &expert) in session.chosen(token + row, block).iter().enumerate() {
                        values[usize::from(expert)] = 4.0 - place as f32 / 4.0;
                    }
                }
                Ok(self.device.buffer_of(&values)?.whole())
            })
            .collect()
    }

    fn pass(
        &self,
        step: &mut ExpertStep,
        store: &mut Slots,
        inputs: &[View],
        pass: Pass,
        way: Way,
    ) -> Result<Finished, Box<dyn Error>> {
        // SAFETY: every chain ends in this call, and nothing else uses the store.
        let finished = unsafe {
            let mut chain = step.begin(pass, step.mechanism())?;
            for (block, input) in inputs.iter().enumerate() {
                let output = if let Way::Mixed(_, output) = way {
                    output
                } else {
                    Output::Streams
                };
                let plain = output == Output::Row;
                let streams = if plain { &self.row } else { &self.streams };
                let operands = Operands {
                    input,
                    stream_weights: &self.stream_weights,
                    streams,
                    output,
                };
                match way {
                    Way::Whole | Way::Mixed(..) => {
                        step.encode(&mut chain, store, block, &self.matrices[block], operands)?
                    }
                    Way::PassesAlone => {
                        step.encode_again(&mut chain, store, block, &self.matrices[block], operands)
                    }
                }
                chain.command().barrier();
                if let Way::Mixed(norm, _) = way {
                    let (_, kernels) = self
                        .kernels
                        .iter()
                        .find(|(own, _)| *own == norm)
                        .expect("every norm has kernels");
                    let (command, mix) = (chain.command(), &self.mixes[block]);
                    kernels.encode_down(
                        command,
                        mix,
                        &self.streams,
                        plain.then_some(&self.row),
                        &self.scratch,
                        pass.rows,
                    );
                    command.barrier();
                    kernels.encode_up(
                        command,
                        mix,
                        &self.streams,
                        &self.scratch,
                        Rows {
                            view: &self.mixed,
                            stride: ROW,
                        },
                        pass.rows,
                    );
                    chain.command().barrier();
                }
            }
            step.finish(chain, store)?
        };
        if finished.stalled {
            return Err("An expert came too late".into());
        }
        Ok(finished)
    }
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

fn median(values: Vec<f64>) -> f64 {
    let values = sorted(values);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

struct Setup<'a> {
    directory: &'a Directory,
    model: &'a ModelLayout<'a>,
    device: &'a Device,
}

impl Setup<'_> {
    fn store(&self, slots: usize) -> io::Result<Slots> {
        let files = ExpertFiles::open(self.directory, &self.model.trunk, Reading::default())?;
        let mut store = Slots::new(self.device, files, slots, Box::new(Recent::new(slots)))?;
        store.fill(&[])?;
        Ok(store)
    }
}

/// Copies the experts of a pass into the same slots of one buffer.
fn copy_used(
    store: &Slots,
    session: &Session,
    pass: Pass,
    one_buffer: &View,
) -> Result<(), Box<dyn Error>> {
    // SAFETY: every command has ended.
    let table = unsafe { store.table().read::<u32>(0, BLOCKS * EXPERTS) };
    let mut keys: Vec<_> = (pass.token..pass.token + pass.rows)
        .flat_map(|token| {
            (0..BLOCKS).flat_map(move |block| {
                session
                    .chosen(token, block)
                    .iter()
                    .map(move |&expert| block * EXPERTS + usize::from(expert))
            })
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();
    for key in keys {
        let slot = table[key];
        let bytes = EXPERT_BYTES as usize;
        let to = one_buffer.part(slot as usize * bytes, bytes)?;
        // SAFETY: as above, and the spans are in different buffers.
        unsafe { to.bytes_mut().copy_from_slice(store.slot(slot).bytes_mut()) };
    }
    Ok(())
}

/// Every arm of a round runs the same pass, whose experts are all in the store.
fn resident(
    setup: &Setup<'_>,
    bench: &Bench<'_>,
    session: &Session,
    all_rows: &[usize],
    rounds: usize,
    slots: usize,
    chosen: &[usize],
) -> Result<(), Box<dyn Error>> {
    let mut store = setup.store(slots)?;
    let one_buffer = setup.device.buffer(slots * EXPERT_BYTES as usize)?.whole();
    let options = |mechanism| Options {
        mechanism: Some(mechanism),
        scratches: BLOCKS,
        ..Options::default()
    };
    let shared = |each_row, packed, sliced| Options {
        sharing: Sharing {
            each_row,
            sliced,
            packed,
            spread: false,
        },
        ..options(Mechanism::Spin)
    };
    let forms = [
        options(Mechanism::Spin),
        Options {
            joined: false,
            ..options(Mechanism::Spin)
        },
        options(Mechanism::HostStep),
        Options {
            one_buffer: Some(one_buffer.clone()),
            ..options(Mechanism::Spin)
        },
        Options {
            chaining: Chaining::Never,
            ..options(Mechanism::Spin)
        },
        Options {
            chaining: Chaining::Always,
            ..options(Mechanism::Spin)
        },
        Options {
            scratches: 1,
            ..options(Mechanism::Spin)
        },
        shared(false, false, false),
        shared(true, false, false),
        shared(false, true, false),
        shared(false, false, true),
        shared(true, true, false),
        Options {
            sharing: Sharing {
                spread: false,
                ..Sharing::default()
            },
            ..options(Mechanism::Spin)
        },
    ];
    let arms = [
        ("spin", 0, Way::Whole),
        ("the passes alone", 0, Way::PassesAlone),
        ("spin, choice and sum apart", 1, Way::Whole),
        ("host step", 2, Way::Whole),
        ("spin again", 0, Way::Whole),
        (
            "the passes alone over one buffer",
            ONE_BUFFER,
            Way::PassesAlone,
        ),
        ("the passes alone again", 0, Way::PassesAlone),
        ("spin, two passes", 4, Way::Whole),
        ("the two passes alone", 4, Way::PassesAlone),
        ("spin, always chained", 5, Way::Whole),
        ("spin, one scratch", 6, Way::Whole),
        (NOT_SHARED, 7, Way::Whole),
        ("spin, only each row added alone", 8, Way::Whole),
        (
            "spin, only lanes added for four rows at once",
            9,
            Way::Whole,
        ),
        (
            "spin, only the router in slices of four rows",
            10,
            Way::Whole,
        ),
        ("spin, no slices", 11, Way::Whole),
        ("with the mix", 0, Way::Mixed(Norm::Once, Output::Streams)),
        (
            "with the mix, no rows shared",
            7,
            Way::Mixed(Norm::Once, Output::Streams),
        ),
        (
            "with the mix, normed before",
            0,
            Way::Mixed(Norm::Before, Output::Streams),
        ),
        (
            "with the mix, normed before with a plain row",
            0,
            Way::Mixed(Norm::Before, Output::Row),
        ),
        (
            "with the mix, normed before with a plain row, no rows shared",
            7,
            Way::Mixed(Norm::Before, Output::Row),
        ),
        (
            "with the mix, scales before with a plain row",
            0,
            Way::Mixed(Norm::Given, Output::Row),
        ),
        (
            "with the mix again",
            0,
            Way::Mixed(Norm::Once, Output::Streams),
        ),
        ("spin, router in 16 threadgroups a slice", 12, Way::Whole),
    ];
    if chosen.iter().any(|&arm| arm >= arms.len()) {
        return Err("There is no such arm".into());
    }
    let chosen: Vec<_> = if chosen.is_empty() {
        (0..arms.len()).collect()
    } else {
        chosen.to_vec()
    };
    // The first one also brings the experts.
    let mut steps = forms
        .iter()
        .enumerate()
        .map(|(index, options)| {
            let used = index == 0 || chosen.iter().any(|&arm| arms[arm].1 == index);
            let start = Instant::now();
            let step = used
                .then(|| ExpertStep::new(setup.device, options))
                .transpose()?;
            if used {
                println!(
                    "Form {index} made in {:.0} ms",
                    start.elapsed().as_secs_f64() * 1000.0
                );
            }
            Ok(step)
        })
        .collect::<io::Result<Vec<_>>>()?;
    println!("\n## Every expert in memory\n\nMilliseconds of 40 blocks: medians of {rounds} rounds, and the least and most of the paired difference.\n");
    println!("| Rows | Arm | Time | Without work | Against the first | Least | Most |\n| ---: | --- | ---: | ---: | ---: | ---: | ---: |");
    for &rows in all_rows {
        let mut spans: Vec<Vec<Span>> = arms.iter().map(|_| Vec::new()).collect();
        let mut used = Vec::new();
        for round in 0..rounds {
            let room = session.tokens.len() - session.prompt - rows;
            let pass = Pass {
                rows,
                session: 0,
                token: session.prompt + round * 37 % room,
            };
            let inputs = bench.inputs(session, pass.token, rows)?;
            used.extend((0..BLOCKS).map(|block| {
                (pass.token..pass.token + rows)
                    .flat_map(|token| session.chosen(token, block))
                    .collect::<HashSet<_>>()
                    .len() as f64
            }));
            // The first pass brings the experts. The second one leaves the routes for
            // `PassesAlone`, where no expert is missing any more.
            for (index, step) in steps
                .iter_mut()
                .enumerate()
                .filter_map(|(index, step)| Some((index, step.as_mut()?)))
            {
                if index == ONE_BUFFER {
                    copy_used(&store, session, pass, &one_buffer)?;
                }
                for _ in 0..2 {
                    bench.pass(step, &mut store, &inputs, pass, Way::Whole)?;
                }
            }
            let mut order = chosen.clone();
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                let (_, step, way) = arms[arm];
                let mut seen = Vec::new();
                for index in 0..VISIT.0 + VISIT.1 {
                    let finished = bench.pass(
                        steps[step].as_mut().expect("it has an arm"),
                        &mut store,
                        &inputs,
                        pass,
                        way,
                    )?;
                    if finished.reads != 0 {
                        return Err("A pass of the resident case missed an expert".into());
                    }
                    if index >= VISIT.0 {
                        seen.push(Span::of(&finished));
                    }
                }
                let part = |value: fn(&Span) -> f64| median(seen.iter().map(value).collect());
                spans[arm].push(Span {
                    whole: part(|span| span.whole),
                    idle: part(|span| span.idle),
                });
            }
        }
        println!(
            "| {rows} | *{:.1} routed experts in a block* | | | | | |",
            mean(used.into_iter())
        );
        for &arm in &chosen {
            let ((name, ..), own) = (arms[arm], &spans[arm]);
            let paired = sorted(
                own.iter()
                    .zip(&spans[chosen[0]])
                    .map(|(a, b)| a.whole - b.whole)
                    .collect(),
            );
            println!(
                "| {rows} | {name} | {:.3} | {:.3} | {:+.3} | {:+.3} | {:+.3} |",
                median(own.iter().map(|span| span.whole).collect()),
                median(own.iter().map(|span| span.idle).collect()),
                median(paired.clone()),
                paired[0],
                paired[paired.len() - 1]
            );
        }
    }
    Ok(())
}

/// What the arms with misses run.
struct Misses {
    /// The places of the arms, or none for all.
    arms: Vec<usize>,
    rows: Vec<usize>,
    tokens: usize,
    /// Every arm runs with one page read each so many microseconds, or none with 0.
    keeps: Vec<usize>,
}

/// Each arm starts from the same store and runs the same passes of the last sequence.
fn missing(
    setup: &Setup<'_>,
    bench: &Bench<'_>,
    sessions: &[Session],
    slots: usize,
    misses: &Misses,
) -> Result<(), Box<dyn Error>> {
    let (last, session) = (
        sessions.len() - 1,
        sessions.last().expect("there is a sequence"),
    );
    let arms = [
        (
            "spin",
            Mechanism::Spin,
            Conversion::First,
            Chaining::Resident,
        ),
        (
            "spin, converts later",
            Mechanism::Spin,
            Conversion::Later,
            Chaining::Resident,
        ),
        (
            "spin, two passes",
            Mechanism::Spin,
            Conversion::First,
            Chaining::Never,
        ),
        (
            "host step",
            Mechanism::HostStep,
            Conversion::First,
            Chaining::Resident,
        ),
        (
            "spin, always chained",
            Mechanism::Spin,
            Conversion::First,
            Chaining::Always,
        ),
        (
            "spin, always chained, converts later",
            Mechanism::Spin,
            Conversion::Later,
            Chaining::Always,
        ),
        (
            NOT_SHARED,
            Mechanism::Spin,
            Conversion::First,
            Chaining::Resident,
        ),
    ];
    let places = if misses.arms.is_empty() {
        (0..arms.len()).collect()
    } else {
        misses.arms.clone()
    };
    let chosen: Vec<_> = places
        .iter()
        .flat_map(|&place| misses.keeps.iter().map(move |&keep| (place, keep)))
        .collect();
    for &rows in &misses.rows {
        let replay = Replay::new(sessions, last, rows, 2048);
        // The time of every pass, for each arm the sum of its two visits, and its reads.
        let (mut wholes, mut missed) = (vec![Vec::new(); chosen.len()], Vec::new());
        for at in (0..chosen.len()).chain((0..chosen.len()).rev()) {
            let (turn, keep) = chosen[at];
            let (name, mechanism, conversion, chaining) =
                *arms.get(turn).ok_or("There is no such arm")?;
            let sharing = if name == NOT_SHARED {
                Sharing::NONE
            } else {
                Sharing::default()
            };
            let options = Options {
                mechanism: Some(mechanism),
                conversion,
                chaining,
                sharing,
                ..Options::default()
            };
            let mut step = ExpertStep::new(setup.device, &options)?;
            let mut store = setup.store(slots)?;
            for load in replay.loads.iter().filter(|load| !load.counted) {
                // SAFETY: no command uses the store.
                unsafe { store.serve(load, &replay.uses[load.uses.clone()])? };
            }
            let before = store.counters().read_time;
            let awake = (keep > 0)
                .then(|| store.keep_awake(Duration::from_micros(keep as u64)))
                .transpose()?;
            let held = awake.as_ref().map(KeepAwake::hold);
            let joules = energy()?;
            missed.clear();
            let (mut spans, mut reads, mut waits) = (Vec::new(), 0, 0);
            let end = session.tokens.len().min(session.prompt + misses.tokens);
            for token in (session.prompt..=end - rows).step_by(rows) {
                let inputs = bench.inputs(session, token, rows)?;
                let finished = bench.pass(
                    &mut step,
                    &mut store,
                    &inputs,
                    Pass {
                        rows,
                        session: last,
                        token,
                    },
                    Way::Whole,
                )?;
                spans.push(Span::of(&finished));
                reads += finished.reads;
                waits += finished.waits;
                missed.push(finished.reads);
            }
            let joules = energy()? - joules;
            drop(held);
            let count = spans.len();
            wholes[at].resize(count, 0.0);
            wholes[at]
                .iter_mut()
                .zip(&spans)
                .for_each(|(sum, span)| *sum += span.whole);
            println!("| {slots} | {rows} | {name}, keep {keep}, {:.3} mJ a pass | {count} | {:.3} | {:.3} | {:.3} | {:.2} | {:.2} | {:.3} |",
                joules * 1e3 / count as f64,
                median(spans.iter().map(|span| span.whole).collect()), mean(spans.iter().map(|span| span.whole)),
                mean(spans.iter().map(|span| span.idle)), reads as f64 / count as f64, waits as f64 / count as f64,
                (store.counters().read_time - before).as_secs_f64() * 1000.0 / reads.max(1) as f64);
        }
        // Every arm misses the same experts in a pass.
        for (at, (turn, keep)) in chosen.iter().enumerate().skip(1) {
            for (what, some) in [("that read nothing", false), ("that read", true)] {
                let differences: Vec<_> = wholes[at]
                    .iter()
                    .zip(&wholes[0])
                    .zip(&missed)
                    .filter(|(_, reads)| (**reads > 0) == some)
                    .map(|((own, first), _)| (own - first) / 2.0)
                    .collect();
                let difference = mean(differences.iter().copied());
                let variance = mean(differences.iter().map(|value| (value - difference).powi(2)));
                println!("\n{}, keep {keep}, {} passes {what}, less those of the first arm: {difference:+.4} ± {:.4} ms",
                    arms[*turn].0, differences.len(), 1.96 * (variance / differences.len() as f64).sqrt());
            }
        }
    }
    Ok(())
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse()?;
    let directory = gguf::open(Path::new(&arguments.paths[0]))?;
    let model = qwen4::bind(&directory)?;
    let device = Device::open()?;
    let mut sessions = Vec::new();
    for path in &arguments.paths[1..] {
        sessions.extend(read(path.as_ref())?);
    }
    for (session, prompt) in sessions.iter_mut().zip(arguments.get("--prompts", &[])) {
        session.prompt = prompt;
    }
    let all_rows = [
        arguments.get("--rows", &[1, 2, 4, 8]),
        arguments.get("--miss-rows", &[1, 4]),
    ];
    // No rounds leave out the case without misses.
    let rounds = arguments.get("--rounds", &[12])[0];
    let shortest = sessions
        .iter()
        .map(|session| session.tokens.len().saturating_sub(session.prompt))
        .min();
    if shortest.is_none_or(|tokens| tokens <= 16)
        || all_rows
            .iter()
            .flatten()
            .any(|rows| !(1..=16).contains(rows))
    {
        return Err(format!(
            "Pass 1 to 16 rows, and sequences with more than 16 generated tokens of {USED} experts"
        )
        .into());
    }
    let bench = Bench::new(&device, &directory, &model)?;
    let setup = Setup {
        directory: &directory,
        model: &model,
        device: &device,
    };
    let slots = arguments.get("--slots", &[6614, 8866]);
    println!("{}, {} sequences", device.name(), sessions.len());
    if rounds > 0 {
        resident(
            &setup,
            &bench,
            sessions.last().expect("there is a sequence"),
            &all_rows[0],
            rounds,
            arguments.get("--resident-slots", &[3200])[0],
            &arguments.get("--arms", &[]),
        )?;
    }
    println!("\n## Experts that the routes miss\n\nMilliseconds of 40 blocks. Every arm twice, in mirrored order.\n");
    println!("| Slots | Rows | Arm | Passes | Median | Mean | Without a command | Read in a pass | Waits in a pass | Time of a read |");
    println!("| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let misses = Misses {
        keeps: arguments.get("--keep", &[0]),
        arms: arguments.get("--miss-arms", &[]),
        rows: all_rows[1].clone(),
        tokens: arguments.get("--tokens", &[240])[0],
    };
    for &slots in &slots {
        missing(&setup, &bench, &sessions, slots, &misses)?;
    }
    println!("\nFootprint at the end: {} bytes", footprint()?);
    Ok(())
}
