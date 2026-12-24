use crate::chain::{Chain, Count, Cut, EarlyCut};
use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense::{Layout, Part, Weights};
use lwie_qwen4_metal::dense_product::{matrices, prepare, Choice, Decode, Rows, Shape, MOST_ROWS};
use lwie_qwen4_metal::early_mix::Cut as Tiles;
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::metal::{footprint, Buffer, Command, Device, Pipeline, HARDWARE};
use lwie_qwen4_metal::qwen4::{self, STREAM_WIDTH, WIDTH};
use lwie_qwen4_metal::stream_mix::{Half, Kernel, MixWeights, Norm, Scratch, StreamMixes};
use std::error::Error;
use std::io;
use std::path::Path;

/// Times of a visit after its unmeasured command. The visit is their median.
const REPEATS: usize = 3;
/// Bytes read before each command, so that its weights come from memory.
const SCRUB: usize = 64 << 20;
const READ_BYTES: usize = 2048 * 16;
/// Reads a span and computes nothing else. A group reads 32 KiB.
const READ: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void read_span(device const uint4 *words [[buffer(0)]], device uint *sums [[buffer(1)]],
                      constant uint &count [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = group * 2048 + lane; i < min(count, (group + 1) * 2048); i += 256) sum ^= words[i];
    if (sum.x == 0x9e3779b9u && sum.y == sum.z) sums[lane] = sum.w;
}";

/// Runs commands one at a time after a read that clears the caches.
struct Clock {
    device: Device,
    read: Pipeline,
    /// The embedding, which no command under test reads.
    span: Buffer,
    sums: Buffer,
    scrubbed: usize,
}

impl Clock {
    /// GPU milliseconds of what `encode` adds to a command.
    fn command(&mut self, encode: impl FnOnce(&mut Command)) -> io::Result<f64> {
        let view = self.span.view(self.scrubbed, SCRUB)?;
        self.scrubbed = (self.scrubbed + SCRUB) % (self.span.length() / SCRUB * SCRUB);
        let mut scrub = self.device.command()?;
        scrub.dispatch(&self.read, &[&view, &self.sums.whole()], &[(SCRUB / 16) as u32], SCRUB / READ_BYTES);
        let scrub = scrub.commit();
        let mut command = self.device.command()?;
        encode(&mut command);
        let times = command.commit().wait()?;
        scrub.wait()?;
        Ok((times.end - times.start) * 1e3)
    }

    /// Every arm in every round, in mirrored orders. One list of times for each.
    fn rounds(&mut self, arms: usize, rounds: usize, mut encode: impl FnMut(usize, &mut Command)) -> io::Result<Vec<Vec<f64>>> {
        let mut times = vec![Vec::new(); arms];
        for round in 0..rounds {
            let mut order: Vec<_> = (0..arms).collect();
            // Another arm starts each pair of rounds.
            order.rotate_left(round / 2 % arms);
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                self.command(|command| encode(arm, command))?;
                let mut visit = (0..REPEATS).map(|_| self.command(|command| encode(arm, command))).collect::<io::Result<Vec<_>>>()?;
                times[arm].push(median(&mut visit));
            }
        }
        Ok(times)
    }
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let middle = times.len() / 2;
    if times.len() % 2 == 1 { times[middle] } else { (times[middle - 1] + times[middle]) / 2.0 }
}

/// The median, least and most of the times, and the same of their differences
/// with another list, round by round.
fn summary(times: &[f64], against: &[f64]) -> String {
    let mut differences: Vec<_> = times.iter().zip(against).map(|(time, first)| time - first).collect();
    let mut times = times.to_vec();
    let (time, difference) = (median(&mut times), median(&mut differences));
    let last = times.len() - 1;
    format!("{time:.4}\t{:.4}\t{:.4}\t{difference:+.4}\t{:+.4}\t{:+.4}", times[0], times[last], differences[0], differences[last])
}

/// The sizes of a pass that `rows` and `chain` time.
const BY_ROWS: [usize; 5] = [1, 2, 4, 8, 16];

/// The choices that `mixes` compares for passes of up to `rows` rows.
fn choices(half: Half, norm: Norm, shape: Shape, rows: usize) -> Vec<Choice> {
    let (lanes, units) = (Choice::lanes, Choice::units);
    let all = match half {
        Half::Down => {
            let sizes = [lanes(4, 16), lanes(4, 32), lanes(8, 16), lanes(8, 32), lanes(8, 64), units(4, 4), units(8, 8), units(16, 16), units(32, 32)];
            sizes.into_iter().flat_map(|choice| [choice, choice.spread()]).collect()
        }
        Half::Up => {
            let plain = [lanes(1, 1), lanes(2, 1), lanes(4, 1), lanes(4, 1).ahead(1), lanes(8, 1), units(4, 1), units(8, 2), units(16, 4)];
            // The best choice again, with the mixed row stored in BF16.
            let best = half.choice(norm, rows);
            let decoded = [Decode::Offset, Decode::Unpacked, Decode::Half].map(|decode| Choice { decode, ..best });
            plain.into_iter().chain([Choice { rounded: true, ..best }]).chain(decoded.into_iter().filter(|_| best.matrix)).collect::<Vec<_>>()
        }
    };
    all.into_iter().filter(|choice| half.valid(*choice, norm, shape, rows)).collect()
}

fn name(choice: Choice) -> String {
    let mut name = format!("{}-{}-{}", if choice.matrix { "matrix" } else { "lanes" }, choice.simds, choice.parts);
    for (on, suffix) in [(choice.spread, "-spread"), (choice.ahead == 1, "-run"), (choice.rounded, "-bf16")] {
        name += if on { suffix } else { "" };
    }
    name + choice.decode.suffix()
}

/// Every choice for each half of the 80 mixes of the blocks. In `chain` each
/// dispatch waits for the one before, as in a pass.
fn mixes(clock: &mut Clock, mixes: &[MixWeights], streams: &[f32], rounds: usize) -> Result<(), Box<dyn Error>> {
    println!("half\tnorm\trows\torder\tarm\tms\tleast\tmost\tagainst_first\tleast\tmost");
    let (scratch, streams) = (Scratch::new(&clock.device)?, clock.device.buffer_of(streams)?.whole());
    let mixed = clock.device.buffer(MOST_ROWS * 2048 * 4)?.whole();
    for half in [Half::Down, Half::Up] {
        for (norm, rows) in [Norm::Each, Norm::Once, Norm::Given].into_iter().flat_map(|norm| [1, 2, 4, 8, 16].map(|rows| (norm, rows))) {
            let best = half.choice(norm, rows);
            // The second arm repeats the first, for the noise.
            let shape = if half == Half::Down { mixes[0].down_shape } else { mixes[0].up_shape };
            let arms: Vec<_> = [best, best].into_iter().chain(choices(half, norm, shape, rows).into_iter().filter(|choice| *choice != best)).collect();
            let kernels = arms.iter()
                .map(|&choice| Kernel::new(&clock.device, half, shape, choice, rows, norm))
                .collect::<io::Result<Vec<_>>>()?;
            for chain in [true, false] {
                let times = clock.rounds(arms.len(), rounds, |arm, command| {
                    for (index, mix) in mixes.iter().enumerate() {
                        if chain && index > 0 {
                            command.barrier();
                        }
                        match half {
                            Half::Down => kernels[arm].encode_down(command, mix, &streams, &scratch, rows),
                            Half::Up => kernels[arm].encode_up(command, mix, &streams, &scratch, Rows { view: &mixed, stride: WIDTH as usize }, None, rows),
                        }
                    }
                })?;
                for (arm, own) in times.iter().enumerate() {
                    let label = match arm { 0 => format!("{}, best", name(best)), 1 => "again".into(), _ => name(arms[arm]) };
                    println!("{half:?}\t{norm:?}\t{rows}\t{}\t{label}\t{}", if chain { "chain" } else { "free" }, summary(own, &times[0]));
                }
            }
        }
    }
    Ok(())
}

/// Whole mixes, each half waiting for the one before, by the rows of a pass.
fn by_rows(clock: &mut Clock, mixes: &[MixWeights], streams: &[f32], rounds: usize) -> Result<(), Box<dyn Error>> {
    let (scratch, streams) = (Scratch::new(&clock.device)?, clock.device.buffer_of(streams)?.whole());
    let mixed = clock.device.buffer(MOST_ROWS * 2048 * 4)?.whole();
    let each = StreamMixes::with(&clock.device, |half, norm, rows| half.choice(norm, rows), |_| Norm::Each)?;
    let once = StreamMixes::with(&clock.device, |half, norm, rows| half.choice(norm, rows), |_| Norm::Once)?;
    // Only the place of the scales differs from `each`.
    let shared = StreamMixes::with(&clock.device, |half, _, rows| half.choice(Norm::Each, rows), |_| Norm::Once)?;
    let arms = [("each", &each), ("again", &each), ("once", &once), ("shared", &shared)];
    let encode = |command: &mut Command, kernels: &StreamMixes, mix: &MixWeights, rows: usize| {
        kernels.encode_down(command, mix, &streams, &scratch, rows);
        command.barrier();
        kernels.encode_up(command, mix, &streams, &scratch, Rows { view: &mixed, stride: WIDTH as usize }, rows);
    };
    for rows in BY_ROWS {
        let mut found = Vec::new();
        for kernels in [&each, &shared] {
            clock.command(|command| encode(command, kernels, &mixes[0], rows))?;
            // SAFETY: the only command that writes the row has ended.
            found.push(unsafe { mixed.read::<f32>(0, rows * 2048) });
        }
        let same = found[0].iter().zip(&found[1]).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        println!("# {rows} rows, shared against each: {same} of {} values have the same bits", found[0].len());
    }
    println!("rows\tarm\tms\tleast\tmost\tagainst_each\tleast\tmost");
    // All sizes take turns in each round, so the rise of a row is paired too.
    let times = clock.rounds(BY_ROWS.len() * arms.len(), rounds, |arm, command| {
        for (index, mix) in mixes.iter().enumerate() {
            if index > 0 {
                command.barrier();
            }
            encode(command, arms[arm % arms.len()].1, mix, BY_ROWS[arm / arms.len()]);
        }
    })?;
    for (rows, times) in BY_ROWS.iter().zip(times.chunks_exact(arms.len())) {
        for ((name, _), own) in arms.iter().zip(times) {
            println!("{rows}\t{name}\t{}", summary(own, &times[0]));
        }
    }
    println!("rows\tarm\tms\tleast\tmost\tover_one_row\tleast\tmost");
    for (rows, own) in BY_ROWS.iter().zip(times.chunks_exact(arms.len())).skip(1) {
        for (arm, (name, _)) in arms.iter().enumerate() {
            println!("{rows}\t{name}\t{}", summary(&own[arm], &times[arm]));
        }
    }
    Ok(())
}

/// The arms of `chain`, with whether a dispatch waits for the one before.
const ARMS: [(&str, Cut, bool); 8] = [
    ("fused", Cut::Fused, true),
    // Repeats the first arm, for the noise.
    ("again", Cut::Fused, true),
    ("once", Cut::Once, true),
    ("splash", Cut::Splash, true),
    ("given", Cut::Given, true),
    ("split", Cut::Split, true),
    ("free", Cut::Fused, false),
    ("split-free", Cut::Split, false),
];

/// Places in `ARMS`.
const FUSED: usize = 0;
const SPLIT: usize = 5;
const FREE: usize = 6;
const SPLIT_FREE: usize = 7;

fn chain(clock: &mut Clock, chain: &Chain, rounds: usize) -> Result<(), Box<dyn Error>> {
    // The cuts compute the same row, up to rounding that 40 blocks pass on.
    for rows in BY_ROWS {
        let mut found = Vec::new();
        for cut in [Cut::Fused, Cut::Once, Cut::Splash, Cut::Given, Cut::Split] {
            // SAFETY: every earlier command has ended.
            unsafe { chain.reset() };
            clock.command(|command| { chain.encode(command, cut, true, rows); })?;
            // SAFETY: as above.
            found.push(unsafe { chain.mixed(rows) });
        }
        for (cut, own) in ["once", "splash", "given", "split"].iter().zip(&found[1..]) {
            let error = difference(&found[0], own);
            println!("# {rows} rows, {cut} against fused: rms {:.1e}, largest {:.1e}", error.mean, error.largest);
        }
    }
    println!("rows\tarm\tdispatches\tlinks\tms\tleast\tmost\tagainst_fused\tleast\tmost");
    for rows in BY_ROWS {
        let mut counts = [Count { dispatches: 0, links: 0 }; ARMS.len()];
        let times = clock.rounds(ARMS.len(), rounds, |arm, command| {
            let (_, cut, waits) = ARMS[arm];
            // The clock waits for a command before it encodes the next.
            // SAFETY: so none uses the chain here.
            unsafe { chain.reset() };
            counts[arm] = chain.encode(command, cut, waits, rows);
        })?;
        for ((arm, count), own) in ARMS.iter().zip(counts).zip(&times) {
            println!("{rows}\t{}\t{}\t{}\t{}", arm.0, count.dispatches, count.links, summary(own, &times[0]));
        }
        // The waits of a chain over its links, round by round.
        for (label, waits, free) in [("fused", FUSED, FREE), ("split", SPLIT, SPLIT_FREE)] {
            let mut cost: Vec<_> = times[waits].iter().zip(&times[free]).map(|(waits, free)| waits - free).collect();
            println!("# {rows} rows, {label}: {:.2} us for each link", median(&mut cost) * 1e3 / counts[waits].links as f64);
        }
        let mut cost: Vec<_> = times[SPLIT].iter().zip(&times[FUSED]).map(|(split, fused)| split - fused).collect();
        println!("# {rows} rows, split less fused: {:.2} us for each further link", median(&mut cost) * 1e3 / (counts[SPLIT].links - counts[FUSED].links) as f64);
    }
    Ok(())
}

/// Lanes for one and two rows, and matrix units from four.
const fn tiles(rows: usize, columns: usize, lanes: Choice, units: Choice) -> Tiles {
    Tiles { columns, choice: if rows <= 2 { lanes } else { units } }
}

/// The cuts that `early` compares, the one of the module first.
const EARLY: [(&str, EarlyCut); 6] = [
    ("256", Tiles::new),
    ("128", |rows| tiles(rows, 128, Choice::lanes(4, 4), Choice::units(4, 4))),
    ("512", |rows| tiles(rows, 512, Choice::lanes(4, 4), Choice::units(4, 4))),
    ("256-wide", |rows| tiles(rows, 256, Choice::lanes(8, 8), Choice::units(8, 8))),
    ("512-wide", |rows| tiles(rows, 512, Choice::lanes(8, 16), Choice::units(16, 16))),
    ("256-spread", |rows| tiles(rows, 256, Choice::lanes(8, 8).spread(), Choice::units(8, 4))),
];

/// Mixes that start beside the product before them, against the fused chain.
/// The module computes the scales once from two rows on, as `once` does. Each
/// also runs after a wait, which tells what its cut costs without the overlap.
fn early(clock: &mut Clock, chain: &Chain, rounds: usize) -> Result<(), Box<dyn Error>> {
    let mut arms: Vec<_> = [("fused", Cut::Fused, true), ("again", Cut::Fused, true), ("once", Cut::Once, true), ("free", Cut::Fused, false)]
        .map(|(name, cut, waits)| (name.to_owned(), cut, waits)).into();
    for (cut, (name, _)) in EARLY.iter().enumerate() {
        arms.push((format!("{name} beside"), Cut::Early { cut, beside: true }, true));
        arms.push((format!("{name} after"), Cut::Early { cut, beside: false }, true));
    }
    for rows in BY_ROWS {
        let mut rows_of = |cut| -> io::Result<_> {
            // SAFETY: every earlier command has ended.
            unsafe { chain.reset() };
            clock.command(|command| { chain.encode(command, cut, true, rows); })?;
            // SAFETY: as above.
            Ok(unsafe { chain.mixed(rows) })
        };
        let expected = rows_of(Cut::Fused)?;
        for (name, cut, _) in &arms[4..] {
            let error = difference(&expected, &rows_of(*cut)?);
            println!("# {rows} rows, {name} against fused: rms {:.1e}, largest {:.1e}", error.mean, error.largest);
        }
    }
    println!("rows\tarm\tdispatches\tlinks\tms\tleast\tmost\tagainst_fused\tleast\tmost");
    for rows in BY_ROWS {
        let mut counts = vec![Count { dispatches: 0, links: 0 }; arms.len()];
        let times = clock.rounds(arms.len(), rounds, |arm, command| {
            // SAFETY: the clock waits for a command before it encodes the next.
            unsafe { chain.reset() };
            counts[arm] = chain.encode(command, arms[arm].1, arms[arm].2, rows);
        })?;
        for ((arm, count), own) in arms.iter().zip(counts).zip(&times) {
            println!("{rows}\t{}\t{}\t{}\t{}", arm.0, count.dispatches, count.links, summary(own, &times[0]));
        }
    }
    println!("# {} passes gave up a wait", chain.lost());
    Ok(())
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let (path, mode, rounds) = match arguments.as_slice() {
        [path, mode] => (path, mode.as_str(), None),
        [path, mode, rounds] => (path, mode.as_str(), Some(rounds.parse::<usize>()?)),
        _ => return Err("Pass the first file of the model, a mode and optionally the rounds. Modes: mixes, rows, chain, early".into()),
    };
    if !matches!(mode, "mixes" | "rows" | "chain" | "early") || rounds == Some(0) {
        return Err("The modes are mixes, rows, chain and early, with at least one round".into());
    }
    let directory = gguf::open(Path::new(path))?;
    let model = qwen4::bind(&directory)?;
    let device = Device::open()?;
    if device.name() != HARDWARE {
        return Err(format!("The timing is for {HARDWARE}, and this is {}", device.name()).into());
    }
    let weights = Weights::load(&device, &ModelFiles::open(&directory)?, &Layout::new(&model.trunk))?;
    // SAFETY: nothing else uses the weights yet.
    unsafe { prepare(&weights, &matrices(&model.trunk))? };

    // Rows without order, so no value repeats.
    let mut state = 1_u64;
    let start: Vec<f32> = (0..MOST_ROWS * STREAM_WIDTH as usize).map(|_| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (state >> 40) as f32 / (1 << 23) as f32 - 1.0
    }).collect();
    let mut clock = Clock {
        read: device.library(READ, &[])?.pipeline("read_span", 256)?,
        span: weights.buffer(Part::Embedding).clone(),
        sums: device.buffer(1024)?,
        scrubbed: 0,
        device: device.clone(),
    };
    // What every time below holds of the read before it. Differences do not hold it.
    let (read, sums) = (device.library(READ, &[])?.pipeline("read_span", 256)?, clock.sums.whole());
    let few = clock.span.view(0, READ_BYTES)?;
    let mut empty = (0..15)
        .map(|_| clock.command(|command| command.dispatch(&read, &[&few, &sums], &[(READ_BYTES / 16) as u32], 1)))
        .collect::<io::Result<Vec<_>>>()?;
    println!("# {:.4} ms for a command that reads 32 KiB", median(&mut empty));
    if mode != "chain" {
        let own: Vec<_> = model.trunk.layers.iter()
            .flat_map(|layer| [&layer.mixer_mix, &layer.expert_mix])
            .map(|mix| MixWeights::new(&weights, mix))
            .collect::<io::Result<_>>()?;
        debug_assert!(own.iter().all(|mix| mix.up_shape.format == Format::Q6_K));
        if mode == "mixes" {
            mixes(&mut clock, &own, &start, rounds.unwrap_or(8))?;
        } else {
            by_rows(&mut clock, &own, &start, rounds.unwrap_or(12))?;
        }
    } else {
        let cuts = if mode == "early" { EARLY.map(|(_, cut)| cut).to_vec() } else { Vec::new() };
        let chains = Chain::new(&device, &weights, &model.trunk, start, &cuts)?;
        let run = if mode == "early" { early } else { chain };
        run(&mut clock, &chains, rounds.unwrap_or(12))?;
    }
    println!("# footprint {}", footprint()?);
    Ok(())
}
