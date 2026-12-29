mod between;
mod cold;
mod decoding;
mod mantissa;
mod paired;
mod prompt;
mod slim;
mod splash;
mod switches;

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense::{Layout, Part, Weights};
use lwie_qwen4_metal::dense_product::{
    arrange, matrices, prepare, row_class, Choice, Kernel, Operands, Rows, Shape, MOST_ROWS,
};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::{self, Tensor};
use lwie_qwen4_metal::metal::{footprint, Buffer, Device, Pipeline, View, HARDWARE};
use lwie_qwen4_metal::qwen4;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::io;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use splash::Splash;

const PASSES: [usize; 5] = [1, 2, 4, 8, 16];
/// Times of a visit after its unmeasured command. The visit is their median.
const REPEATS: usize = 3;
/// Bytes read before each command, so that its weights come from memory.
const SCRUB: usize = 64 << 20;
/// The widest rows in and out of a product other than the head, 16 of them.
const ROW_BYTES: usize = 16 * 12_288 * 4;
/// The families that carry most of what further rows add to a pass, the largest first.
const RISING: [Shape; 3] = [
    Shape {
        format: Format::Q5_K,
        inputs: 2048,
        outputs: 12_288,
    },
    Shape {
        format: Format::Q8_0,
        inputs: 4096,
        outputs: 2048,
    },
    Shape {
        format: Format::Q6_K,
        inputs: 256,
        outputs: 8192,
    },
];
/// Dispatches that write apart before a place is used again.
const PLACES: usize = 32;
/// Threadgroups that load the code of the next kernel, two for each core.
const WARMED: usize = 32;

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
const READ_BYTES: usize = 2048 * 16;

/// Reads the bytes of arranged Q6_K rows of 2,048 inputs, each lane those that a
/// product of 4 SIMD groups and 4 parts gives it, and computes nothing else.
const READ_TILES: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void read_tiles(device const uchar *matrix [[buffer(0)]], device uint *sums [[buffer(1)]],
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint block = simd * 2; block < simd * 2 + 2; ++block) {
        device const uchar *from = matrix + (group * 8 + block) * 6720;
        for (uint run = 0; run < 4; ++run) {
            device const uint4 *codes = (device const uint4 *)(from + (run * 32 + lane) * 32);
            sum ^= codes[0] ^ codes[1] ^ *(device const uint4 *)(from + 4096 + (run * 32 + lane) * 16);
        }
        sum ^= *(device const uint4 *)(from + 6144 + lane * 16);
        sum.x ^= *(device const ushort *)(from + 6656 + lane * 2);
    }
    if (sum.x == 0x9e3779b9u && sum.y == sum.z) sums[lane] = sum.w;
}";
/// Bytes of 32 outputs of the head.
const HEAD_TILE: usize = 8 * 6720;

struct Matrix<'a> {
    tensor: &'a Tensor,
    /// What a product runs: all of the matrix, or its first outputs.
    shape: Shape,
}

/// The name of a shape, the shape and the places of its matrices.
type Family = (String, Shape, Vec<usize>);

/// What runs over the matrices of a set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Arm {
    Read,
    Best,
    /// Repeats the first arm, for the noise.
    Again,
    Own(Choice),
    /// The best kernels, with this one for the last matrix.
    Last(Choice),
    /// Splash's kernel.
    Splash,
    /// The fastest choice over rows of BF16, from the screen of the paired mode.
    Stored,
    /// The fastest choices for the rows of the pass, from the screen of the mode `between`.
    Picked,
    /// The choices of the module over rows of BF16.
    Rounded,
    /// One kernel for each format, as far as the sizes allow.
    Few,
    /// Two kernels in turn.
    Turns(Choice, Choice),
    /// The first so many of `Bench::cycle` in turn.
    Cycle(usize),
    /// The first so many of `Bench::copies` in turn, all compiled from one choice.
    Copies(usize),
    /// The same, and each runs on a few numbers beside the product before it, so that its
    /// code is loaded when its turn comes.
    Warmed(usize),
    /// The choices of the module with these operands, and whether over rows of BF16.
    With(Operands, bool),
    /// Reads the head in the order of its product.
    Tiles,
    /// The bytes of the head taken for a matrix of another format or size.
    Taken(Choice, Format, usize),
    /// One part of so many of the outputs of the head.
    Share(Choice, usize),
    /// Reads one part of so many of the head.
    ReadShare(usize),
}

impl Arm {
    fn name(self) -> String {
        match self {
            Self::Read => "read".into(),
            Self::Best => "best".into(),
            Self::Again => "again".into(),
            Self::Last(choice) => format!("last-{}", Self::Own(choice).name()),
            Self::Splash => "splash".into(),
            Self::Stored => "bf16-rows".into(),
            Self::Picked => "picked".into(),
            Self::Rounded => "bf16-module".into(),
            Self::Few => "few-kernels".into(),
            Self::Turns(first, second) => format!(
                "{}-and-{}",
                Self::Own(first).name(),
                Self::Own(second).name()
            ),
            Self::Cycle(count) => format!("cycle-{count}"),
            Self::Copies(count) => format!("copies-{count}"),
            Self::Warmed(count) => format!("warmed-{count}"),
            Self::With(operands, rounded) => {
                let mut name = String::from("all");
                for (on, suffix) in [
                    (rounded, "-bf16"),
                    (operands.direct, "-direct"),
                    (operands.short, "-short"),
                    (operands.blocks, "-blocks"),
                ] {
                    name += if on { suffix } else { "" };
                }
                name + operands.decode.suffix()
            }
            Self::Tiles => "read-tiles".into(),
            Self::Share(choice, parts) => format!("{}-share-{parts}", Self::Own(choice).name()),
            Self::ReadShare(parts) => format!("read-share-{parts}"),
            Self::Taken(choice, format, inputs) => {
                format!("{}-of-{format:?}-{inputs}", Self::Own(choice).name())
            }
            Self::Own(choice) => {
                let kind = if choice.matrix { "matrix" } else { "lanes" };
                let mut name = format!("{kind}-{}-{}", choice.simds, choice.parts);
                for (on, suffix) in [
                    (choice.spread, "-spread"),
                    (choice.rounded, "-bf16"),
                    (choice.direct, "-direct"),
                    (!choice.tiles, "-file"),
                ] {
                    name += if on { suffix } else { "" };
                }
                name += ["", "-whole", "-ahead", "-held"][choice.ahead as usize];
                name += if choice.short { "-short" } else { "" };
                name += if choice.blocks { "-blocks" } else { "" };
                name += if choice.slim { "-slim" } else { "" };
                name += choice.decode.suffix();
                name
            }
        }
    }
}

struct Bench<'a> {
    device: Device,
    arranged: Weights,
    /// The order of the file, for the formats that a kernel can read so.
    file: Option<Weights>,
    kernels: HashMap<(Choice, Format, usize), Kernel>,
    cycle: Vec<Choice>,
    copies: Vec<Kernel>,
    /// Code that takes the place of a kernel's own before each product, if set.
    evict: Option<Rc<Pipeline>>,
    read: Pipeline,
    read_tiles: Pipeline,
    rows: View,
    rounded: View,
    output: Buffer,
    head: View,
    narrow: View,
    scrubbed: usize,
    all: Vec<Matrix<'a>>,
    splash: Option<Splash>,
    /// By shape, rows and whether each product waits.
    stored: HashMap<(Shape, usize, bool), Choice>,
}

impl Bench<'_> {
    /// Whether a product writes to the place of the head.
    fn wide(&self, at: usize) -> bool {
        self.all[at].shape.outputs * MOST_ROWS * 4 > ROW_BYTES
    }

    /// Where a command with this one matrix writes.
    fn result(&self, at: usize) -> View {
        if self.wide(at) {
            self.head.clone()
        } else {
            self.output
                .view(0, ROW_BYTES)
                .expect("the output has every place")
        }
    }

    fn compile(&mut self, shapes: &[(Shape, Choice, usize)]) -> io::Result<()> {
        let missing: BTreeMap<_, _> = shapes
            .iter()
            .filter(|(shape, choice, rows)| {
                !self.kernels.contains_key(&(*choice, shape.format, *rows))
            })
            .map(|&(shape, choice, rows)| {
                (
                    format!("{choice:?}{:?}{rows}", shape.format),
                    (shape, choice, rows),
                )
            })
            .collect();
        let missing: Vec<_> = missing.into_values().collect();
        let device = &self.device;
        let share = missing.len().div_ceil(10).max(1);
        let compiled = std::thread::scope(|scope| {
            let workers: Vec<_> = missing
                .chunks(share)
                .map(|part| {
                    scope.spawn(move || {
                        part.iter()
                            .map(|&(shape, choice, rows)| {
                                Ok((
                                    (choice, shape.format, rows),
                                    Kernel::new(device, shape, choice, rows, false)?,
                                ))
                            })
                            .collect::<io::Result<Vec<_>>>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().expect("compilation does not panic"))
                .collect::<io::Result<Vec<_>>>()
        })?;
        self.kernels.extend(compiled.into_iter().flatten());
        Ok(())
    }

    /// GPU milliseconds of one command over the matrices at `set`.
    fn command(&mut self, set: &[usize], arm: Arm, rows: usize, chain: bool) -> io::Result<f64> {
        // The scrub leaves out the matrices under test. Blocks never read the embedding.
        let embedding = self.arranged.buffer(Part::Embedding);
        let span = embedding.view(self.scrubbed, SCRUB)?;
        self.scrubbed = (self.scrubbed + SCRUB) % (embedding.length() / SCRUB * SCRUB);
        let mut scrub = self.device.command()?;
        scrub.dispatch(
            &self.read,
            &[&span, &self.output.whole()],
            &[(SCRUB / 16) as u32],
            SCRUB / READ_BYTES,
        );
        let scrub = scrub.commit();

        let mut command = self.device.command()?;
        for (index, &at) in set.iter().enumerate() {
            let Matrix { tensor, shape } = self.all[at];
            if chain && index > 0 {
                command.barrier();
            }
            if let Some(evict) = &self.evict {
                command.dispatch(
                    evict,
                    &[&self.output.whole()],
                    &[index as u32 | 1],
                    cold::GROUPS,
                );
                command.barrier();
            }
            let place = self.output.view(index % PLACES * ROW_BYTES, ROW_BYTES)?;
            let whole = Shape::of(tensor);
            let output = if self.wide(at) { &self.head } else { &place };
            let choice = match arm {
                Arm::Splash => {
                    let splash = self
                        .splash
                        .as_ref()
                        .expect("the mode loads Splash's kernels");
                    splash.encode(
                        &mut command,
                        tensor,
                        &self.rounded,
                        output,
                        index % PLACES,
                        rows,
                    )?;
                    continue;
                }
                Arm::Read => {
                    let count = shape.bytes() / 16;
                    command.dispatch(
                        &self.read,
                        &[self.arranged.view(tensor)?, &place],
                        &[count as u32],
                        (count * 16).div_ceil(READ_BYTES),
                    );
                    continue;
                }
                Arm::Tiles => {
                    command.dispatch(
                        &self.read_tiles,
                        &[self.arranged.view(tensor)?, &place],
                        &[0],
                        tensor.bytes as usize / HEAD_TILE,
                    );
                    continue;
                }
                Arm::ReadShare(parts) => {
                    let shape = Shape {
                        outputs: shape.outputs / parts / 32 * 32,
                        ..shape
                    };
                    let matrix = self
                        .arranged
                        .view(tensor)?
                        .part(0, shape.bytes() / READ_BYTES * READ_BYTES)?;
                    command.dispatch(
                        &self.read,
                        &[&matrix, &place],
                        &[(matrix.length() / 16) as u32],
                        matrix.length() / READ_BYTES,
                    );
                    continue;
                }
                Arm::Share(choice, parts) => {
                    let shape = Shape {
                        outputs: shape.outputs / parts / 32 * 32,
                        ..shape
                    };
                    let matrix = self.arranged.view(tensor)?.part(0, shape.bytes())?;
                    let output = Rows {
                        view: &self.head,
                        stride: shape.outputs,
                    };
                    let input = Rows {
                        view: &self.rows,
                        stride: shape.inputs,
                    };
                    self.kernels[&(choice, shape.format, rows)].encode(
                        &mut command,
                        shape,
                        &matrix,
                        input,
                        output,
                        None,
                        rows,
                    );
                    continue;
                }
                Arm::Taken(choice, format, inputs) => {
                    let shape = taken(shape, format, inputs);
                    let output = Rows {
                        view: &self.narrow,
                        stride: shape.outputs,
                    };
                    let input = Rows {
                        view: &self.rows,
                        stride: inputs,
                    };
                    let matrix = self.arranged.view(tensor)?.part(0, shape.bytes())?;
                    self.kernels[&(choice, format, rows)].encode(
                        &mut command,
                        shape,
                        &matrix,
                        input,
                        output,
                        None,
                        rows,
                    );
                    continue;
                }
                Arm::Best | Arm::Again => Choice::new(whole, rows),
                Arm::Last(choice) if index + 1 == set.len() => choice,
                Arm::Last(_) => Choice::new(whole, rows),
                Arm::Stored | Arm::Picked => self.stored[&(whole, rows, chain)],
                Arm::With(operands, rounded) => with(whole, rows, operands, rounded),
                Arm::Rounded => Choice::over_bf16(whole, rows),
                Arm::Few => switches::few(whole, rows),
                Arm::Turns(first, second) => {
                    if index % 2 == 0 {
                        first
                    } else {
                        second
                    }
                }
                Arm::Cycle(count) => self.cycle[index % count],
                Arm::Copies(count) | Arm::Warmed(count) => self.copies[index % count].choice(),
                Arm::Own(choice) => choice,
            };
            // The module compiles for classes of rows. The others are compiled for these.
            let class = if matches!(arm, Arm::Own(_) | Arm::Picked) {
                rows
            } else {
                row_class(rows)
            };
            let kernel = if let Arm::Copies(count) | Arm::Warmed(count) = arm {
                &self.copies[index % count]
            } else {
                &self.kernels[&(choice, shape.format, class)]
            };
            let weights = if choice.tiles {
                &self.arranged
            } else {
                self.file.as_ref().expect("the mode loads both orders")
            };
            let view = if choice.rounded {
                &self.rounded
            } else {
                &self.rows
            };
            kernel.encode(
                &mut command,
                shape,
                &weights.view(tensor)?.part(0, shape.bytes())?,
                Rows {
                    view,
                    stride: shape.inputs,
                },
                Rows {
                    view: output,
                    stride: shape.outputs,
                },
                None,
                rows,
            );
            if let (Arm::Warmed(count), true) = (arm, index + 1 < set.len()) {
                let next = &self.copies[(index + 1) % count];
                // The least inputs that a kernel takes: whole blocks, if it reads those.
                let inputs = if next.choice().blocks {
                    256 * next.choice().parts
                } else {
                    64 * next.choice().parts.max(4)
                };
                let few = Shape {
                    inputs,
                    outputs: (WARMED * next.choice().outputs()).min(shape.outputs),
                    ..shape
                };
                let place = self
                    .output
                    .view((index + PLACES / 2) % PLACES * ROW_BYTES, ROW_BYTES)?;
                next.encode(
                    &mut command,
                    few,
                    &weights.view(tensor)?.part(0, few.bytes())?,
                    Rows {
                        view,
                        stride: few.inputs,
                    },
                    Rows {
                        view: &place,
                        stride: few.outputs,
                    },
                    None,
                    rows,
                );
            }
        }
        let times = command.commit().wait()?;
        scrub.wait()?;
        Ok((times.end - times.start) * 1e3)
    }

    fn visit(&mut self, set: &[usize], arm: Arm, rows: usize, chain: bool) -> io::Result<f64> {
        self.command(set, arm, rows, chain)?;
        let mut times = (0..REPEATS)
            .map(|_| self.command(set, arm, rows, chain))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(median(&mut times))
    }

    /// Every arm in every round, in mirrored orders. One list of times for each arm.
    fn rounds(
        &mut self,
        set: &[usize],
        arms: &[Arm],
        rows: usize,
        chain: bool,
        rounds: usize,
    ) -> io::Result<Vec<Vec<f64>>> {
        let mut times = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            let mut order: Vec<_> = (0..arms.len()).collect();
            // Another arm starts each pair of rounds.
            order.rotate_left(round / 2 % arms.len());
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                times[arm].push(self.visit(set, arms[arm], rows, chain)?);
            }
        }
        Ok(times)
    }

    fn bytes(&self, set: &[usize]) -> f64 {
        set.iter()
            .map(|&at| self.all[at].shape.bytes() as f64)
            .sum()
    }
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let middle = times.len() / 2;
    if times.len() % 2 == 1 {
        times[middle]
    } else {
        (times[middle - 1] + times[middle]) / 2.0
    }
}

/// The choices that a screen compares.
fn choices(shape: Shape) -> Vec<Choice> {
    let mut all = Vec::new();
    // A matrix of few outputs needs large groups to occupy every core.
    let large: &[_] = if shape.outputs <= 2048 {
        &[
            (16, 8),
            (16, 16),
            (16, 32),
            (16, 64),
            (32, 16),
            (32, 32),
            (32, 64),
        ]
    } else {
        &[]
    };
    let groups = [
        (4, 1),
        (4, 2),
        (4, 4),
        (4, 8),
        (4, 16),
        (8, 4),
        (8, 8),
        (8, 16),
        (8, 32),
        (8, 64),
    ];
    for &(simds, parts) in groups.iter().chain(large) {
        for spread in [false, true] {
            for (matrix, rounded, direct, tiles) in [
                (false, false, false, true),
                (false, false, false, false),
                (false, true, false, true),
                (true, false, false, true),
                (true, true, false, true),
                (true, true, true, true),
                (true, false, false, false),
            ] {
                for ahead in [0, 1, 2, 3] {
                    let choice = Choice {
                        tiles,
                        matrix,
                        simds,
                        parts,
                        spread,
                        rounded,
                        direct,
                        ahead,
                        ..Choice::lanes(simds, parts)
                    };
                    if choice.valid(shape) && !(spread && parts == 1) && (ahead == 0 || !rounded) {
                        all.push(choice);
                    }
                }
            }
        }
    }
    all
}

/// The choice of the module with other operands.
fn with(shape: Shape, rows: usize, operands: Operands, rounded: bool) -> Choice {
    let choice = if rounded {
        Choice::over_bf16(shape, rows)
    } else {
        Choice::new(shape, rows)
    };
    choice.with(operands, shape, rows)
}

/// The largest matrix of whole tiles in the bytes of another.
fn taken(from: Shape, format: Format, inputs: usize) -> Shape {
    let row = Shape {
        format,
        inputs,
        outputs: 1,
    }
    .bytes();
    Shape {
        format,
        inputs,
        outputs: from.bytes() / row / 32 * 32,
    }
}

fn print(name: &str, bytes: f64, rows: usize, chain: bool, arms: &[Arm], times: Vec<Vec<f64>>) {
    let first = times[0].clone();
    for (arm, mut times) in arms.iter().zip(times) {
        // Against the first arm, round by round.
        let mut differences: Vec<_> = times
            .iter()
            .zip(&first)
            .map(|(time, first)| time - first)
            .collect();
        let (difference, time) = (median(&mut differences), median(&mut times));
        println!(
            "{name}\t{rows}\t{}\t{}\t{time:.4}\t{:.4}\t{:.4}\t{difference:+.4}\t{:+.4}\t{:+.4}\t{:.1}",
            if chain { "chain" } else { "free" }, arm.name(), times[0], times[times.len() - 1],
            differences[0], differences[differences.len() - 1], bytes / time / 1e6,
        );
    }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let (path, mode, rounds, only) = match arguments.as_slice() {
        [path, mode, library] if matches!(mode.as_str(), "paired" | "slim" | "prompt" | "beside") => (path, mode.as_str(), None, library.as_str()),
        [path, mode, library, rounds] if matches!(mode.as_str(), "paired" | "slim" | "prompt" | "beside") => (path, mode.as_str(), Some(rounds.parse::<usize>()?), library.as_str()),
        [path, mode] => (path, mode.as_str(), None, ""),
        [path, mode, rounds] => (path, mode.as_str(), Some(rounds.parse::<usize>()?), ""),
        [path, mode, rounds, only] => (path, mode.as_str(), Some(rounds.parse::<usize>()?), only.as_str()),
        _ => return Err("Pass the first file of the model, a mode and optionally the rounds and the start of the names of the matrices. Modes: screen, chain, time, head, head-after, decode, between, mantissa, switches, cold, and paired, slim, prompt and beside with the path of Splash's library before the rounds".into()),
    };
    if !matches!(
        mode,
        "screen"
            | "chain"
            | "time"
            | "head"
            | "head-after"
            | "decode"
            | "between"
            | "mantissa"
            | "switches"
            | "cold"
            | "paired"
            | "slim"
            | "prompt"
            | "beside"
    ) || rounds == Some(0)
    {
        return Err("The modes are screen, chain, time, head, head-after, decode, between, mantissa, switches, cold, paired, slim, prompt and beside, with at least one round".into());
    }
    let directory = gguf::open(Path::new(path))?;
    let model = qwen4::bind(&directory)?;
    let (device, files, layout) = (
        Device::open()?,
        ModelFiles::open(&directory)?,
        Layout::new(&model.trunk),
    );
    if device.name() != HARDWARE {
        return Err(format!(
            "The timing is for {HARDWARE}, and this is {}",
            device.name()
        )
        .into());
    }
    let tensors = matrices(&model.trunk);
    let arranged = Weights::load(&device, &files, &layout)?;
    // Splash's order comes from the order of the file, so before LWIE's.
    let splash = if matches!(mode, "paired" | "slim" | "prompt" | "beside") {
        Some(Splash::new(
            &device,
            only,
            &arranged,
            &tensors,
            model.trunk.output,
        )?)
    } else {
        None
    };
    let start = Instant::now();
    // SAFETY: nothing else uses the weights yet.
    unsafe { prepare(&arranged, &tensors)? };
    println!(
        "# arranged {} matrices in {:.2} s",
        tensors.len(),
        start.elapsed().as_secs_f64()
    );
    let file = if matches!(mode, "screen" | "prompt") {
        Some(Weights::load(&device, &files, &layout)?)
    } else {
        None
    };

    // Rows without order, so no value repeats. BF16 takes the high half of each.
    let mut state = 1_u64;
    let mut values: Vec<f32> = (0..MOST_ROWS * 8192)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 23) as f32 - 1.0
        })
        .collect();
    let halves: Vec<u16> = values
        .iter()
        .map(|value| (value.to_bits() >> 16) as u16)
        .collect();
    if splash.is_some() {
        // Both engines multiply the same rows.
        values = halves
            .iter()
            .map(|&half| f32::from_bits(u32::from(half) << 16))
            .collect();
    }
    let head = Shape::of(model.trunk.output);
    let mut bench = Bench {
        read: device.library(READ, &[])?.pipeline("read_span", 256)?,
        read_tiles: device
            .library(READ_TILES, &[])?
            .pipeline("read_tiles", 128)?,
        rows: device.buffer_of(&values)?.whole(),
        rounded: device.buffer_of(&halves)?.whole(),
        output: device.buffer(PLACES * ROW_BYTES)?,
        head: device.buffer(MOST_ROWS * head.outputs * 4)?.whole(),
        // Two rows of eight times the outputs of the head are as many bytes.
        narrow: device.buffer(MOST_ROWS * head.outputs * 4)?.whole(),
        kernels: HashMap::new(),
        cycle: Vec::new(),
        copies: Vec::new(),
        evict: None,
        scrubbed: 0,
        all: tensors
            .iter()
            .map(|tensor| Matrix {
                tensor,
                shape: Shape::of(tensor),
            })
            .collect(),
        stored: HashMap::new(),
        device,
        arranged,
        file,
        splash,
    };

    // Matrices of one shape are one family.
    let mut families: Vec<(Shape, Vec<usize>)> = Vec::new();
    for (at, matrix) in bench.all.iter().enumerate() {
        match families
            .iter_mut()
            .find(|(shape, _)| *shape == matrix.shape)
        {
            Some((_, set)) => set.push(at),
            None => families.push((matrix.shape, vec![at])),
        }
    }
    let name = |shape: Shape| format!("{:?}-{}-{}", shape.format, shape.inputs, shape.outputs);
    // What Splash's profile counts as mixer projections: the matrices of the blocks
    // without the router and the index.
    let projections: Vec<_> = bench
        .all
        .iter()
        .enumerate()
        .filter(|(_, matrix)| {
            !matches!(matrix.shape.format, Format::F32 | Format::BF16)
                && matrix.tensor.name.starts_with("blk.")
        })
        .map(|(at, _)| at)
        .collect();
    println!("matrices\trows\torder\tarm\tms\tleast\tmost\tagainst_first\tleast\tmost\tgb_per_s");
    if matches!(
        mode,
        "paired"
            | "decode"
            | "between"
            | "mantissa"
            | "switches"
            | "cold"
            | "slim"
            | "prompt"
            | "beside"
    ) {
        let mut families: Vec<Family> = families
            .into_iter()
            .map(|(shape, set)| (name(shape), shape, set))
            .collect();
        // First those whose time grows most with the rows of a pass.
        // Then the most bytes.
        families.sort_by_key(|(_, shape, set)| {
            (
                RISING
                    .iter()
                    .position(|rising| rising == shape)
                    .unwrap_or(RISING.len()),
                Reverse(set.len() * shape.bytes()),
            )
        });
        if mode == "beside" {
            prompt::beside(&mut bench, families, rounds.unwrap_or(20))?;
            println!("# footprint {}", footprint()?);
            return Ok(());
        }
        if mode == "prompt" {
            prompt::run(&mut bench, families, rounds.unwrap_or(6))?;
            println!("# footprint {}", footprint()?);
            return Ok(());
        }
        if mode == "slim" {
            slim::run(&mut bench, families, projections, rounds.unwrap_or(12))?;
            println!("# footprint {}", footprint()?);
            return Ok(());
        }
        if mode != "paired" {
            families.retain(|(name, _, _)| name.starts_with(only));
            let run = match mode {
                "decode" => decoding::run,
                "between" => between::run,
                "mantissa" => mantissa::run,
                "cold" => cold::run,
                _ => switches::run,
            };
            run(&mut bench, families, projections, rounds.unwrap_or(12))?;
            println!("# footprint {}", footprint()?);
            return Ok(());
        }
        paired::run(
            &mut bench,
            &model.trunk,
            families,
            projections,
            rounds.unwrap_or(12),
        )?;
    } else if matches!(mode, "screen" | "chain") {
        // In a chain only the choices over rows of f32, which the module can take.
        let chain = mode == "chain";
        for (shape, set) in families
            .iter()
            .filter(|(shape, _)| name(*shape).starts_with(only))
        {
            let mut choices = choices(*shape);
            if chain {
                choices.retain(|choice| choice.tiles && !choice.rounded);
            }
            let start = Instant::now();
            let wanted: Vec<_> = PASSES
                .iter()
                .flat_map(|&rows| {
                    choices
                        .iter()
                        .map(move |&choice| (*shape, choice, rows))
                        .chain([(*shape, Choice::new(*shape, rows), rows)])
                })
                .filter(|(shape, choice, rows)| choice.fits(*shape, *rows))
                .collect();
            bench.compile(&wanted)?;
            println!(
                "# {} compiled in {:.1} s",
                name(*shape),
                start.elapsed().as_secs_f64()
            );
            for rows in PASSES {
                let arms: Vec<_> = [Arm::Best, Arm::Again, Arm::Read]
                    .into_iter()
                    .chain(
                        choices
                            .iter()
                            .copied()
                            .filter(|choice| choice.fits(*shape, rows))
                            .map(Arm::Own),
                    )
                    .collect();
                let times = bench.rounds(
                    set,
                    &arms,
                    rows,
                    chain,
                    rounds.unwrap_or(if chain { 4 } else { 2 }),
                )?;
                print(&name(*shape), bench.bytes(set), rows, chain, &arms, times);
            }
            bench.kernels.clear();
        }
    } else if mode == "head-after" {
        // The head's kernels where a pass runs them: behind other products.
        let last = bench.all.len() - 1;
        let after = [projections.as_slice(), &[last]].concat();
        let units = Choice::units;
        for rows in [4, 8, 16] {
            let choices = [
                units(4, 4),
                units(4, 4).spread(),
                units(8, 8).spread(),
                units(4, 2).spread(),
            ];
            let mut wanted: Vec<_> = families
                .iter()
                .map(|(shape, _)| (*shape, Choice::new(*shape, rows), rows))
                .collect();
            wanted.extend(choices.map(|choice| (head, choice, rows)));
            bench.compile(&wanted)?;
            let arms: Vec<_> = [Arm::Best, Arm::Again]
                .into_iter()
                .chain(choices.map(Arm::Last))
                .chain([Arm::Read])
                .collect();
            for (name, set) in [("head", &[last][..]), ("projections-head", &after)] {
                for chain in [false, true] {
                    let times = bench.rounds(set, &arms, rows, chain, rounds.unwrap_or(24))?;
                    print(name, bench.bytes(set), rows, chain, &arms, times);
                }
            }
        }
    } else if mode == "head" {
        // The head gets less from the same kernel than other matrices.
        let lanes = |simds, parts, spread| Choice {
            spread,
            ..Choice::lanes(simds, parts)
        };
        let set = [bench.all.len() - 1];
        for rows in [1, 2] {
            bench.compile(&[(head, Choice::new(head, rows), rows)])?;
            let mut arms = vec![Arm::Best, Arm::Again, Arm::Read, Arm::Tiles];
            let own = [(4, 4, false), (8, 8, true), (8, 16, true)]
                .into_iter()
                .flat_map(|(simds, parts, spread)| {
                    [0, 2].map(|ahead| Choice {
                        ahead,
                        ..lanes(simds, parts, spread)
                    })
                })
                .filter(|choice| choice.fits(head, rows));
            for choice in own {
                bench.compile(&[(head, choice, rows)])?;
                arms.push(Arm::Own(choice));
            }
            // Tells a time that every dispatch pays from one that each byte costs.
            let best = Choice::new(head, rows);
            arms.extend(
                [2, 4, 8, 16]
                    .iter()
                    .flat_map(|&parts| [Arm::Share(best, parts), Arm::ReadShare(parts)]),
            );
            // Tells what the format costs from what the place of the bytes costs.
            for (format, inputs) in [
                (Format::Q8_0, 2048),
                (Format::Q8_0, 4096),
                (Format::Q5_K, 2048),
                (Format::Q6_K, 256),
                (Format::BF16, 2048),
            ] {
                let choice = lanes(4, 4, false);
                bench.compile(&[(taken(head, format, inputs), choice, rows)])?;
                arms.push(Arm::Taken(choice, format, inputs));
            }
            let times = bench.rounds(&set, &arms, rows, false, rounds.unwrap_or(32))?;
            print(&name(head), bench.bytes(&set), rows, false, &arms, times);
        }
        // What the head adds to a command that has other products.
        let queries = &families
            .iter()
            .find(|(shape, _)| shape.inputs == 2048 && shape.outputs == 8192)
            .ok_or("The model has no queries")?
            .1;
        let sets = [
            ("head", vec![set[0]]),
            ("head-twice", vec![set[0]; 2]),
            ("queries-1", queries[..1].to_vec()),
            ("queries", queries.clone()),
            ("queries-head", [queries.as_slice(), &set].concat()),
            ("projections", projections.clone()),
            ("projections-head", [projections.as_slice(), &set].concat()),
        ];
        let arms = [Arm::Best, Arm::Again, Arm::Read];
        for rows in [1, 2] {
            let wanted: Vec<_> = families
                .iter()
                .map(|(shape, _)| (*shape, Choice::new(*shape, rows), rows))
                .collect();
            bench.compile(&wanted)?;
            for (name, set) in &sets {
                for chain in [false, true] {
                    let times = bench.rounds(set, &arms, rows, chain, rounds.unwrap_or(12))?;
                    print(name, bench.bytes(set), rows, chain, &arms, times);
                }
            }
        }
    } else {
        let wanted: Vec<_> = families
            .iter()
            .flat_map(|(shape, _)| PASSES.map(|rows| (*shape, Choice::new(*shape, rows), rows)))
            .collect();
        let start = Instant::now();
        bench.compile(&wanted)?;
        println!(
            "# {} kernels compiled in {:.1} s",
            bench.kernels.len(),
            start.elapsed().as_secs_f64()
        );
        let sets: Vec<_> = families
            .iter()
            .map(|(shape, set)| (name(*shape), set.clone()))
            .chain([
                ("projections".into(), projections),
                ("pass".into(), (0..bench.all.len()).collect()),
            ])
            .collect();
        let arms = [Arm::Best, Arm::Again, Arm::Read];
        for (name, set) in &sets {
            for rows in PASSES {
                for chain in [false, true] {
                    let times = bench.rounds(set, &arms, rows, chain, rounds.unwrap_or(12))?;
                    print(name, bench.bytes(set), rows, chain, &arms, times);
                }
            }
        }
    }
    println!("# footprint {}", footprint()?);
    debug_assert!(bench
        .all
        .iter()
        .all(|matrix| arrange::supported(matrix.shape.format)));
    Ok(())
}
