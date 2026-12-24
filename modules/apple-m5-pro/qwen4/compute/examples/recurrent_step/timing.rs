use lwie_qwen4_metal::metal::{Buffer, Device, Pipeline, View};
use lwie_qwen4_metal::recurrent::{Memory, Recurrent, Tape, Weights, ROWS};
use std::{error::Error, io};

const BLOCKS: usize = 30;
/// Read before every timed command, so that no state is in a cache.
const SWEEP: usize = 256 << 20;
const DEFAULT_ROUNDS: usize = 40;

/// `sweep` reads a buffer, and `touch` reads and writes a state without any other work.
const SOURCE: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void sweep(device const uint4 *input [[buffer(0)]], device uint4 *output [[buffer(1)]],
                  uint group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = 0; i < 256; ++i) sum ^= input[(group * 256 + i) * 256 + thread_index];
    if (all(sum == 12345)) output[thread_index] = sum;
}
kernel void touch(device float4 *state [[buffer(0)]],
                  uint group [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]) {
    for (uint i = 0; i < 4096 / 256; ++i) {
        device float4 *value = state + (group * 4096 + i * 256 + thread_index);
        *value = *value * 0.999f;
    }
}";

struct Arm {
    name: &'static str,
    simd_groups: usize,
    macros: &'static [(&'static str, i64)],
    /// Kept rows that wait before a pass stores the state.
    patience: usize,
}

const fn arm(name: &'static str, simd_groups: usize, patience: usize) -> Arm {
    Arm { name, simd_groups, macros: &[], patience }
}

/// The first arm is the control of the others.
const ARMS: &[Arm] = &[
    arm("walk", 8, 0),
    Arm { name: "copies", simd_groups: 8, macros: &[("COPIES", 1)], patience: 0 },
    Arm { name: "inputs", simd_groups: 8, macros: &[("SKIP", 1)], patience: 0 },
    Arm { name: "wide", simd_groups: 8, macros: &[("WIDE", 1)], patience: 0 },
    Arm { name: "wide-4", simd_groups: 4, macros: &[("WIDE", 1)], patience: 0 },
    Arm { name: "read", simd_groups: 8, macros: &[("READ", 1)], patience: 0 },
    Arm { name: "read-wide", simd_groups: 8, macros: &[("READ", 1), ("WIDE", 1)], patience: 0 },
    Arm { name: "read-wide-4", simd_groups: 4, macros: &[("READ", 1), ("WIDE", 1)], patience: 0 },
    arm("walk-4", 4, 0),
    arm("walk-16", 16, 0),
    arm("walk-wait-4", 8, 4),
    arm("walk-wait-6", 8, 6),
    arm("walk-wait-8", 8, 8),
];

struct Shape {
    name: &'static str,
    parents: Vec<Option<usize>>,
    /// Rows that each pass keeps, all on the first branch.
    kept: usize,
}

fn shapes() -> Vec<Shape> {
    let chain = |rows: usize| (0..rows).map(|row| row.checked_sub(1)).collect::<Vec<_>>();
    // A chain of half the rows, and from each of its rows a branch of up to two.
    let tree = |rows: usize| (0..rows).map(|row| match row.checked_sub(rows / 2) {
        None => row.checked_sub(1),
        Some(beside) if beside % 2 == 0 => Some(beside / 2),
        Some(_) => Some(row - 1),
    }).collect::<Vec<_>>();
    vec![
        Shape { name: "1", parents: chain(1), kept: 1 },
        Shape { name: "2", parents: chain(2), kept: 2 },
        Shape { name: "4", parents: chain(4), kept: 2 },
        Shape { name: "8", parents: chain(8), kept: 3 },
        Shape { name: "8 tree", parents: tree(8), kept: 3 },
        Shape { name: "16", parents: chain(16), kept: 4 },
        Shape { name: "16 tree", parents: tree(16), kept: 4 },
    ]
}

struct Bench {
    device: Device,
    memory: Memory,
    weights: Vec<Weights>,
    projected: Buffer,
    gates: Buffer,
    output: Buffer,
    copies: Buffer,
    swept: Buffer,
    sweep: Pipeline,
    touch: Pipeline,
}

impl Bench {
    fn new() -> io::Result<Self> {
        let device = Device::open()?;
        println!("{}", device.name());
        let mut seed = 1_u32;
        let mut fill = |bytes: usize, base: f32, scale: f32| {
            let values: Vec<f32> = (0..bytes / 4).map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                base + scale * ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
            }).collect();
            device.buffer_of(&values)
        };
        let weights = (0..BLOCKS).map(|_| Ok(Weights {
            convolution: fill(4 * 4 * 8192, 0.2, 0.5)?.whole(),
            a: fill(4 * 32, -0.5, 0.4)?.whole(),
            bias: fill(4 * 32, -2.0, 1.0)?.whole(),
            norm: fill(4 * 128, 1.0, 0.25)?.whole(),
        })).collect::<io::Result<_>>()?;
        let (projected, gates) = (fill(ROWS * Recurrent::PROJECTED_BYTES, 0.0, 2.0)?, fill(ROWS * Recurrent::GATE_BYTES, 0.0, 2.0)?);
        let library = device.library(SOURCE, &[])?;
        Ok(Self {
            memory: Memory::new(&device, BLOCKS)?,
            weights,
            projected,
            gates,
            output: device.buffer(ROWS * Recurrent::OUTPUT_BYTES)?,
            copies: device.buffer(ROWS * Recurrent::STATE_BYTES)?,
            swept: device.buffer(SWEEP)?,
            sweep: library.pipeline("sweep", 256)?,
            touch: library.pipeline("touch", 256)?,
            device,
        })
    }

    /// Milliseconds of one command that `encode` fills, a block at a time, after the sweep.
    fn time(&self, mut encode: impl FnMut(&mut lwie_qwen4_metal::metal::Command, usize)) -> io::Result<f64> {
        let mut command = self.device.command()?;
        command.dispatch::<u32>(&self.sweep, &[&self.swept.whole(), &self.output.whole()], &[], SWEEP / (256 * 256 * 16));
        command.commit();
        let mut command = self.device.command()?;
        for block in 0..BLOCKS {
            encode(&mut command, block);
            command.barrier();
        }
        let times = command.commit().wait()?;
        Ok((times.end - times.start) * 1e3)
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) { (values[middle - 1] + values[middle]) / 2.0 } else { values[middle] }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let rounds = arguments.first().map_or(Ok(DEFAULT_ROUNDS), |text| text.parse())?;
    let named = arguments.get(1..).unwrap_or_default();
    if let Some(name) = named.iter().find(|name| ARMS.iter().all(|arm| arm.name != **name)) {
        return Err(format!("No arm is called {name}").into());
    }
    let arms: Vec<_> = ARMS.iter().filter(|arm| named.is_empty() || named.iter().any(|name| name == arm.name)).collect();
    let bench = Bench::new()?;
    println!("state and tape of {BLOCKS} blocks: {} bytes", bench.memory.bytes());
    let kernels = arms.iter().map(|arm| Recurrent::compile(&bench.device, arm.simd_groups, arm.macros))
        .collect::<io::Result<Vec<_>>>()?;

    let mut touches = Vec::new();
    for _ in 0..rounds {
        touches.push(bench.time(|command, block| {
            command.dispatch::<u32>(&bench.touch, &[&bench.memory.state(block)], &[], 32);
        })?);
    }
    println!("reading and writing the states: {:.3} ms", median(&mut touches));

    println!("{:<8} {:<14} {:>8} {:>8} {:>8} {:>10} {:>8}", "rows", "arm", "median", "lowest", "mean", "- first", "spread");
    for shape in shapes() {
        let mut tapes: Vec<_> = arms.iter().map(|arm| Tape::new(arm.patience)).collect();
        let kept: Vec<_> = (0..shape.kept).collect();
        let mut times = vec![Vec::new(); arms.len()];
        // Mirrored order. The first four rounds warm up.
        for round in 0..rounds + 4 {
            let forward = round % 4 == 0 || round % 4 == 3;
            for turn in 0..arms.len() {
                let index = if forward { turn } else { arms.len() - 1 - turn };
                let step = tapes[index].pass(&shape.parents);
                let more: &[&View] = if arms[index].name == "copies" { &[&bench.copies.whole()] } else { &[] };
                let time = bench.time(|command, block| kernels[index].encode_with(
                    command, &step, &bench.memory, block, &bench.weights[block],
                    [&bench.projected.whole(), &bench.gates.whole(), &bench.output.whole()], more,
                ))?;
                tapes[index].keep(&kept);
                if round >= 4 {
                    times[index].push(time);
                }
            }
        }
        // A pass that stores the state costs more than one that does not, so the
        // arms that wait are compared by their means too.
        let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
        for (arm, own) in arms.iter().zip(&times) {
            let mut differences: Vec<_> = own.iter().zip(&times[0]).map(|(own, first)| own - first).collect();
            let difference = median(&mut differences);
            let mut from: Vec<_> = differences.iter().map(|value| (value - difference).abs()).collect();
            let mut sorted = own.clone();
            println!(
                "{:<8} {:<14} {:>8.3} {:>8.3} {:>8.3} {:>+10.3} {:>8.3}",
                shape.name, arm.name, median(&mut sorted), sorted[0], mean(own), mean(own) - mean(&times[0]), median(&mut from),
            );
        }
    }
    Ok(())
}
