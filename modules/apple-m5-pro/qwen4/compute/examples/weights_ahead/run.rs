use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Kernel, Rows, Shape};
use lwie_qwen4_metal::metal::{Buffer, Command, Device, Pipeline, View};
use std::{error::Error, io};

const KIB: usize = 1 << 10;
/// Lengths of the span that is read twice.
const SPANS: [usize; 12] = [
    256, 512, 1024, 2048, 4096, 8192, 12_288, 16_384, 24_576, 32_768, 49_152, 65_536,
];
/// Bytes that a command reads for the first time, at most.
const COMMAND: usize = 256 << 20;
const MOST_SPANS: usize = 32;
/// Read before each command, so that its spans come from memory.
const SCRUB: usize = 64 << 20;
/// The recurrent in-projection, and one of the output products of a block.
const PRODUCTS: [Shape; 2] = [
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
];
const MATRICES: usize = 30;
/// Shares of a matrix that are read ahead, in quarters.
const SHARES: [usize; 3] = [1, 2, 4];
/// Turns of the small kernel's loop, in its few groups.
const TURNS: [u32; 3] = [500, 2000, 6000];
const FEW: usize = 6;
const REPEATS: usize = 3;
const READ_BYTES: usize = 32 * KIB;

/// `read_span` reads 32 KiB in a group and computes nothing. `small` keeps a few groups at
/// work without reading.
const SOURCE: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void read_span(device const uint4 *words [[buffer(0)]], device uint *sums [[buffer(1)]],
                      constant uint &count [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = group * 2048 + lane; i < min(count, (group + 1) * 2048); i += 256) sum ^= words[i];
    if (sum.x == 0x9e3779b9u && sum.y == sum.z) sums[lane] = sum.w;
}
kernel void small(device uint *sums [[buffer(0)]], constant uint &turns [[buffer(1)]], uint lane [[thread_position_in_grid]]) {
    uint x = lane + turns;
    for (uint turn = 0; turn < turns; ++turn) x = (x ^ (x >> 7)) * 0x9e3779b9u;
    if (x == 0x9e3779b9u) sums[lane] = x;
}";

struct Bench {
    device: Device,
    read: Pipeline,
    small: Pipeline,
    /// The first half has the spans or the matrices. The second is read in their place.
    weights: Buffer,
    sums: View,
    scrub: View,
}

impl Bench {
    fn read(&self, command: &mut Command, span: &View) {
        command.dispatch(
            &self.read,
            &[span, &self.sums],
            &[(span.length() / 16) as u32],
            span.length().div_ceil(READ_BYTES),
        );
    }

    /// GPU milliseconds, the median of a few commands.
    fn time(&self, encode: &dyn Fn(&mut Command) -> io::Result<()>) -> io::Result<f64> {
        let mut times = Vec::new();
        for _ in 0..=REPEATS {
            let mut scrub = self.device.command()?;
            self.read(&mut scrub, &self.scrub);
            let scrub = scrub.commit();
            let mut command = self.device.command()?;
            encode(&mut command)?;
            let ran = command.commit().wait()?;
            scrub.wait()?;
            times.push((ran.end - ran.start) * 1e3);
        }
        Ok(median(&mut times[1..]))
    }

    /// Every arm in mirrored order, and the medians of the rounds.
    fn rounds(&self, arms: &[Arm<'_>], rounds: usize) -> io::Result<Vec<[f64; 3]>> {
        let mut times = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            let mut order: Vec<_> = (0..arms.len()).collect();
            order.rotate_left(round / 2 % arms.len());
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                times[arm].push(self.time(&*arms[arm].1)?);
            }
        }
        Ok(times
            .iter_mut()
            .map(|times| {
                let middle = median(times);
                [middle, times[0], times[times.len() - 1]]
            })
            .collect())
    }
}

type Arm<'a> = (String, Box<dyn Fn(&mut Command) -> io::Result<()> + 'a>);

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let middle = times.len() / 2;
    if times.len() % 2 == 1 {
        times[middle]
    } else {
        (times[middle - 1] + times[middle]) / 2.0
    }
}

/// Reads spans once, twice in a row, each followed by another span, and again after that one.
fn cache(bench: &Bench, rounds: usize) -> io::Result<()> {
    println!(
        "KiB\tspans\tonce ms\tagain ms\tother ms\tlater ms\tagain GB/s\tother GB/s\tlater GB/s"
    );
    let half = bench.weights.length() / 2;
    for span in SPANS.map(|span| span * KIB) {
        let spans = (COMMAND / span).min(MOST_SPANS);
        let stride = half / spans / READ_BYTES * READ_BYTES;
        let arm = |more: &'static [usize]| {
            move |command: &mut Command| {
                for index in 0..spans {
                    bench.read(command, &bench.weights.view(index * stride, span)?);
                    command.barrier();
                    for from in more {
                        bench.read(
                            command,
                            &bench.weights.view(from * half + index * stride, span)?,
                        );
                        command.barrier();
                    }
                }
                Ok(())
            }
        };
        let arms: [Arm<'_>; 4] = [
            ("once".into(), Box::new(arm(&[]))),
            ("again".into(), Box::new(arm(&[0]))),
            ("other".into(), Box::new(arm(&[1]))),
            ("later".into(), Box::new(arm(&[1, 0]))),
        ];
        let times: Vec<_> = bench
            .rounds(&arms, rounds)?
            .into_iter()
            .map(|[middle, ..]| middle)
            .collect();
        let rate = |time: f64| (spans * span) as f64 / 1e6 / time;
        println!(
            "{}\t{spans}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.0}\t{:.0}\t{:.0}",
            span / KIB,
            times[0],
            times[1],
            times[2],
            times[3],
            rate(times[1] - times[0]),
            rate(times[2] - times[0]),
            rate(times[3] - times[2]),
        );
    }
    Ok(())
}

/// The products of a chain, each after a small kernel, with and without their weights read beside it.
fn ahead(bench: &Bench, rounds: usize) -> io::Result<()> {
    println!("product\tturns\tarm\tms\tleast\tmost");
    let half = bench.weights.length() / 2;
    let input = bench.device.buffer_of(&vec![1.0_f32; 16 * 4096])?.whole();
    let output = bench.device.buffer(16 * 12_288 * 4)?.whole();
    for shape in PRODUCTS {
        let kernel = Kernel::new(&bench.device, shape, Choice::new(shape, 1), 1, false)?;
        let stride = shape.bytes().next_multiple_of(READ_BYTES);
        let matrix =
            |from: usize, index: usize| bench.weights.view(from + index * stride, shape.bytes());
        for turns in TURNS {
            // What runs beside the small kernel, and whether the product waits for both.
            let arm = |small: bool, ahead: Option<(usize, usize)>, product: bool, wait: bool| {
                let (kernel, input, output) = (&kernel, &input, &output);
                move |command: &mut Command| {
                    for index in 0..MATRICES {
                        if small {
                            command.dispatch(&bench.small, &[&bench.sums], &[turns], FEW);
                        }
                        if let Some((from, share)) = ahead {
                            let length = shape.bytes() * share / 4 / READ_BYTES * READ_BYTES;
                            bench.read(command, &matrix(from, index)?.part(0, length)?);
                        }
                        if wait {
                            command.barrier();
                        }
                        if product {
                            let rows = |view, stride| Rows { view, stride };
                            kernel.encode(
                                command,
                                shape,
                                &matrix(0, index)?,
                                rows(input, shape.inputs),
                                rows(output, shape.outputs),
                                None,
                                1,
                            );
                        }
                        command.barrier();
                    }
                    Ok(())
                }
            };
            let mut arms: Vec<Arm<'_>> = vec![
                (
                    "small, then product".into(),
                    Box::new(arm(true, None, true, true)),
                ),
                (
                    "the same again".into(),
                    Box::new(arm(true, None, true, true)),
                ),
                (
                    "small alone".into(),
                    Box::new(arm(true, None, false, false)),
                ),
                (
                    "product alone".into(),
                    Box::new(arm(false, None, true, false)),
                ),
                (
                    "both at once".into(),
                    Box::new(arm(true, None, true, false)),
                ),
            ];
            for share in SHARES {
                arms.push((
                    format!("{share}/4 of the weights beside the small one"),
                    Box::new(arm(true, Some((0, share)), true, true)),
                ));
                arms.push((
                    format!("{share}/4 of other weights beside it"),
                    Box::new(arm(true, Some((half, share)), true, true)),
                ));
            }
            for ((name, _), [middle, least, most]) in arms.iter().zip(bench.rounds(&arms, rounds)?)
            {
                println!(
                    "{:?}-{}-{}\t{turns}\t{name}\t{middle:.4}\t{least:.4}\t{most:.4}",
                    shape.format, shape.inputs, shape.outputs
                );
            }
        }
    }
    Ok(())
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let rounds: usize = std::env::args()
        .nth(1)
        .map_or(Ok(8), |rounds| rounds.parse())?;
    if rounds == 0 {
        return Err("Give at least one round".into());
    }
    let device = Device::open()?;
    let half = (MATRICES * PRODUCTS[0].bytes().next_multiple_of(READ_BYTES))
        .max(COMMAND)
        .next_multiple_of(READ_BYTES);
    // Any numbers without the exponent of infinity do as weights.
    let mut state = 99_u64;
    let words: Vec<u64> = (0..2 * half / 8)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state ^ state >> 29) & 0xBBFF_BBFF_BBFF_BBFF
        })
        .collect();
    let library = device.library(SOURCE, &[])?;
    let bench = Bench {
        read: library.pipeline("read_span", 256)?,
        small: library.pipeline("small", 256)?,
        weights: device.buffer_of(&words)?,
        sums: device.buffer(256 * FEW * 4)?.whole(),
        scrub: device.buffer(SCRUB)?.whole(),
        device,
    };
    drop(words);
    println!(
        "# {}, {rounds} rounds, GPU ms of a command",
        bench.device.name()
    );
    cache(&bench, rounds)?;
    Ok(ahead(&bench, rounds)?)
}
