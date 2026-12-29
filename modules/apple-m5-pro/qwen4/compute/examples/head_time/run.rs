use lwie_qwen4_metal::dense::{Layout, Part, Weights};
use lwie_qwen4_metal::dense_product::{
    prepare, Choice, DenseProducts, Kernel, Rows, Shape, MOST_ROWS,
};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::metal::{footprint, Device, Pipeline, Running, View, HARDWARE};
use lwie_qwen4_metal::output::penalties::{History, Penalize, Penalties, Stored};
use lwie_qwen4_metal::output::sampler::{draw, Settings, Uniforms};
use lwie_qwen4_metal::output::{best_of, Selection, MOST_KEPT};
use lwie_qwen4_metal::qwen4;
use std::collections::HashMap;
use std::error::Error;
use std::hint::black_box;
use std::io;
use std::path::Path;
use std::time::Instant;

const PASSES: [usize; 5] = [1, 2, 4, 8, 16];
/// Times of a visit after its unmeasured command. The visit is their median.
const REPEATS: usize = 3;
/// Bytes read before each command, so that the head comes from memory.
const SCRUB: usize = 64 << 20;
const ROUNDS: usize = 24;
/// Different tokens of the text that the penalties read.
const LISTED: [u32; 2] = [4096, 50_000];
const KEEP: usize = Settings::LAUNCH.top_k;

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

#[derive(Debug, Clone, Copy)]
enum Arm {
    /// Only the read that comes before every arm.
    Nothing,
    /// Scores with the whole matrix and the best 20. `skip_time` times the engine's head.
    Head,
    /// The same again, for the noise.
    Again,
    Scores,
    /// The scores in registers, and in the matrix units, whatever the module takes.
    Registers,
    Matrix,
    /// The scores with one choice of the screen.
    Own(Choice),
    /// The selection alone, over scores that are already there: the tokens it
    /// keeps and the SIMD groups of its first kernel.
    Select(usize, usize),
    /// The selection of 128 and the weight of the vocabulary, for top_k 0.
    Whole,
    /// The change of the scores by penalties, over a text with this many of `LISTED`.
    Penalize(usize),
    /// Each of its two kernels alone.
    Blocks,
    Tokens,
    Read,
}

const ARMS: [Arm; 18] = [
    Arm::Nothing,
    Arm::Head,
    Arm::Again,
    Arm::Scores,
    Arm::Registers,
    Arm::Matrix,
    Arm::Blocks,
    Arm::Tokens,
    Arm::Select(KEEP, 4),
    Arm::Select(KEEP, 2),
    Arm::Select(KEEP, 8),
    Arm::Select(64, 4),
    Arm::Select(65, 4),
    Arm::Select(MOST_KEPT, 4),
    Arm::Whole,
    Arm::Penalize(0),
    Arm::Penalize(1),
    Arm::Read,
];

impl Arm {
    fn name(self) -> String {
        match self {
            Self::Own(Choice {
                matrix,
                simds,
                parts,
                spread,
                ahead,
                ..
            }) => format!(
                "{}-{simds}-{parts}{}{}",
                if matrix { "matrix" } else { "lanes" },
                if spread { "-spread" } else { "" },
                if ahead > 0 {
                    format!("-ahead{ahead}")
                } else {
                    String::new()
                },
            ),
            arm => format!("{arm:?}"),
        }
    }
}

struct Bench {
    device: Device,
    weights: Weights,
    matrix: View,
    products: DenseProducts,
    /// In registers and in the matrix units, for 1, 2, 4, 8 and 16 rows.
    units: [Vec<Kernel>; 2],
    /// By the SIMD groups of the first kernel: 2, 4 and 8.
    selections: [Selection; 3],
    screened: HashMap<(Choice, usize), Kernel>,
    read: Pipeline,
    shape: Shape,
    hidden: View,
    scores: View,
    /// Where the arms of the whole head write.
    whole: View,
    /// Where the arms of one unit write.
    made: View,
    best: View,
    /// The weight of the vocabulary in each row.
    sums: View,
    penalize: Penalize,
    penalized: [Stored; LISTED.len()],
    scrubbed: usize,
}

impl Bench {
    /// GPU milliseconds of one command. The read before the arm is part of it, or
    /// with `alone` a command of its own.
    fn command(&mut self, arm: Arm, rows: usize, alone: bool) -> io::Result<f64> {
        let embedding = self.weights.buffer(Part::Embedding);
        let span = embedding.view(self.scrubbed, SCRUB)?;
        self.scrubbed = (self.scrubbed + SCRUB) % (embedding.length() / SCRUB * SCRUB);
        let mut command = self.device.command()?;
        // In the same command, as in a pass: a head with a command of its own takes
        // about 0.2 ms more (QWEN4-31).
        command.dispatch(
            &self.read,
            &[&span, &self.best],
            &[(SCRUB / 16) as u32],
            SCRUB / READ_BYTES,
        );
        let earlier = if alone {
            Some(std::mem::replace(&mut command, self.device.command()?).commit())
        } else {
            command.barrier();
            None
        };
        let hidden = Rows {
            view: &self.hidden,
            stride: self.shape.inputs,
        };
        let scores = Rows {
            view: &self.scores,
            stride: self.shape.outputs,
        };
        let whole = Rows {
            view: &self.whole,
            ..scores
        };
        match arm {
            Arm::Nothing => {}
            Arm::Head | Arm::Again => {
                self.products
                    .encode(&mut command, self.shape, &self.matrix, hidden, whole, rows);
                command.barrier();
                self.selections[1].encode(&mut command, whole, None, KEEP, &self.best, rows);
            }
            Arm::Scores => {
                self.products
                    .encode(&mut command, self.shape, &self.matrix, hidden, whole, rows)
            }
            Arm::Registers | Arm::Matrix => {
                let kernel =
                    &self.units[usize::from(matches!(arm, Arm::Matrix))][rows.ilog2() as usize];
                kernel.encode(
                    &mut command,
                    self.shape,
                    &self.matrix,
                    hidden,
                    Rows {
                        view: &self.made,
                        ..scores
                    },
                    None,
                    rows,
                );
            }
            Arm::Own(choice) => {
                self.screened[&(choice, rows)].encode(
                    &mut command,
                    self.shape,
                    &self.matrix,
                    hidden,
                    Rows {
                        view: &self.made,
                        ..scores
                    },
                    None,
                    rows,
                );
            }
            Arm::Blocks => self.selections[1].encode_blocks(&mut command, scores, None, rows),
            // The keys are those of the last selection, which any scores give.
            Arm::Tokens => {
                self.selections[1].encode_tokens(&mut command, scores, None, KEEP, &self.best, rows)
            }
            Arm::Select(keep, simds) => {
                self.selections[simds.ilog2() as usize - 1].encode(
                    &mut command,
                    scores,
                    None,
                    keep,
                    &self.best,
                    rows,
                );
            }
            Arm::Whole => {
                self.selections[1].encode(&mut command, scores, None, MOST_KEPT, &self.best, rows);
                self.selections[1].encode_whole(&mut command, scores, None, 1.0, &self.sums, rows);
            }
            Arm::Penalize(list) => self.penalize.encode(
                &mut command,
                Rows {
                    view: &self.made,
                    ..scores
                },
                &self.penalized[list],
                rows,
            ),
            Arm::Read => {
                let count = self.shape.bytes() / 16;
                command.dispatch(
                    &self.read,
                    &[&self.matrix, &self.best],
                    &[count as u32],
                    (count * 16).div_ceil(READ_BYTES),
                );
            }
        }
        let times = command.commit().wait()?;
        earlier.map(Running::wait).transpose()?;
        Ok((times.end - times.start) * 1e3)
    }

    fn visit(&mut self, arm: Arm, rows: usize, alone: bool) -> io::Result<f64> {
        self.command(arm, rows, alone)?;
        let mut times = (0..REPEATS)
            .map(|_| self.command(arm, rows, alone))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(median(&mut times))
    }

    /// Every arm in every round, in mirrored orders. One list of times for each arm.
    fn rounds(
        &mut self,
        arms: &[Arm],
        rows: usize,
        alone: bool,
        rounds: usize,
    ) -> io::Result<Vec<Vec<f64>>> {
        let mut times = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            // Another arm starts each pair of rounds, and the second of a pair mirrors the first.
            let mut order: Vec<_> = (0..arms.len()).collect();
            order.rotate_left(round / 2 % arms.len());
            if round % 2 == 1 {
                order.reverse();
            }
            for arm in order {
                times[arm].push(self.visit(arms[arm], rows, alone)?);
            }
        }
        Ok(times)
    }

    /// Every choice of the matrix units for the product, after the read of the same
    /// command and in a command of its own.
    fn screen(&mut self) -> Result<(), Box<dyn Error>> {
        let groups = [
            (4, 1),
            (4, 2),
            (4, 4),
            (8, 1),
            (8, 2),
            (8, 4),
            (8, 8),
            (16, 8),
            (16, 16),
        ];
        let choices: Vec<_> = groups
            .iter()
            .flat_map(|&(simds, parts)| {
                [
                    Choice::units(simds, parts),
                    Choice::units(simds, parts).spread(),
                ]
            })
            .filter(|choice| choice.valid(self.shape) && !(choice.spread && choice.parts == 1))
            .collect();
        println!("rows\torder\tarm\tms\tleast\tmost\tagainst_module\tleast\tmost");
        for rows in [4, 8, 16] {
            let choices: Vec<_> = choices
                .iter()
                .copied()
                .filter(|choice| choice.fits(self.shape, rows))
                .collect();
            for &choice in &choices {
                self.screened.insert(
                    (choice, rows),
                    Kernel::new(&self.device, self.shape, choice, rows, false)?,
                );
            }
            // `Matrix` repeats the choice of the module, for the noise.
            let arms: Vec<_> = [Arm::Nothing, Arm::Scores, Arm::Matrix]
                .into_iter()
                .chain(choices.into_iter().map(Arm::Own))
                .collect();
            for alone in [false, true] {
                let mut times = self.rounds(&arms, rows, alone, ROUNDS)?;
                if alone {
                    // The read has a command of its own, and there is nothing to take off.
                    times[0].fill(0.0);
                }
                print(
                    &format!("{rows}\t{}", if alone { "alone" } else { "after" }),
                    &arms,
                    times,
                );
            }
        }
        Ok(())
    }
}

/// One line for each arm. `arms` starts with `Nothing` and the arm to compare with.
fn print(name: &str, arms: &[Arm], times: Vec<Vec<f64>>) {
    let (nothing, first) = (times[0].clone(), times[1].clone());
    for (arm, mut times) in arms.iter().zip(times) {
        times
            .iter_mut()
            .zip(&nothing)
            .for_each(|(time, nothing)| *time -= nothing);
        let mut differences: Vec<_> = times
            .iter()
            .zip(first.iter().zip(&nothing))
            .map(|(time, (first, nothing))| time - (first - nothing))
            .collect();
        let (difference, time) = (median(&mut differences), median(&mut times));
        println!(
            "{name}\t{}\t{time:.4}\t{:.4}\t{:.4}\t{difference:+.4}\t{:+.4}\t{:+.4}",
            arm.name(),
            times[0],
            times[times.len() - 1],
            differences[0],
            differences[differences.len() - 1],
        );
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

/// Median microseconds of `work` over 101 runs.
fn on_the_host(mut work: impl FnMut()) -> f64 {
    let mut times: Vec<_> = (0..101)
        .map(|_| {
            let start = Instant::now();
            work();
            start.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    median(&mut times)
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let (path, screen) = match arguments.as_slice() {
        [path] => (path, false),
        [path, mode] if mode == "screen" => (path, true),
        _ => return Err("Pass the first file of the model and optionally the word screen".into()),
    };
    let directory = gguf::open(Path::new(path))?;
    let model = qwen4::bind(&directory)?;
    let (device, files) = (Device::open()?, ModelFiles::open(&directory)?);
    if device.name() != HARDWARE {
        return Err(format!(
            "The timing is for {HARDWARE}, and this is {}",
            device.name()
        )
        .into());
    }
    let weights = Weights::load(&device, &files, &Layout::new(&model.trunk))?;
    let tensor = model.trunk.output;
    // SAFETY: nothing else uses the weights yet.
    unsafe { prepare(&weights, &[tensor])? };
    let shape = Shape::of(tensor);

    // The work does not depend on the values. Rows without order repeat none.
    let uniforms = Uniforms::new(1);
    let hidden: Vec<f32> = (0..(MOST_ROWS * shape.inputs) as u32)
        .map(|at| uniforms.at(at, 0) as f32 * 2.0 - 1.0)
        .collect();
    let compile = |matrix| {
        PASSES
            .iter()
            .map(|&rows| {
                // The choice of the module where it takes this unit, and else the one of the
                // nearest size that does.
                let choice = Choice::new(shape, if matrix { rows.max(4) } else { rows.min(2) });
                assert_eq!(
                    choice.matrix, matrix,
                    "The module takes another unit for {rows} rows"
                );
                Kernel::new(&device, shape, choice, rows, false)
            })
            .collect::<io::Result<Vec<_>>>()
    };
    // So near 1 that thousands of commands leave the scores ordinary numbers.
    let penalties = Penalties {
        repetition: 1.0001,
        ..Penalties::NONE
    };
    let penalized = |listed: u32| -> io::Result<Stored> {
        // Spread over the vocabulary.
        let text: Vec<u32> = (0..listed)
            .map(|id| id * (shape.outputs as u32 / listed))
            .collect();
        let mut stored = Stored::new(&device, History::new(penalties, &text), shape.outputs)?;
        // SAFETY: no command runs.
        unsafe { stored.place(vec![Vec::new(); MOST_ROWS]) };
        Ok(stored)
    };
    let penalized = [penalized(LISTED[0])?, penalized(LISTED[1])?];
    let mut bench = Bench {
        matrix: weights.view(tensor)?.clone(),
        products: DenseProducts::new(&device, &[(shape, false)])?,
        units: [compile(false)?, compile(true)?],
        screened: HashMap::new(),
        selections: [
            Selection::compile(&device, shape.outputs, MOST_ROWS, 2)?,
            Selection::compile(&device, shape.outputs, MOST_ROWS, 4)?,
            Selection::compile(&device, shape.outputs, MOST_ROWS, 8)?,
        ],
        read: device.library(READ, &[])?.pipeline("read_span", 256)?,
        hidden: device.buffer_of(&hidden)?.whole(),
        scores: device
            .buffer(MOST_ROWS * shape.outputs * size_of::<f32>())?
            .whole(),
        whole: device
            .buffer(MOST_ROWS * shape.outputs * size_of::<f32>())?
            .whole(),
        made: device
            .buffer(MOST_ROWS * shape.outputs * size_of::<f32>())?
            .whole(),
        best: device
            .buffer(Selection::bytes(MOST_KEPT, MOST_ROWS).max(4096))?
            .whole(),
        sums: device.buffer(MOST_ROWS * 4)?.whole(),
        penalize: Penalize::new(&device)?,
        penalized,
        scrubbed: 0,
        shape,
        device,
        weights,
    };
    // Real scores for the selection alone, and its keys for `Tokens`.
    bench.command(Arm::Scores, MOST_ROWS, false)?;
    for row in 0..MOST_ROWS {
        // SAFETY: the command has ended, and nothing uses either buffer.
        unsafe {
            bench.scores.write(
                row * shape.outputs,
                &bench.whole.read::<f32>(row * shape.outputs, shape.outputs),
            )
        };
    }
    bench.command(Arm::Blocks, MOST_ROWS, false)?;
    if screen {
        return bench.screen();
    }

    println!("rows\tarm\tms\tleast\tmost\tagainst_head\tleast\tmost");
    for rows in PASSES {
        let times = bench.rounds(&ARMS, rows, false, ROUNDS)?;
        print(&format!("{rows}"), &ARMS, times);
    }

    // SAFETY: every command has ended.
    let scores = unsafe { bench.whole.read::<f32>(0, shape.outputs) };
    let best = best_of(&scores, None, KEEP);
    let mut position = 0;
    let sampler = on_the_host(|| {
        for _ in 0..MOST_ROWS {
            position += 1;
            black_box(draw(
                &Settings::LAUNCH
                    .odds(black_box(&best))
                    .expect("the scores are finite"),
                uniforms.at(position, 0),
            ));
        }
    });
    let all = Settings {
        top_k: 0,
        ..Settings::LAUNCH
    };
    let slow = on_the_host(|| {
        black_box(
            all.odds(&best_of(black_box(&scores), None, scores.len()))
                .expect("the scores are finite"),
        );
    });
    let uncut = Settings { top_p: 1.0, ..all };
    let most = best_of(&scores, None, MOST_KEPT);
    let other = on_the_host(|| {
        black_box(
            uncut
                .odds_with_one_other(&most, black_box(&scores), 0.5)
                .expect("the scores are finite"),
        );
    });
    println!("# sampler {sampler:.2} us for {MOST_ROWS} rows, whole vocabulary on the CPU {slow:.0} us for one, one other token {other:.0} us");
    println!("# footprint {}", footprint()?);
    Ok(())
}
