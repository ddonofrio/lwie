#[path = "splash.rs"]
mod splash;

use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::decode::{from_bf16, to_bf16};
use lwie_qwen4_metal::expert::{arrange, Layout, MATRICES};
use lwie_qwen4_metal::expert_store::{CHUNK, STAGE_BYTES};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::{footprint, Buffer, Command, Device, Pipeline, View};
use lwie_qwen4_metal::prompt::experts::{Operands, PromptExperts, Stage};
use lwie_qwen4_metal::prompt::{ExpertForm, Part, ROOM};
use lwie_qwen4_metal::qwen4;
use lwie_qwen4_metal::routing::{read, BLOCKS, EXPERTS, USED};
use splash::{Routes, Splash};
use std::error::Error;
use std::io;
use std::path::Path;

const WIDTH: usize = 2048;
const INNER: usize = 512;
const BYTES: usize = EXPERT_BYTES as usize;
/// Of every expert. The shared expert has none, so that a visit leaves nothing for the next.
const WEIGHT: f32 = 0.125;
/// Rows that Splash's product may read past the last.
const SPARE: usize = 31;
/// Multiplications of 16 rows, 32 outputs and 16 inputs that a threadgroup of `PEAK` runs.
const PEAK_PRODUCTS: usize = 4096;

/// Multiplies registers only: what the matrix units do when nothing else holds them.
const PEAK: &str = "
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#if BITS == 8
typedef int8_t ROW; typedef int8_t WEIGHT; typedef int SUM;
#else
typedef bfloat ROW; typedef half WEIGHT; typedef float SUM;
#endif
constant constexpr auto SHAPE = matmul2d_descriptor(ROWS, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
kernel void peak(device const ROW *values [[buffer(0)]], device float *found [[buffer(1)]],
                 constant uint &products [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_simdgroup]]) {
    matmul2d<SHAPE, execution_simdgroup> op;
#if ROWS == 8
    // Such a product takes its rows from memory only.
    threadgroup ROW copy[ROWS * STEP];
    typedef tensor<threadgroup ROW, extents<int, STEP, ROWS>, tensor_inline> Left;
    Left left(copy, extents<int, STEP, ROWS>(), array<int, 2>{1, STEP});
    for (uint e = lane; e < ROWS * STEP; e += 32) copy[e] = values[e];
    simdgroup_barrier(mem_flags::mem_threadgroup);
#else
    auto left = op.template get_left_input_cooperative_tensor<ROW, WEIGHT, SUM>();
    for (uint e = 0; e < STEP / 2; ++e) left[ushort(e)] = values[e + lane];
#endif
    auto right = op.template get_right_input_cooperative_tensor<ROW, WEIGHT, SUM>();
    auto sums = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, SUM>();
    for (uint e = 0; e < 16; ++e) sums[ushort(e)] = SUM(0);
    for (uint e = 0; e < STEP; ++e) right[ushort(e)] = WEIGHT(values[e + lane + 64]);
    for (uint n = 0; n < products; ++n) op.run(left, right, sums);
    float all = 0.0f;
    for (uint e = 0; e < 16; ++e) all += float(sums[ushort(e)]);
    found[group * 32 + lane] = all;
}";

struct Arguments {
    paths: Vec<String>,
    options: Vec<(String, String)>,
}

impl Arguments {
    fn parse() -> Result<Self, String> {
        const KNOWN: [&str; 7] = [
            "--splash", "--forms", "--rows", "--chunks", "--blocks", "--absent", "--rounds",
        ];
        let (mut paths, mut options, mut arguments) =
            (Vec::new(), Vec::new(), std::env::args().skip(1));
        while let Some(argument) = arguments.next() {
            if argument == "--stages" {
                options.push((argument, String::new()));
            } else if KNOWN.contains(&argument.as_str()) {
                let value = arguments
                    .next()
                    .ok_or_else(|| format!("{argument} needs a value"))?;
                options.push((argument, value));
            } else if argument.starts_with("--") {
                return Err(format!(
                    "Unknown option {argument}. Options: {}, --stages",
                    KNOWN.join(", ")
                ));
            } else {
                paths.push(argument);
            }
        }
        if paths.len() < 2 {
            return Err(
                "Pass the first file of the model and at least one folder of recorded routes"
                    .into(),
            );
        }
        Ok(Self { paths, options })
    }

    fn get<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        self.options
            .iter()
            .find(|(own, _)| own == name)
            .map_or(default, |(_, value)| value)
    }

    fn numbers(&self, name: &str, default: &str) -> Result<Vec<usize>, String> {
        self.get(name, default)
            .split(',')
            .map(|value| {
                value
                    .parse()
                    .map_err(|_| format!("{name} takes numbers, not {value}"))
            })
            .collect()
    }
}

/// Splash's kernels over the experts of a block, and the routes of each of its chunks.
struct Other {
    kernels: Splash,
    routes: Vec<Routes>,
}

/// The experts of a block, in slots of the store and in rooms.
struct Block {
    _slots: Vec<Buffer>,
    chunks: View,
    rooms: Vec<View>,
    /// The part of each command, and its room.
    parts: Vec<(Part, Option<usize>)>,
}

impl Block {
    /// With `absent` experts in rooms, spread over the block. As the pass does, a part has
    /// a room of them and the experts of the store with numbers up to its last one.
    fn new(device: &Device, experts: &[Vec<u8>], absent: usize) -> io::Result<Self> {
        let missing: Vec<usize> = (0..EXPERTS)
            .filter(|expert| expert * 167 % EXPERTS < absent)
            .collect();
        let starts = [
            0,
            MATRICES[0].bytes(),
            MATRICES[0].bytes() + MATRICES[1].bytes(),
        ];
        let (mut slots, mut rooms) = (Vec::new(), Vec::new());
        for experts in experts.chunks(CHUNK) {
            let buffer = device.buffer(CHUNK * BYTES)?;
            for (slot, expert) in experts.iter().enumerate() {
                // SAFETY: nothing else has the new memory, here and below.
                unsafe {
                    buffer
                        .whole()
                        .write(slot * BYTES, &arrange(Layout::Tiles, expert)?)
                };
            }
            slots.push(buffer);
        }
        let (mut parts, mut next) = (Vec::new(), 0);
        let stored = |numbers: std::ops::Range<usize>| -> [Option<u32>; EXPERTS] {
            std::array::from_fn(|expert| {
                (numbers.contains(&expert) && !missing.contains(&expert)).then_some(expert as u32)
            })
        };
        for numbers in missing.chunks(ROOM) {
            let room = device.buffer(ROOM * STAGE_BYTES)?.whole();
            for (place, &expert) in numbers.iter().enumerate() {
                // SAFETY: as above.
                unsafe { room.write(place * STAGE_BYTES, &experts[expert]) };
            }
            let end = numbers.last().map_or(next, |last| last + 1);
            let placed: Vec<_> = numbers.iter().map(|&expert| (expert, starts)).collect();
            parts.push((
                Part::new(next == 0, &stored(next..end), &placed),
                Some(rooms.len()),
            ));
            rooms.push(room);
            next = end;
        }
        if next < EXPERTS {
            parts.push((Part::new(next == 0, &stored(next..EXPERTS), &[]), None));
        }
        let addresses = slots
            .iter()
            .map(|buffer| buffer.whole().address())
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            chunks: device.buffer_of(&addresses)?.whole(),
            _slots: slots,
            rooms,
            parts,
        })
    }
}

/// The routes of a chunk of a block, and what its experts leave.
struct Chunk {
    chosen: View,
    output: View,
}

/// Memory that all the chunks and forms use, one after another.
struct Shared {
    input: View,
    weights: View,
    firsts: View,
    routes: View,
    work: View,
    hidden: View,
    outputs: View,
}

enum Arm {
    Form(Box<PromptExperts>),
    /// The product with registers, and the threadgroups that do the work of a group.
    Peak(Pipeline, View, usize),
    /// Splash's products of every block. It has no sort, no list of tiles and no sum.
    Splash,
}

struct Bench<'a> {
    device: &'a Device,
    rows: usize,
    shared: Shared,
    blocks: Vec<Block>,
    /// By block and then by chunk.
    chunks: Vec<Vec<Chunk>>,
    splash: Vec<Other>,
}

impl Bench<'_> {
    fn operands<'b>(&'b self, chunk: &'b Chunk) -> Operands<'b> {
        let Shared {
            input,
            weights,
            firsts,
            routes,
            work,
            hidden,
            outputs,
        } = &self.shared;
        Operands {
            rows: self.rows,
            input,
            chosen: &chunk.chosen,
            weights,
            firsts,
            routes,
            work,
            hidden,
            outputs,
            output: &chunk.output,
        }
    }

    /// One command with every block and chunk, as the pass orders them. Milliseconds.
    fn whole(&self, arm: &Arm) -> io::Result<f64> {
        let mut command = self.device.command()?;
        match arm {
            Arm::Peak(pipeline, found, groups) => {
                command.dispatch(
                    pipeline,
                    &[&self.shared.input, found],
                    &[PEAK_PRODUCTS as u32],
                    *groups,
                );
            }
            Arm::Splash => {
                let Shared {
                    input,
                    hidden,
                    outputs,
                    ..
                } = &self.shared;
                for Other { kernels, routes } in &self.splash {
                    for routes in routes {
                        kernels.encode_inputs(&mut command, input, routes, hidden);
                        command.barrier();
                        kernels.encode_outputs(&mut command, routes, hidden, outputs);
                        command.barrier();
                    }
                }
            }
            Arm::Form(kernels) => {
                for (block, chunks) in self.blocks.iter().zip(&self.chunks) {
                    for chunk in chunks {
                        // The pass sorts beside the shared expert, before the experts of the group.
                        kernels.encode_sort(
                            &mut command,
                            &chunk.chosen,
                            &self.shared.firsts,
                            &self.shared.routes,
                            self.rows,
                        );
                        command.barrier();
                        for (part, room) in &block.parts {
                            let room = room.map(|room| &block.rooms[room]);
                            kernels.encode(
                                &mut command,
                                part,
                                &block.chunks,
                                room,
                                &self.operands(chunk),
                                true,
                            )?;
                            command.barrier();
                        }
                    }
                }
            }
        }
        Ok(command.commit().wait()?.length().as_secs_f64() * 1e3)
    }

    /// Each stage in commands of its own: the sort, the tiles, both products and the sum.
    fn stages(&self, arm: &Arm) -> io::Result<[f64; 5]> {
        let mut times = [0.0; 5];
        let mut run = |stage: usize, encode: &mut dyn FnMut(&mut Command) -> io::Result<()>| {
            let mut command = self.device.command()?;
            encode(&mut command)?;
            times[stage] += command.commit().wait()?.length().as_secs_f64() * 1e3;
            io::Result::Ok(())
        };
        let Shared {
            input,
            hidden,
            outputs,
            ..
        } = &self.shared;
        let kernels = match arm {
            Arm::Form(kernels) => kernels,
            Arm::Peak(..) => return Ok(times),
            Arm::Splash => {
                for Other { kernels, routes } in &self.splash {
                    for routes in routes {
                        run(2, &mut |command| {
                            kernels.encode_inputs(command, input, routes, hidden);
                            Ok(())
                        })?;
                        run(3, &mut |command| {
                            kernels.encode_outputs(command, routes, hidden, outputs);
                            Ok(())
                        })?;
                    }
                }
                return Ok(times);
            }
        };
        for (block, chunks) in self.blocks.iter().zip(&self.chunks) {
            for chunk in chunks {
                let operands = self.operands(chunk);
                run(0, &mut |command| {
                    kernels.encode_sort(
                        command,
                        &chunk.chosen,
                        &self.shared.firsts,
                        &self.shared.routes,
                        self.rows,
                    );
                    Ok(())
                })?;
                for (part, room) in &block.parts {
                    let room = room.map(|room| &block.rooms[room]);
                    for (index, stage) in [Stage::Tiles, Stage::Inputs, Stage::Outputs]
                        .into_iter()
                        .enumerate()
                    {
                        run(1 + index, &mut |command| {
                            kernels.encode_stage(
                                command,
                                stage,
                                part,
                                &block.chunks,
                                room,
                                &operands,
                            )
                        })?;
                    }
                    run(4, &mut |command| {
                        kernels.encode_sum(command, part, &operands);
                        Ok(())
                    })?;
                }
            }
        }
        Ok(times)
    }

    /// The outputs of all the blocks and chunks.
    fn found(&self) -> Vec<f32> {
        // SAFETY: every command has ended.
        self.chunks
            .iter()
            .flatten()
            .flat_map(|chunk| unsafe { chunk.output.read::<f32>(0, self.rows * WIDTH) })
            .collect()
    }

    /// The sums of the last chunk from the outputs that Splash's kernels have left.
    fn summed(&self) -> Vec<f32> {
        let mut sums = vec![0.0; self.rows * WIDTH];
        let order = &self
            .splash
            .last()
            .expect("the arm has its blocks")
            .routes
            .last()
            .expect("and their chunks")
            .order;
        for (place, &route) in order.iter().enumerate() {
            // SAFETY: every command has ended.
            let output = unsafe { self.shared.outputs.read::<u16>(place * WIDTH, WIDTH) };
            let row = &mut sums[route as usize / USED * WIDTH..][..WIDTH];
            row.iter_mut()
                .zip(output)
                .for_each(|(sum, value)| *sum += from_bf16(value) * WEIGHT);
        }
        sums
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

/// The routes of `count` tokens of a block. Shorter recordings follow one another.
fn recorded(folders: &[String], block: usize, count: usize) -> Result<Vec<u16>, Box<dyn Error>> {
    let mut chosen = Vec::new();
    for folder in folders {
        for session in read(Path::new(folder))? {
            for token in 0..session.tokens.len() {
                if chosen.len() == count * USED {
                    return Ok(chosen);
                }
                chosen.extend(session.chosen(token, block));
            }
        }
    }
    if chosen.len() < count * USED {
        return Err(format!(
            "The recordings have {} tokens, and {count} are needed",
            chosen.len() / USED
        )
        .into());
    }
    Ok(chosen)
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse()?;
    let one = |name, default| Ok::<_, String>(arguments.numbers(name, default)?[0]);
    let (rows, count, rounds) = (
        one("--rows", "2048")?,
        one("--chunks", "4")?,
        one("--rounds", "6")?,
    );
    let (blocks, absent) = (
        arguments.numbers("--blocks", "3,20")?,
        arguments.numbers("--absent", "0,128")?,
    );
    if rows == 0
        || rows > 8192
        || count == 0
        || rounds == 0
        || blocks.iter().any(|&block| block >= BLOCKS)
        || absent.iter().any(|&absent| absent > EXPERTS)
    {
        return Err(
            "A chunk has 1 to 8,192 rows, the model 40 blocks, and a block 256 experts".into(),
        );
    }
    let names: Vec<&str> = arguments
        .get("--forms", "copied,pair,peak-16")
        .split(',')
        .collect();
    if names[0] == "splash" || names[0].starts_with("peak") || names[0].starts_with("few-") {
        return Err("The first form is the control, one of ours".into());
    }
    let device = Device::open()?;

    // What the experts of a group multiply, in products of 16 rows, 32 outputs and 16 inputs.
    let work = blocks.len() * count * rows * USED * (3 * WIDTH * INNER);
    let peak = |name: &str| {
        [("peak-", 16, 16), ("peak8-", 8, 16), ("few-", 16, 8)]
            .into_iter()
            .find_map(|(start, bits, height)| {
                Some((bits, height, name.strip_prefix(start)?.to_owned()))
            })
    };
    let forms = names
        .iter()
        .map(|name| {
            Ok(match peak(name) {
                Some((bits, height, step)) => {
                    let step: usize = step.parse()?;
                    let groups = work / (height * 32 * step * PEAK_PRODUCTS);
                    let library = device.library(
                        PEAK,
                        &[
                            ("STEP", step as i64),
                            ("BITS", bits),
                            ("ROWS", height as i64),
                        ],
                    )?;
                    Arm::Peak(
                        library.pipeline("peak", 32)?,
                        device.buffer(groups.max(1) * 128)?.whole(),
                        groups.max(1),
                    )
                }
                None if *name == "splash" => Arm::Splash,
                None => Arm::Form(Box::new(PromptExperts::new(
                    &device,
                    name.parse::<ExpertForm>()?,
                    false,
                )?)),
            })
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;

    let directory = gguf::open(Path::new(&arguments.paths[0]))?;
    let (model, files) = (qwen4::bind(&directory)?, ModelFiles::open(&directory)?);
    let experts = blocks
        .iter()
        .map(|&block| {
            let own = &model.trunk.layers[block].experts;
            (0..EXPERTS)
                .map(|expert| {
                    let mut bytes = vec![0; BYTES];
                    let mut from = 0;
                    for (tensor, matrix) in [own.gate, own.up, own.down].into_iter().zip(MATRICES) {
                        files.read(
                            tensor,
                            (expert * matrix.bytes()) as u64,
                            &mut bytes[from..from + matrix.bytes()],
                        )?;
                        from += matrix.bytes();
                    }
                    Ok(bytes)
                })
                .collect::<io::Result<Vec<_>>>()
        })
        .collect::<io::Result<Vec<_>>>()?;

    let made = |bytes: usize| Ok::<_, io::Error>(device.buffer(bytes)?.whole());
    // Rows of a normed size, the same for every block.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let values: Vec<u16> = (0..(rows + SPARE) * WIDTH)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            to_bf16((state >> 40) as f32 / 8_388_608.0 - 1.0)
        })
        .collect();
    let routes = rows * USED;
    let widest = [1, 2, 4, 8]
        .map(|sets| {
            PromptExperts::work_bytes(
                ExpertForm {
                    sets,
                    ..ExpertForm::COPIED
                },
                rows,
            )
        })
        .into_iter()
        .max();
    let shared = Shared {
        input: device.buffer_of(&values)?.whole(),
        weights: device
            .buffer_of(&[&[WEIGHT; USED][..], &[0.0]].concat().repeat(rows))?
            .whole(),
        firsts: made((EXPERTS + 1) * 4)?,
        routes: made(routes * 2)?,
        work: made(widest.unwrap_or(0))?,
        hidden: made((routes + SPARE) * INNER * 2)?,
        outputs: made(routes * WIDTH * 4)?,
    };
    let chunks = blocks
        .iter()
        .map(|&block| {
            let all = recorded(&arguments.paths[1..], block, rows * count)?;
            Ok(all
                .chunks(rows * USED)
                .map(|chosen| {
                    Ok(Chunk {
                        chosen: device.buffer_of(chosen)?.whole(),
                        output: made(rows * WIDTH * 4)?,
                    })
                })
                .collect::<io::Result<Vec<_>>>()?)
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let mut bench = Bench {
        device: &device,
        rows,
        shared,
        blocks: Vec::new(),
        chunks,
        splash: Vec::new(),
    };
    if names.contains(&"splash") {
        let library = arguments.get("--splash", "");
        bench.splash = experts
            .iter()
            .zip(&bench.chunks)
            .map(|(experts, chunks)| {
                let kernels = Splash::new(&device, library, experts)?;
                let routes = chunks
                    .iter()
                    .map(|chunk| {
                        // SAFETY: no command writes the routes.
                        kernels.routes(&device, &unsafe {
                            chunk.chosen.read::<u16>(0, rows * USED)
                        })
                    })
                    .collect::<io::Result<_>>()?;
                Ok(Other { kernels, routes })
            })
            .collect::<io::Result<_>>()?;
    }

    eprintln!(
        "{}: {} blocks, {count} chunks of {rows} rows, {:.1} GMAC a visit, {rounds} rounds",
        device.name(),
        blocks.len(),
        work as f64 / 1e9
    );
    println!("absent\tform\tms a block and chunk\tfirst visits\tlast visits\tover the first form\tTMAC/s\tdifference\tsort\ttiles\tgate and up\tdown\tsum");
    for &absent in &absent {
        bench.blocks = experts
            .iter()
            .map(|experts| Block::new(&device, experts, absent))
            .collect::<io::Result<_>>()?;
        // The unmeasured visit also compares the outputs with those of the first form.
        let (mut control, mut errors) = (None, Vec::new());
        for arm in &forms {
            let time = bench.whole(arm)?;
            let found = match arm {
                Arm::Form(_) => bench.found(),
                Arm::Splash => bench.summed(),
                Arm::Peak(..) => Vec::new(),
            };
            // The first form's, and of Splash's only the last chunk.
            let control: &Vec<f32> = control.get_or_insert_with(|| found.clone());
            let error = if found.is_empty() {
                0.0
            } else {
                difference(&control[control.len() - found.len()..], &found).mean
            };
            if !time.is_finite() || error > 1e-2 {
                return Err(format!("A form gives other outputs: {error:.1e}").into());
            }
            errors.push(error);
        }
        let mut times = vec![Vec::new(); forms.len()];
        let mut stages = vec![vec![Vec::new(); 5]; forms.len()];
        for round in 0..rounds {
            let mut order: Vec<usize> = (0..forms.len()).collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for index in order {
                times[index].push(bench.whole(&forms[index])?);
                if arguments.options.iter().any(|(name, _)| name == "--stages") {
                    stages[index]
                        .iter_mut()
                        .zip(bench.stages(&forms[index])?)
                        .for_each(|(all, time)| all.push(time));
                }
            }
        }
        let each = (blocks.len() * count) as f64;
        let first = median(times[0].clone());
        for (index, name) in names.iter().enumerate() {
            let whole = median(times[index].clone());
            let (early, late) = times[index].split_at(rounds.div_ceil(2));
            let late = if late.is_empty() { early } else { late };
            let stages: Vec<String> = stages[index]
                .iter()
                .map(|all| {
                    if all.is_empty() {
                        "-".into()
                    } else {
                        format!("{:.3}", median(all.clone()) / each)
                    }
                })
                .collect();
            println!(
                "{absent}\t{name}\t{:.3}\t{:.3}\t{:.3}\t{:+.1}%\t{:.2}\t{:.1e}\t{}",
                whole / each,
                median(early.to_vec()) / each,
                median(late.to_vec()) / each,
                (whole / first - 1.0) * 100.0,
                work as f64 / whole / 1e9,
                errors[index],
                stages.join("\t"),
            );
        }
    }
    eprintln!("{:.2} GB", footprint()? as f64 / 1e9);
    Ok(())
}
