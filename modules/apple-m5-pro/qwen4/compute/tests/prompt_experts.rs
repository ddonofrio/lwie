//! The routed experts of a prompt chunk, form by form, against scalar products. It
//! needs the matrix units, so GitHub's Mac leaves it out.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::decode::{from_bf16, to_bf16, Format};
use lwie_qwen4_metal::expert::{arrange, Layout, MATRICES};
use lwie_qwen4_metal::expert_store::{CHUNK, STAGE_BYTES};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::{Buffer, Device, View, HARDWARE};
use lwie_qwen4_metal::prompt::experts::{Operands, PromptExperts};
use lwie_qwen4_metal::prompt::{Cut, ExpertForm, Part, ROOM};
use lwie_qwen4_metal::routing::{EXPERTS, USED};

const WIDTH: usize = 2048;
const INNER: usize = 512;
/// Experts that the rows choose. The odd ones lie in a room, and the others in slots.
const CHOSEN: usize = 14;
/// Each row takes the first two, so that one expert has tiles of every size.
const ROWS: usize = 150;
const PAGE: usize = 16384;

struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// Blocks of any codes, with scales that keep the products of a normed row near one.
    fn blocks(&mut self, format: Format, bytes: usize) -> Vec<u8> {
        let mut all: Vec<u8> = (0..bytes).map(|_| (self.next() >> 20) as u8).collect();
        for block in all.chunks_exact_mut(format.block_bytes()) {
            let scale = if format == Format::Q4_K {
                0x1000
            } else {
                0x1800
            };
            block[..2].copy_from_slice(&(scale | self.next() as u16 & 0x3FF).to_le_bytes());
            if format == Format::Q4_K {
                block[2..4].copy_from_slice(&(0x2000 | self.next() as u16 & 0x3FF).to_le_bytes());
            }
        }
        all
    }
}

struct Expert {
    file: Vec<u8>,
    /// Gate, up and down.
    weights: [Vec<f32>; 3],
}

impl Expert {
    fn new(numbers: &mut Numbers) -> Self {
        let mut file = Vec::new();
        let weights = MATRICES.map(|matrix| {
            let bytes = numbers.blocks(matrix.format, matrix.bytes());
            let mut values = vec![0.0; matrix.rows * matrix.inputs];
            matrix.format.decode(&bytes, &mut values).unwrap();
            file.extend(bytes);
            values
        });
        assert_eq!(file.len(), EXPERT_BYTES as usize);
        Self { file, weights }
    }

    /// The output of a row, with the roundings of the kernels.
    fn run(&self, row: &[f32]) -> Vec<f32> {
        let product = |matrix: &[f32], input: &[f32]| -> Vec<f32> {
            matrix
                .chunks_exact(input.len())
                .map(|weights| {
                    weights
                        .iter()
                        .zip(input)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum::<f64>() as f32
                })
                .collect()
        };
        let [gate, up, down] = &self.weights;
        let hidden: Vec<f32> = product(gate, row)
            .into_iter()
            .zip(product(up, row))
            .map(|(gate, up)| from_bf16(to_bf16(gate / (1.0 + (-gate).exp()) * up)))
            .collect();
        product(down, &hidden)
    }
}

/// A chunk of rows with their routes, and the experts in a store and in a room.
struct Chunk {
    input: View,
    chosen: View,
    weights: View,
    output: View,
    slots: [Option<u32>; EXPERTS],
    placed: Vec<(usize, [usize; 3])>,
    chunks: View,
    room: View,
    _store: Buffer,
}

const SHARED: f32 = 0.5;

impl Chunk {
    fn new(
        device: &Device,
        experts: &[Expert],
        numbers: &[usize],
        rows: &[f32],
        chosen: &[u16],
        weights: &[f32],
    ) -> Self {
        let store = device.buffer(CHUNK * EXPERT_BYTES as usize).unwrap();
        let room = device.buffer(ROOM * STAGE_BYTES).unwrap().whole();
        let (mut slots, mut placed) = ([None; EXPERTS], Vec::new());
        for (index, (expert, &number)) in experts.iter().zip(numbers).enumerate() {
            // SAFETY: nothing else has the new memory, here and below.
            unsafe {
                if index % 2 == 0 {
                    let slot = CHUNK - 1 - index;
                    store.whole().write(
                        slot * EXPERT_BYTES as usize,
                        &arrange(Layout::Tiles, &expert.file).unwrap(),
                    );
                    slots[number] = Some(slot as u32);
                } else {
                    // The matrices lie a few pages apart, as reads of whole pages leave them.
                    let (at, mut from) = (placed.len(), 0);
                    let starts = std::array::from_fn(|matrix| {
                        let (start, bytes) =
                            (from + matrix * PAGE + 32 * index, MATRICES[matrix].bytes());
                        room.write(at * STAGE_BYTES + start, &expert.file[from..from + bytes]);
                        from += bytes;
                        start
                    });
                    placed.push((number, starts));
                }
            }
        }
        let input: Vec<u16> = rows.iter().map(|&value| to_bf16(value)).collect();
        let addresses = [store.whole().address().unwrap()];
        Self {
            input: device.buffer_of(&input).unwrap().whole(),
            chosen: device.buffer_of(chosen).unwrap().whole(),
            weights: device.buffer_of(weights).unwrap().whole(),
            output: device.buffer(ROWS * WIDTH * 4).unwrap().whole(),
            chunks: device.buffer_of(&addresses).unwrap().whole(),
            slots,
            placed,
            room,
            _store: store,
        }
    }

    /// The output of each route, and the sum of each row. `apart` runs the room in a
    /// part of its own.
    fn run(&self, device: &Device, form: ExpertForm, apart: bool) -> (Vec<f32>, Vec<f32>) {
        let kernels = PromptExperts::new(device, form, false).unwrap();
        let made = |bytes| device.buffer(bytes).unwrap().whole();
        let [firsts, routes, work] = [
            made((EXPERTS + 1) * 4),
            made(ROWS * USED * 2),
            made(PromptExperts::work_bytes(form, ROWS)),
        ];
        let [hidden, outputs] = [
            made(ROWS * USED * INNER * 2),
            made(ROWS * USED * WIDTH * form.output_bytes()),
        ];
        // SAFETY: no command uses it yet.
        unsafe { self.output.write(0, &vec![1.0_f32; ROWS * WIDTH]) };
        let operands = Operands {
            rows: ROWS,
            input: &self.input,
            chosen: &self.chosen,
            weights: &self.weights,
            firsts: &firsts,
            routes: &routes,
            work: &work,
            hidden: &hidden,
            outputs: &outputs,
            output: &self.output,
        };
        let mut command = device.command().unwrap();
        kernels.encode_sort(&mut command, &self.chosen, &firsts, &routes, ROWS);
        command.barrier();
        if apart {
            let parts = [
                (Part::new(true, &self.slots, &[]), None),
                (
                    Part::new(true, &[None; EXPERTS], &self.placed),
                    Some(&self.room),
                ),
            ];
            for (part, room) in &parts {
                kernels
                    .encode(&mut command, part, &self.chunks, *room, &operands, false)
                    .unwrap();
                command.barrier();
            }
            kernels.encode_sum(
                &mut command,
                &Part::new(true, &[Some(0); EXPERTS], &[]),
                &operands,
            );
        } else {
            let part = Part::new(true, &self.slots, &self.placed);
            kernels
                .encode(
                    &mut command,
                    &part,
                    &self.chunks,
                    Some(&self.room),
                    &operands,
                    true,
                )
                .unwrap();
        }
        command.commit().wait().unwrap();
        // SAFETY: the command has ended.
        unsafe {
            let count = ROWS * USED * WIDTH;
            let outputs = if form.rounded {
                outputs
                    .read::<u16>(0, count)
                    .into_iter()
                    .map(from_bf16)
                    .collect()
            } else {
                outputs.read(0, count)
            };
            (outputs, self.output.read(0, ROWS * WIDTH))
        }
    }
}

#[test]
fn every_form_gives_the_scalar_products() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units", device.name());
        return;
    }
    let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15);
    let experts: Vec<_> = (0..CHOSEN).map(|_| Expert::new(&mut numbers)).collect();
    // From the first number to the last one of a block.
    let names: Vec<_> = (0..CHOSEN)
        .map(|index| index * (EXPERTS - 1) / (CHOSEN - 1))
        .collect();
    let rows: Vec<f32> = (0..ROWS * WIDTH)
        .map(|_| from_bf16(to_bf16(numbers.value())))
        .collect();
    let mut own = Vec::new();
    for row in 0..ROWS {
        // The last expert serves one row, and the one before it 17.
        let seldom = [(0, CHOSEN - 1), (17, CHOSEN - 2)]
            .into_iter()
            .filter(|&(rows, _)| row == 0 || row < rows)
            .map(|(_, expert)| expert);
        let mut picked: Vec<usize> = [0, 1].into_iter().chain(seldom).collect();
        while picked.len() < USED {
            let next = 2 + numbers.next() as usize % (CHOSEN - 4);
            if !picked.contains(&next) {
                picked.push(next);
            }
        }
        // The best expert of a row is not the one with the smallest number.
        picked.rotate_left(row % USED);
        own.extend(picked);
    }
    let chosen: Vec<u16> = own.iter().map(|&index| names[index] as u16).collect();
    let weights: Vec<f32> = (0..ROWS)
        .flat_map(|row| {
            (0..USED)
                .map(move |k| 0.05 + (row + k) as f32 * 1e-3)
                .chain([SHARED])
        })
        .collect();
    let chunk = Chunk::new(&device, &experts, &names, &rows, &chosen, &weights);

    let expected: Vec<f32> = own
        .iter()
        .enumerate()
        .flat_map(|(route, &index)| experts[index].run(&rows[route / USED * WIDTH..][..WIDTH]))
        .collect();
    let summed: Vec<f32> = (0..ROWS * WIDTH)
        .map(|at| {
            let (row, column) = (at / WIDTH, at % WIDTH);
            (0..USED)
                .map(|k| {
                    expected[(row * USED + k) * WIDTH + column] * weights[row * (USED + 1) + k]
                })
                .sum::<f32>()
                + SHARED
        })
        .collect();

    let mut report = Report::default();
    let control = chunk.run(&device, ExpertForm::COPIED, false);
    report.compare_rounded("copied, outputs", OUTPUT_LIMIT, &expected, &control.0);
    report.compare_rounded("copied, sums", OUTPUT_LIMIT, &summed, &control.1);
    let rounded: Vec<f32> = control
        .0
        .iter()
        .map(|&value| from_bf16(to_bf16(value)))
        .collect();
    // Every form runs experts of the store and of a room, which lie in the order of the file.
    let pair = ExpertForm::PAIR;
    let forms = [
        (
            "copied, two sets",
            ExpertForm {
                sets: 2,
                ..ExpertForm::COPIED
            },
        ),
        (
            "copied, rounded",
            ExpertForm {
                rounded: true,
                ..ExpertForm::COPIED
            },
        ),
        ("pair", pair),
        (
            "pair, one set",
            ExpertForm {
                sets: 1,
                out_simds: 1,
                out_turns: 2,
                ..pair
            },
        ),
        (
            "pair, four sets",
            ExpertForm {
                sets: 4,
                out_simds: 8,
                out_turns: 1,
                narrow: false,
                ..pair
            },
        ),
        (
            "pair, eight sets",
            ExpertForm {
                sets: 8,
                scales_once: false,
                ..pair
            },
        ),
        ("pair, steps of 32", ExpertForm { step: 32, ..pair }),
        (
            "pair, rounded",
            ExpertForm {
                rounded: true,
                ..pair
            },
        ),
        ("pair, holds 32", ExpertForm { holds: 32, ..pair }),
        (
            "pair, holds 32, scales of gate and up once",
            ExpertForm {
                holds: 32,
                in_scales_once: true,
                ..pair
            },
        ),
        (
            "pair, holds 32, advances",
            ExpertForm {
                holds: 32,
                in_scales_once: true,
                advances: true,
                ..pair
            },
        ),
        (
            "pair, holds 32, advances, wide, four sets",
            ExpertForm {
                holds: 32,
                in_scales_once: true,
                advances: true,
                narrow: false,
                sets: 4,
                ..pair
            },
        ),
        (
            "pair, holds 32, advances, each lane its scales",
            ExpertForm {
                holds: 32,
                scales_once: false,
                advances: true,
                ..pair
            },
        ),
        (
            "both, holds 32, advances",
            ExpertForm {
                cut: Cut::Both,
                holds: 32,
                in_scales_once: true,
                advances: true,
                ..pair
            },
        ),
        (
            "pair, holds 32, advances, rounded",
            ExpertForm {
                holds: 32,
                in_scales_once: true,
                advances: true,
                rounded: true,
                ..pair
            },
        ),
        (
            "pair, holds 32, steps of 32",
            ExpertForm {
                holds: 32,
                step: 32,
                ..pair
            },
        ),
        (
            "pair, holds 64, four sets, wide",
            ExpertForm {
                holds: 64,
                sets: 4,
                narrow: false,
                scales_once: false,
                ..pair
            },
        ),
        (
            "both, holds 32",
            ExpertForm {
                cut: Cut::Both,
                holds: 32,
                ..pair
            },
        ),
        (
            "pair, scales of gate and up once",
            ExpertForm {
                in_scales_once: true,
                ..pair
            },
        ),
        (
            "both, scales of gate and up once",
            ExpertForm {
                cut: Cut::Both,
                in_scales_once: true,
                ..pair
            },
        ),
        (
            "both",
            ExpertForm {
                cut: Cut::Both,
                ..pair
            },
        ),
        (
            "both, four sets, steps of 32, rounded",
            ExpertForm {
                cut: Cut::Both,
                sets: 4,
                step: 32,
                rounded: true,
                ..pair
            },
        ),
    ];
    for (name, form) in forms {
        for apart in [false, true] {
            let (outputs, sums) = chunk.run(&device, form, apart);
            let name = format!("{name}{}", if apart { ", apart" } else { "" });
            if form.step == 32 {
                // The matrix units add 32 products at once, in an order of their own.
                report.compare_rounded(
                    format!("{name}, outputs"),
                    if form.rounded {
                        ROUNDED_LIMIT
                    } else {
                        OUTPUT_LIMIT
                    },
                    &expected,
                    &outputs,
                );
                report.compare_rounded(
                    format!("{name}, sums"),
                    if form.rounded {
                        ROUNDED_LIMIT
                    } else {
                        OUTPUT_LIMIT
                    },
                    &summed,
                    &sums,
                );
                continue;
            }
            report.equal_bits(
                format!("{name}, outputs"),
                if form.rounded { &rounded } else { &control.0 },
                &outputs,
            );
            if form.rounded {
                report.compare_rounded(format!("{name}, sums"), ROUNDED_LIMIT, &control.1, &sums);
            } else {
                report.equal_bits(format!("{name}, sums"), &control.1, &sums);
            }
        }
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}

/// Root mean squares over the size of the values. The weights round to FP16, which
/// moves some hidden values to the next number of BF16.
const OUTPUT_LIMIT: f64 = 2e-3;
/// With outputs of 8 bits.
const ROUNDED_LIMIT: f64 = 3e-3;
