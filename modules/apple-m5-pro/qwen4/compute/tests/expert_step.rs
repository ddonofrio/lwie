//! The expert step against the scalar reference, on any Mac with Apple silicon.
//! GitHub's Mac runs every form, but no product in the matrix units, which only the
//! M5 Pro has. A change to those needs a run on the Mac mini.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/qwen4.rs"]
mod fixture;

use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::expert::MATRICES;
use lwie_qwen4_metal::expert_step::{
    Chain, Chaining, Conversion, ExpertStep, Finished, Form, Guesses, Matrices, Mechanism,
    Operands, Options, Output, Pass, Sharing,
};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, ABSENT, STAGED};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::{self, Directory, Tensor};
use lwie_qwen4_metal::metal::{Device, View, HARDWARE};
use lwie_qwen4_metal::qwen4;
use lwie_qwen4_metal::reference::{Config, ExpertsOutput, Reference};
use std::fs::OpenOptions;
use std::io;
use std::os::unix::fs::FileExt;

const BLOCKS: [usize; 2] = [0, 39];
const ROWS: [usize; 5] = [1, 2, 5, 8, 16];
const WIDTH: usize = 2048;
/// Experts that the router of a block prefers. The weights of the others are zero.
const PREFERRED: usize = 32;
const SLOTS: usize = 256;

struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Between -1 and 1.
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// Stored blocks with any codes and with scales of a usual size.
    fn blocks(&mut self, format: Format, values: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for _ in 0..values / format.block_values() {
            let start = bytes.len();
            bytes.extend((0..format.block_bytes()).map(|_| (self.next() >> 20) as u8));
            // The other formats multiply their scale by codes of six bits, and Q8_0 does not.
            // With equal scales the shared expert would vanish beside the chosen ones.
            let scale = if format == Format::Q8_0 {
                0x2400
            } else {
                0x1000
            };
            bytes[start..start + 2]
                .copy_from_slice(&(scale + (self.next() as u16 & 0xFFF)).to_le_bytes());
            if format == Format::Q4_K {
                bytes[start + 2..start + 4]
                    .copy_from_slice(&(0x2000 | self.next() as u16 & 0xFFF).to_le_bytes());
            }
        }
        bytes
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Writes weights for the step of two blocks into the holes of the model.
fn write_weights(directory: &Directory, model: &qwen4::ModelLayout<'_>, numbers: &mut Numbers) {
    let write = |tensor: &Tensor, start: usize, bytes: &[u8]| {
        let file = OpenOptions::new()
            .write(true)
            .open(&directory.parts[tensor.part].path)
            .unwrap();
        file.write_all_at(bytes, tensor.offset + start as u64)
            .unwrap();
    };
    for block in BLOCKS {
        let experts = &model.trunk.layers[block].experts;
        let mut router = Vec::new();
        let mut preferred = Vec::new();
        for expert in 0..256 {
            let size = if (expert * 37 + block) % 256 < PREFERRED {
                0.05
            } else {
                0.0001
            };
            router.extend((0..WIDTH).map(|_| numbers.value() * size));
            if size < 0.01 {
                continue;
            }
            // Every fourth one has the scores of the one before, and the lower number goes first.
            if let Some(&twin) = preferred.last().filter(|_| preferred.len() % 4 == 3) {
                router.copy_within(twin * WIDTH..(twin + 1) * WIDTH, expert * WIDTH);
            }
            preferred.push(expert);
            for (tensor, matrix) in [experts.gate, experts.up, experts.down]
                .into_iter()
                .zip(MATRICES)
            {
                write(
                    tensor,
                    expert * matrix.bytes(),
                    &numbers.blocks(matrix.format, matrix.inputs * matrix.rows),
                );
            }
        }
        write(experts.router, 0, &bytes(&router));
        write(
            experts.shared_router,
            0,
            &bytes(
                &(0..WIDTH)
                    .map(|_| numbers.value() * 0.01)
                    .collect::<Vec<_>>(),
            ),
        );
        for tensor in [experts.shared_gate, experts.shared_up, experts.shared_down] {
            write(tensor, 0, &numbers.blocks(Format::Q8_0, WIDTH * 512));
        }
    }
}

const STREAM_WEIGHTS: [f32; 4] = [1.0, 0.5, 0.0, -2.0];

/// A pass of the two blocks, each with its own rows.
struct Case {
    rows: usize,
    inputs: Vec<Vec<f32>>,
    expected: Vec<ExpertsOutput>,
}

struct Bench<'a> {
    device: &'a Device,
    matrices: Vec<Matrices>,
    /// The output of each block. A chain can hold both forms.
    outputs: [Output; 2],
}

impl Bench<'_> {
    fn run(
        &self,
        step: &mut ExpertStep,
        store: &mut Slots,
        case: &Case,
        mechanism: Mechanism,
    ) -> io::Result<(Finished, Vec<View>)> {
        self.pass(step, store, case, mechanism, true)
    }

    /// Starts from zero in the streams, whose weights differ. Without `route` it
    /// takes the routes that the pass before has left.
    fn pass(
        &self,
        step: &mut ExpertStep,
        store: &mut Slots,
        case: &Case,
        mechanism: Mechanism,
        route: bool,
    ) -> io::Result<(Finished, Vec<View>)> {
        let mut streams = Vec::new();
        // SAFETY: every chain ends in this call, and nothing else uses the store.
        unsafe {
            let mut chain: Chain = step.begin(
                Pass {
                    rows: case.rows,
                    session: 0,
                    token: 0,
                },
                mechanism,
            )?;
            for (index, block) in BLOCKS.into_iter().enumerate() {
                let input = self.device.buffer_of(&case.inputs[index])?.whole();
                let stream_weights = self
                    .device
                    .buffer_of(&STREAM_WEIGHTS.repeat(case.rows))?
                    .whole();
                let output = self.device.buffer(case.rows * 4 * WIDTH * 4)?.whole();
                let operands = Operands {
                    input: &input,
                    stream_weights: &stream_weights,
                    streams: &output,
                    output: self.outputs[index],
                };
                if route {
                    step.encode(&mut chain, store, block, &self.matrices[index], operands)?;
                } else {
                    step.encode_again(&mut chain, store, block, &self.matrices[index], operands);
                }
                chain.command().barrier();
                streams.push(output);
            }
            let finished = step.finish(chain, store)?;
            for (output, form) in streams.iter_mut().zip(self.outputs) {
                if form == Output::Row {
                    // What the kernel after the step does.
                    let rows = output.read::<f32>(0, case.rows * WIDTH);
                    let added: Vec<f32> = rows
                        .as_chunks::<WIDTH>()
                        .0
                        .iter()
                        .flat_map(|row| {
                            STREAM_WEIGHTS.iter().flat_map(move |weight| {
                                row.iter().map(move |value| 0.0 + weight * value)
                            })
                        })
                        .collect();
                    *output = self.device.buffer_of(&added)?.whole();
                }
            }
            Ok((finished, streams))
        }
    }

    /// `step` holds the routes of these blocks.
    fn check(&self, step: &ExpertStep, held: &[usize], case: &Case, streams: &[View], label: &str) {
        for (index, block) in BLOCKS.into_iter().enumerate() {
            let expected = &case.expected[index];
            if held.contains(&block) {
                // SAFETY: every command has ended.
                let (chosen, weights) = unsafe { step.routes(block, case.rows) };
                assert_eq!(chosen, expected.chosen, "{label}, block {block}");
                let routed: Vec<_> = weights
                    .as_chunks::<9>()
                    .0
                    .iter()
                    .flat_map(|row| &row[..8])
                    .copied()
                    .collect();
                assert!(
                    difference(&expected.weights, &routed).largest <= 1e-5,
                    "{label}, block {block}"
                );
            }
            // SAFETY: every command has ended.
            let found: Vec<f32> = unsafe { streams[index].read(0, case.rows * 4 * WIDTH) };
            for (stream, weight) in STREAM_WEIGHTS.into_iter().enumerate() {
                let part = |row: usize| &found[(row * 4 + stream) * WIDTH..][..WIDTH];
                let found: Vec<_> = (0..case.rows).flat_map(part).copied().collect();
                let expected: Vec<_> = expected.output.iter().map(|value| value * weight).collect();
                let error = difference(&expected, &found).mean;
                assert!(
                    error <= 5e-3,
                    "{label}, block {block}, stream {stream}: {error}"
                );
            }
        }
    }
}

fn bits(case: &Case, streams: &[View]) -> Vec<Vec<u32>> {
    // SAFETY: every command has ended.
    streams
        .iter()
        .map(|streams| unsafe { streams.read(0, case.rows * 4 * WIDTH) })
        .collect()
}

#[test]
fn the_step_agrees_with_the_reference_and_survives_a_failed_read() {
    let files = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&files.first()).unwrap();
    let (model, own) = (
        qwen4::bind(&directory).unwrap(),
        qwen4::bind(&directory).unwrap(),
    );
    let mut numbers = Numbers(84);
    write_weights(&directory, &model, &mut numbers);
    let paths: Vec<_> = directory.parts.iter().map(|part| &part.path).collect();
    let reference = Reference::new(
        Config::supported(&directory).unwrap(),
        own.trunk,
        own.prediction,
        &paths,
    )
    .unwrap();
    let device = Device::open().unwrap();

    let reader = ModelFiles::open(&directory).unwrap();
    let view = |tensor: &Tensor| {
        let mut bytes = vec![0_u8; tensor.bytes as usize];
        reader.read(tensor, 0, &mut bytes).unwrap();
        device.buffer_of(&bytes).unwrap().whole()
    };
    let mut matrices: Vec<Matrices> = BLOCKS
        .map(|block| {
            let experts = &model.trunk.layers[block].experts;
            Matrices {
                router: view(experts.router),
                shared_router: view(experts.shared_router),
                shared_gate: view(experts.shared_gate),
                shared_up: view(experts.shared_up),
                shared_down: view(experts.shared_down),
                next_router: None,
            }
        })
        .into();
    // The second block follows the first one here.
    matrices[0].next_router = Some(matrices[1].router.clone());
    let mut bench = Bench {
        device: &device,
        matrices,
        outputs: [Output::Streams, Output::Row],
    };
    let cases = ROWS.map(|rows| {
        let mut inputs: Vec<Vec<f32>> = BLOCKS
            .iter()
            .map(|_| (0..rows * WIDTH).map(|_| numbers.value()).collect())
            .collect();
        // The rows of the second block are alike, so most of them choose the same experts.
        let first = inputs[1][..WIDTH].to_vec();
        inputs[1]
            .iter_mut()
            .enumerate()
            .skip(WIDTH)
            .for_each(|(at, value)| *value = first[at % WIDTH] + *value / 4.0);
        let expected: Vec<ExpertsOutput> = BLOCKS
            .iter()
            .zip(&inputs)
            .map(|(&block, input)| reference.experts(block, input).unwrap())
            .collect();
        let shared_by = |expert: &u32| {
            expected[1]
                .chosen
                .iter()
                .filter(|other| *other == expert)
                .count()
        };
        assert!(
            rows < 9
                || expected[1]
                    .chosen
                    .iter()
                    .any(|expert| shared_by(expert) > 8),
            "no expert has more than 8 rows"
        );
        Case {
            rows,
            inputs,
            expected,
        }
    });
    let store = || {
        let files = ExpertFiles::open(&directory, &model.trunk, Reading::default()).unwrap();
        let mut store = Slots::new(&device, files, SLOTS, Box::new(Recent::new(SLOTS))).unwrap();
        store.fill(&[]).unwrap();
        store
    };

    let mut arms = vec![Options {
        mechanism: Some(Mechanism::HostStep),
        ..Options::default()
    }];
    let default = ExpertStep::new(&device, &Options::default()).unwrap();
    println!(
        "{}: {:?} {}",
        device.name(),
        default.mechanism(),
        default.reason().unwrap_or("works")
    );
    assert!(
        device.name() != HARDWARE || default.mechanism() == Mechanism::Spin,
        "{:?}",
        default.reason()
    );
    if default.mechanism() == Mechanism::Spin {
        arms.push(Options {
            mechanism: Some(Mechanism::Spin),
            ..Options::default()
        });
    }
    let (apart, first, forms) = (arms.clone(), arms.clone(), arms.clone());
    arms.extend(apart.into_iter().map(|options| Options {
        joined: false,
        ..options
    }));
    arms.extend(first.into_iter().map(|options| Options {
        conversion: Conversion::Later,
        ..options
    }));
    for chaining in [Chaining::Never, Chaining::Always] {
        arms.extend(forms.iter().map(|options| Options {
            chaining,
            ..options.clone()
        }));
    }
    // Its bits have to be those of the default.
    arms.extend(forms.iter().map(|options| Options {
        sharing: Sharing::NONE,
        ..options.clone()
    }));
    arms.push(Options {
        joined: false,
        chaining: Chaining::Always,
        ..Options::default()
    });

    for guesses in [Guesses::SameBlock, Guesses::Both] {
        for options in &arms {
            let options = Options {
                guesses,
                scratches: 40,
                ..options.clone()
            };
            let mut step = ExpertStep::new(&device, &options).unwrap();
            for case in &cases {
                let label = format!("{options:?}, {} rows", case.rows);
                let mut store = store();
                // SAFETY: no command uses the store.
                let table = unsafe { store.table().read::<u32>(0, 40 * 256) };
                let mechanism = step.mechanism();
                let (finished, streams) =
                    bench.run(&mut step, &mut store, case, mechanism).unwrap();
                assert!(!finished.stalled, "{label}: the pass is lost");
                bench.check(&step, &BLOCKS, case, &streams, &label);
                for (index, block) in BLOCKS.into_iter().enumerate() {
                    // No block takes an expert of the other out of a store that has just been filled.
                    let absent = |expert: u32| table[block * 256 + expert as usize] == ABSENT;
                    let used = &case.expected[index].chosen;
                    let (order, scores) = reference
                        .best_experts(block, &case.inputs[index], 256)
                        .unwrap();
                    let next = (index == 0 && guesses == Guesses::Both).then(|| {
                        reference
                            .best_experts(BLOCKS[1], &case.inputs[0], 8)
                            .unwrap()
                            .0
                    });
                    // SAFETY: every command has ended.
                    let found = unsafe { step.guesses(block, case.rows, index == 0) };
                    assert_eq!(found.len(), case.rows, "{label}");
                    for (row, guess) in found.iter().enumerate() {
                        let order = &order[row * 256..][..256];
                        let place = order
                            .iter()
                            .position(|&expert| absent(expert) && !used.contains(&expert));
                        assert_eq!(
                            guess.same.map(|(expert, _)| expert),
                            place.map(|at| order[at]),
                            "{label}, block {block}, row {row}"
                        );
                        let near =
                            |found: f32, at: usize| (found - scores[row * 256 + at]).abs() <= 1e-4;
                        assert!(
                            near(guess.last, 7)
                                && place.is_none_or(|at| near(guess.same.unwrap().1, at)),
                            "{label}"
                        );
                        let experts = guess
                            .next
                            .map(|next| next.map(|(expert, _)| expert).to_vec());
                        assert_eq!(
                            experts,
                            next.as_ref().map(|next| next[row * 8..][..8].to_vec()),
                            "{label}, row {row}"
                        );
                    }
                }
            }
        }
    }

    let mut most = 0;
    // The bits of each case, which are the same for every form that converts first.
    let mut alike: Vec<Option<Vec<Vec<u32>>>> = vec![None; cases.len()];
    for options in &arms {
        let mut step = ExpertStep::new(
            &device,
            &Options {
                scratches: 40,
                ..options.clone()
            },
        )
        .unwrap();
        let mechanism = step.mechanism();
        // The widest pass comes first in one order, and misses more than one turn reads.
        for order in [[0, 1, 2, 3, 4], [4, 3, 2, 1, 0]] {
            let mut store = store();
            for index in order {
                let case = &cases[index];
                let label = format!("{options:?}, {} rows", case.rows);
                let read = store.counters().read;
                let (finished, streams) =
                    bench.run(&mut step, &mut store, case, mechanism).unwrap();
                assert!(!finished.stalled, "{label}");
                assert_eq!(
                    store.counters().read - read,
                    finished.reads as u64,
                    "{label}"
                );
                most = most.max(finished.reads);
                bench.check(&step, &BLOCKS, case, &streams, &label);
                let before = bits(case, &streams);
                // Each block takes both forms in turn, with the same bits.
                bench.outputs.reverse();
                let (again, streams) = bench.run(&mut step, &mut store, case, mechanism).unwrap();
                assert_eq!((again.reads, again.waits), (0, 0), "{label}");
                bench.check(&step, &BLOCKS, case, &streams, &label);
                if options.conversion == Conversion::First {
                    assert!(
                        before == bits(case, &streams),
                        "{label}: other bits once the store has the experts"
                    );
                    if options.chaining != Chaining::Never {
                        assert!(
                            *alike[index].get_or_insert_with(|| before.clone()) == before,
                            "{label}: other bits than another form"
                        );
                    }
                }
                let (_, streams) = bench
                    .pass(&mut step, &mut store, case, mechanism, false)
                    .unwrap();
                bench.check(
                    &step,
                    &BLOCKS,
                    case,
                    &streams,
                    &format!("{label}, the passes alone"),
                );
            }
        }
        // A step that waits can also run a pass with host steps, and one scratch serves every block.
        let mut step = ExpertStep::new(&device, options).unwrap();
        let (_, streams) = bench
            .run(&mut step, &mut store(), &cases[3], Mechanism::HostStep)
            .unwrap();
        bench.check(&step, &BLOCKS[1..], &cases[3], &streams, "host step");
    }
    // The forms that change no arithmetic keep the bits, with the experts missing and there.
    let quiet = Form {
        narrow: true,
        ahead: true,
        ..Form::PLAIN
    };
    let usual = Form::default();
    let first = arms.iter().rfind(|options| {
        options.joined
            && options.chaining == Chaining::Resident
            && options.conversion == Conversion::First
    });
    let changed = [
        (Conversion::First, Chaining::Resident),
        (Conversion::Later, Chaining::Always),
        (Conversion::First, Chaining::Always),
    ];
    for (conversion, chaining) in changed {
        let options = Options {
            conversion,
            chaining,
            ..first.unwrap().clone()
        };
        let longer = Form {
            short_route: false,
            ..usual
        };
        let forms = [
            Form::PLAIN,
            quiet,
            longer,
            usual,
            Form {
                rounded: false,
                ..usual
            },
        ];
        let mut expected: Vec<Vec<Vec<u32>>> = Vec::new();
        for form in forms {
            let mut step = ExpertStep::new(
                &device,
                &Options {
                    form,
                    scratches: 40,
                    ..options.clone()
                },
            )
            .unwrap();
            let mechanism = step.mechanism();
            let mut store = store();
            let mut last = None;
            for index in [4, 0, 2, 3, 3] {
                let case = &cases[index];
                let label = format!("{options:?} with {form:?}, {} rows", case.rows);
                let (_, streams) = bench.run(&mut step, &mut store, case, mechanism).unwrap();
                bench.check(&step, &BLOCKS, case, &streams, &label);
                let found = bits(case, &streams);
                if let Some((_, before)) = last
                    .replace((index, found.clone()))
                    .filter(|(before, _)| *before == index)
                {
                    // `Later` computes a missing expert in the order of the file, which adds up in another order.
                    assert!(
                        conversion == Conversion::Later || before == found,
                        "{label}: other bits once the store has the experts"
                    );
                }
                // `quiet` has the bits of `PLAIN`, and the shorter route those of the longer one.
                if form == Form::PLAIN || form == longer {
                    expected.push(found);
                } else if form == quiet || form == usual {
                    assert!(expected.remove(0) == found, "{label}: other bits");
                }
            }
        }
    }
    // A step whose first probe failed waits on the host until a later one passes.
    if default.mechanism() == Mechanism::Spin {
        let mut step = ExpertStep::new(
            &device,
            &Options {
                fails_probe: true,
                scratches: 40,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(
            step.unproven() && step.mechanism() == Mechanism::HostStep && step.reason().is_some()
        );
        let case = &cases[3];
        let (_, streams) = bench
            .run(&mut step, &mut store(), case, Mechanism::HostStep)
            .unwrap();
        bench.check(&step, &BLOCKS, case, &streams, "before the second probe");
        let before = bits(case, &streams);
        // A probe that has to end at once passes, or leaves the step as it was.
        step.start_probe();
        if step.end_probe().is_none() {
            assert!(
                step.unproven()
                    && step.mechanism() == Mechanism::HostStep
                    && step.reason().is_some()
            );
            step.probe_again().unwrap().unwrap();
        }
        assert!(!step.unproven() && step.mechanism() == Mechanism::Spin && step.reason().is_none());
        let (finished, streams) = bench
            .run(&mut step, &mut store(), case, Mechanism::Spin)
            .unwrap();
        assert!(!finished.stalled);
        bench.check(&step, &BLOCKS, case, &streams, "after the second probe");
        assert!(
            before == bits(case, &streams),
            "other bits after the second probe"
        );
    }
    // The kernels of one block do not look for its missing experts, so the pass is lost.
    if default.mechanism() == Mechanism::Spin {
        for (lost_at, chaining) in BLOCKS
            .into_iter()
            .flat_map(|block| [(block, Chaining::Resident), (block, Chaining::Always)])
        {
            let options = Options {
                loses_at: Some(lost_at),
                chaining,
                scratches: 40,
                ..Options::default()
            };
            let mut step = ExpertStep::new(&device, &options).unwrap();
            for case in &cases {
                let mut store = store();
                let label = format!(
                    "a pass lost at block {lost_at}, {chaining:?}, {} rows",
                    case.rows
                );
                let resident = |store: &Slots| {
                    (0..40 * 256)
                        .filter(|&key| store.expert(key).is_some())
                        .count()
                };
                let full = resident(&store);
                let (lost, _) = bench
                    .run(&mut step, &mut store, case, Mechanism::Spin)
                    .unwrap();
                assert!(lost.stalled, "{label}");
                // The lost experts have left, and their slots are free.
                let free = full - resident(&store);
                assert!(free > 0, "{label}");
                let mut before = None;
                for mechanism in [Mechanism::HostStep, Mechanism::Spin] {
                    let (again, streams) =
                        bench.run(&mut step, &mut store, case, mechanism).unwrap();
                    assert!(!again.stalled, "{label}, {mechanism:?}");
                    bench.check(
                        &step,
                        &BLOCKS,
                        case,
                        &streams,
                        &format!("{label}, again with {mechanism:?}"),
                    );
                    assert!(
                        before.is_some() || again.reads >= free,
                        "{label}: read {} of {free}",
                        again.reads
                    );
                    assert_eq!(resident(&store), full, "{label}: a slot is gone");
                    // The first of them reads what the lost pass did not keep.
                    let found = bits(case, &streams);
                    assert!(
                        *before.get_or_insert(found.clone()) == found,
                        "{label}: other bits"
                    );
                }
            }
        }
    }

    assert!(
        most > 2 * STAGED,
        "the widest pass missed only {most} experts"
    );

    // The file loses its bytes under a store that is open.
    drop(reference);
    let mut stores: Vec<_> = arms.iter().take(2).map(|_| store()).collect();
    OpenOptions::new()
        .write(true)
        .open(files.first())
        .unwrap()
        .set_len(0)
        .unwrap();
    for (options, store) in arms.iter().zip(&mut stores) {
        let mut step = ExpertStep::new(&device, options).unwrap();
        let mechanism = step.mechanism();
        assert!(
            bench.run(&mut step, store, &cases[3], mechanism).is_err(),
            "{options:?}"
        );
        // Nothing names an expert whose bytes never came.
        // SAFETY: every command has ended.
        let table = unsafe { store.table().read::<u32>(0, 40 * 256) };
        let named = table.iter().filter(|&&slot| slot != ABSENT).count();
        assert!(
            (0..40 * 256).all(|key| (table[key as usize] != ABSENT) == store.expert(key).is_some()),
            "{options:?}"
        );
        assert!(named > 0 && named <= SLOTS, "{options:?}");
    }
}
