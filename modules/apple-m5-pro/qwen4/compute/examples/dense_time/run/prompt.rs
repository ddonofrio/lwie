//! The products of a prompt chunk of 2,048 rows, beside the peak of the matrix units and
//! beside Splash's kernel for many rows. Every product waits for the one before, as in a
//! chunk. The rate counts products of a weight and a value.

use super::{median, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Decode, Shape};
use lwie_qwen4_metal::metal::{Pipeline, View};
use lwie_qwen4_metal::prompt::product::{Form, Held, Operand, Products, Selection, Staged, Stored};
use std::collections::HashMap;
use std::error::Error;
use std::io;
use std::time::Instant;

const ROWS: usize = 2048;
/// Matrices of a family in one command, so that no weight is in a cache from before.
const MOST: usize = 8;
/// Blocks of a chunk in one command: seven recurrent ones and the first two others.
const BLOCKS: usize = 9;
const COLUMNS: &str =
    "matrices\tarm\tms\tleast\tmost\tof_first\tlower_quarter\tupper_quarter\t1e12_products_per_s";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Arm {
    Own(Form),
    /// The same form over a matrix in the order of the file.
    File(Form),
    /// The same form with its outputs in BF16, as Splash stores them.
    Rounded(Form),
    Splash,
    /// The fastest of LWIE's forms for each family, as the screen found them.
    Picked,
}

impl Arm {
    fn name(self) -> String {
        match self {
            Self::Own(form) => form.name(),
            Self::File(form) => format!("{}-file", form.name()),
            Self::Rounded(form) => format!("{}-bf16", form.name()),
            Self::Splash => "splash".into(),
            Self::Picked => "picked".into(),
        }
    }
}

/// What a prompt runs now, and what could take its place.
fn forms() -> Vec<Form> {
    let staged = Staged::new(48);
    let quick = Staged {
        decode: Decode::Subnormal,
        ..staged
    };
    let mut all: Vec<Form> = [4, 1, 2].map(Form::Sets).to_vec();
    all.extend(
        [
            staged,
            quick,
            Staged { step: 64, ..staged },
            Staged { step: 64, ..quick },
            Staged {
                gather: true,
                ..quick
            },
            Staged {
                step: 64,
                gather: true,
                ..quick
            },
            Staged {
                batch: 32,
                ..staged
            },
            Staged { batch: 32, ..quick },
            Staged {
                batch: 32,
                gather: true,
                ..quick
            },
            Staged {
                batch: 32,
                gather: true,
                simds: 1,
                ..quick
            },
            Staged {
                batch: 32,
                gather: true,
                simds: 4,
                ..quick
            },
            Staged {
                batch: 32,
                gather: true,
                height: 32,
                ..quick
            },
            Staged {
                batch: 32,
                gather: true,
                height: 64,
                ..quick
            },
        ]
        .map(Form::Staged),
    );
    let held = Held {
        decode: Decode::Subnormal,
        ..Held::new(2)
    };
    all.extend(
        [
            Held::new(2),
            held,
            Held { sets: 3, ..held },
            Held { sets: 4, ..held },
            Held { inputs: 64, ..held },
            Held {
                sets: 3,
                inputs: 64,
                ..held
            },
            Held { simds: 2, ..held },
            Held { once: true, ..held },
            Held {
                once: true,
                sets: 3,
                ..held
            },
            Held {
                once: true,
                inputs: 64,
                ..held
            },
            Held {
                direct: true,
                ..held
            },
            Held {
                sets: 3,
                direct: true,
                ..held
            },
            Held {
                sets: 3,
                inputs: 64,
                direct: true,
                ..held
            },
            Held { walk: 4, ..held },
        ]
        .map(Form::Held),
    );
    all
}

/// The forms that also run with outputs in BF16.
fn rounds_too(form: &Form) -> bool {
    match form {
        Form::Sets(sets) => *sets == 4,
        Form::Staged(own) => own.simds == 2 && own.height == 48 && own.decode == Decode::Subnormal,
        Form::Held(own) => {
            own.simds == 1 && own.walk == 2 && !own.direct && own.decode == Decode::Subnormal
        }
    }
}

/// Forms that leave out the decode, or that and the way of the rows from memory.
fn peaks() -> Vec<Form> {
    let staged = Staged::new(48);
    let mut all = Vec::new();
    for own in [
        staged,
        Staged { step: 64, ..staged },
        Staged {
            batch: 32,
            ..staged
        },
        Staged {
            batch: 32,
            gather: true,
            ..staged
        },
    ] {
        all.extend([1, 2].map(|peak| Form::Staged(Staged { peak, ..own })));
    }
    all
}

struct Prompt<'a, 'b> {
    bench: &'a Bench<'b>,
    products: HashMap<Form, Products>,
    splash: HashMap<Format, Pipeline>,
    input: View,
    output: View,
    picked: HashMap<Shape, Arm>,
}

impl Prompt<'_, '_> {
    /// Products of a weight and a value in one command.
    fn work(&self, set: &[usize], arm: Arm) -> f64 {
        set.iter()
            .map(|&at| {
                let shape = self.bench.all[at].shape;
                let shape = if arm == Arm::Splash {
                    super::splash::part(shape).unwrap_or(shape)
                } else {
                    shape
                };
                (shape.inputs * shape.outputs * ROWS) as f64
            })
            .sum()
    }

    /// The products of the first blocks in their order.
    fn chunk(&self) -> Vec<usize> {
        let known = |at: &usize| self.picked.contains_key(&self.bench.all[*at].shape);
        let block = |at: &usize| {
            let name = &self.bench.all[*at].tensor.name;
            name.strip_prefix("blk.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|number| number.parse::<usize>().ok())
        };
        (0..self.bench.all.len())
            .filter(known)
            .filter(|at| block(at).is_some_and(|block| block < BLOCKS))
            .collect()
    }

    /// GPU milliseconds of the products of `set`, one after another.
    fn command(&self, set: &[usize], arm: Arm) -> io::Result<f64> {
        let mut command = self.bench.device.command()?;
        for (index, &at) in set.iter().enumerate() {
            let matrix = &self.bench.all[at];
            if index > 0 {
                command.barrier();
            }
            let arm = if arm == Arm::Picked {
                self.picked[&matrix.shape]
            } else {
                arm
            };
            let (form, arranged, stored) = match arm {
                Arm::Own(form) => (form, true, Stored::Float),
                Arm::File(form) => (form, false, Stored::Float),
                Arm::Rounded(form) => (form, true, Stored::Bfloat),
                Arm::Splash => {
                    let splash = self
                        .bench
                        .splash
                        .as_ref()
                        .expect("the mode loads Splash's kernels");
                    splash.prefill(
                        &mut command,
                        &self.splash[&matrix.shape.format],
                        matrix.tensor,
                        &self.input,
                        &self.output,
                        ROWS,
                    );
                    continue;
                }
                Arm::Picked => unreachable!("the pick is another arm"),
            };
            let weights = if arranged {
                &self.bench.arranged
            } else {
                self.bench
                    .file
                    .as_ref()
                    .expect("the mode loads both orders")
            };
            let operand = Operand {
                shape: matrix.shape,
                view: weights.view(matrix.tensor)?,
                arranged,
            };
            self.products[&form].encode(
                &mut command,
                operand,
                &self.input,
                &self.output,
                stored,
                ROWS,
            );
        }
        let times = command.commit().wait()?;
        Ok((times.end - times.start) * 1e3)
    }

    /// Every arm in every round, in mirrored orders, each after one command that is not
    /// measured. Prints the arms and returns their medians.
    fn compare(
        &self,
        name: &str,
        set: &[usize],
        arms: &[Arm],
        rounds: usize,
    ) -> io::Result<Vec<f64>> {
        let mut times = vec![Vec::new(); arms.len()];
        for round in 0..rounds {
            let mut order: Vec<_> = (0..arms.len()).collect();
            order.rotate_left(round / 2 % arms.len());
            if round % 2 == 1 {
                order.reverse();
            }
            for at in order {
                self.command(set, arms[at])?;
                times[at].push(self.command(set, arms[at])?);
            }
        }
        let first = times[0].clone();
        Ok(arms
            .iter()
            .zip(times)
            .map(|(&arm, mut times)| {
                let mut against: Vec<_> = times
                    .iter()
                    .zip(&first)
                    .map(|(time, first)| time / first)
                    .collect();
                let (middle, time) = (median(&mut against), median(&mut times));
                let quarter = against.len() / 4;
                println!(
                    "{name}\t{}\t{time:.3}\t{:.3}\t{:.3}\t{middle:.4}\t{:.4}\t{:.4}\t{:.2}",
                    arm.name(),
                    times[0],
                    times[times.len() - 1],
                    against[quarter],
                    against[against.len() - 1 - quarter],
                    self.work(set, arm) / time / 1e9,
                );
                time
            })
            .collect())
    }
}

/// Compiles the forms for every family, and makes the rows that all of them multiply.
/// Gives back the families of a prompt.
fn prepare<'a, 'b>(
    bench: &'a Bench<'b>,
    families: Vec<Family>,
    forms: &[Form],
) -> Result<(Prompt<'a, 'b>, Vec<Family>), Box<dyn Error>> {
    let families: Vec<_> = families
        .into_iter()
        // A prompt has another kernel for the router, and it needs the head for one row.
        .filter(|(_, shape, _)| shape.format != Format::F32 && shape.outputs < 200_000)
        .collect();
    let mut state = 1_u64;
    let widest = families
        .iter()
        .map(|(_, shape, _)| shape.inputs)
        .max()
        .ok_or("The model has no matrices")?;
    let halves: Vec<u16> = (0..ROWS * widest)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 40) as f32 / (1 << 23) as f32 - 1.0).to_bits() >> 16) as u16
        })
        .collect();
    let most = families
        .iter()
        .map(|(_, shape, _)| shape.outputs)
        .max()
        .unwrap_or(0);

    let start = Instant::now();
    // Compilations of different forms run at once.
    let (device, wanted) = (&bench.device, &families);
    let products = std::thread::scope(|scope| {
        let workers: Vec<_> = forms
            .iter()
            .map(|&form| {
                scope.spawn(move || {
                    let matrices = wanted.iter().flat_map(|&(_, shape, _)| {
                        let file = matches!(shape.format, Format::Q8_0 | Format::BF16);
                        [Some(true), file.then_some(false)]
                            .into_iter()
                            .flatten()
                            .flat_map(move |arranged| {
                                [Stored::Float, Stored::Bfloat]
                                    .into_iter()
                                    .filter(move |&stored| arranged || stored == Stored::Float)
                                    .map(move |stored| (shape, arranged, stored))
                            })
                    });
                    Ok((form, Products::new(device, form, matrices)?))
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|worker| worker.join().expect("compilation does not panic"))
            .collect::<io::Result<HashMap<_, _>>>()
    })?;
    let splash = bench
        .splash
        .as_ref()
        .ok_or("The mode loads Splash's kernels")?
        .prefill_kernels()?;
    println!(
        "# {} forms compiled in {:.1} s",
        products.len(),
        start.elapsed().as_secs_f64()
    );
    let own = Prompt {
        input: bench.device.buffer_of(&halves)?.whole(),
        output: bench.device.buffer(ROWS * most * 4)?.whole(),
        bench,
        products,
        splash,
        picked: HashMap::new(),
    };
    Ok((own, families))
}

/// The forms that a prompt runs beside Splash's kernels, and nothing else, in a minute.
/// `again` shows the noise. Two more arms ask what the FP32 outputs and the number of SIMD
/// groups cost.
pub fn beside(
    bench: &mut Bench<'_>,
    families: Vec<Family>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    let (mut own, families) = prepare(bench, families, &[Form::BEST, Form::NARROW, Form::OUTPUTS])?;
    println!("{COLUMNS}");
    for (name, shape, set) in &families {
        let usual = Selection::ByMatrix.of(*shape);
        let mut arms = vec![Arm::Own(usual), Arm::Own(usual), Arm::Rounded(usual)];
        match usual {
            Form::BEST => arms.push(Arm::Own(Form::OUTPUTS)),
            Form::OUTPUTS => arms.push(Arm::Own(Form::BEST)),
            _ => {}
        }
        if own.splash.contains_key(&shape.format) {
            arms.push(Arm::Splash);
        }
        own.compare(name, &set[..set.len().min(MOST)], &arms, rounds)?;
        own.picked.insert(*shape, Arm::Own(usual));
    }
    // Splash's kernels take no BF16 matrix.
    let stored: Vec<_> = own
        .chunk()
        .into_iter()
        .filter(|&at| own.splash.contains_key(&own.bench.all[at].shape.format))
        .collect();
    own.compare(
        "chunk-quantized",
        &stored,
        &[Arm::Picked, Arm::Picked, Arm::Splash],
        rounds,
    )?;
    // The same blocks with one SIMD group for the output matrices of the mixers, as the other matrices take.
    let outputs: Vec<_> = own
        .picked
        .keys()
        .copied()
        .filter(|shape| shape.format == Format::Q8_0 && shape.inputs == 4096)
        .collect();
    let mut times = vec![Vec::new(); 3];
    for round in 0..3 * rounds {
        for turn in 0..3 {
            let arm = (if round % 2 == 0 { turn } else { 2 - turn } + round / 2) % 3;
            for &shape in &outputs {
                own.picked.insert(
                    shape,
                    Arm::Own(if arm == 2 { Form::BEST } else { Form::OUTPUTS }),
                );
            }
            own.command(&stored, Arm::Picked)?;
            times[arm].push(own.command(&stored, Arm::Picked)?);
        }
    }
    for (name, own) in ["usual", "usual again", "one SIMD group"]
        .into_iter()
        .zip(&times)
    {
        let mut less: Vec<_> = times[0]
            .iter()
            .zip(own)
            .map(|(first, own)| own - first)
            .collect();
        let (middle, quarter) = (median(&mut less), less.len() / 4);
        println!(
            "# chunk-quantized, {name}: {middle:+.3} ms [{:+.3} {:+.3}]",
            less[quarter],
            less[less.len() - 1 - quarter]
        );
    }
    Ok(())
}

pub fn run(
    bench: &mut Bench<'_>,
    families: Vec<Family>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    let (forms, peaks) = (forms(), peaks());
    let all: Vec<_> = forms.iter().chain(&peaks).copied().collect();
    let (mut own, families) = prepare(bench, families, &all)?;
    println!("{COLUMNS}");
    for (name, shape, set) in &families {
        let mut arms: Vec<_> = forms.iter().map(|&form| Arm::Own(form)).collect();
        let choices = arms.len();
        // The shared expert, which passes read in the order of the file.
        let shared = set
            .iter()
            .any(|&at| own.bench.all[at].tensor.name.contains("shexp"));
        let set = &set[..set.len().min(MOST)];
        if shared {
            arms.extend(forms.iter().map(|&form| Arm::File(form)));
        }
        arms.extend(
            forms
                .iter()
                .filter(|form| rounds_too(form))
                .map(|&form| Arm::Rounded(form)),
        );
        arms.extend(peaks.iter().map(|&form| Arm::Own(form)));
        if own.splash.contains_key(&shape.format) {
            arms.push(Arm::Splash);
        }
        let times = own.compare(name, set, &arms, rounds)?;
        let best = (0..choices)
            .min_by(|&a, &b| times[a].total_cmp(&times[b]))
            .expect("there are forms");
        println!("# {name}: picked {}", arms[best].name());
        own.picked.insert(*shape, arms[best]);
    }

    // The products of whole blocks in their order, so that the kernels take turns.
    let chunk = own.chunk();
    let mut arms = vec![
        Arm::Own(Form::Sets(4)),
        Arm::Own(Form::Sets(4)),
        Arm::Picked,
    ];
    arms.extend(forms[1..].iter().chain(&peaks).map(|&form| Arm::Own(form)));
    own.compare(&format!("chunk-{BLOCKS}-blocks"), &chunk, &arms, rounds)?;
    // Splash's kernels take no BF16 matrix, so this comparison leaves those out.
    let stored: Vec<_> = chunk
        .into_iter()
        .filter(|&at| own.splash.contains_key(&own.bench.all[at].shape.format))
        .collect();
    let mut arms = vec![Arm::Own(Form::Sets(4)), Arm::Picked, Arm::Splash];
    arms.extend(
        forms
            .iter()
            .filter(|form| rounds_too(form))
            .map(|&form| Arm::Rounded(form)),
    );
    own.compare("chunk-quantized", &stored, &arms, rounds)?;
    Ok(())
}
