//! The products of a prompt chunk of 2,048 rows, beside the peak of the matrix units and
//! beside Splash's kernel for many rows. Every product waits for the one before, as in a
//! chunk. The rate counts products of a weight and a value.

use super::{median, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Decode, Shape};
use lwie_qwen4_metal::metal::{Pipeline, View};
use lwie_qwen4_metal::prompt::product::{Form, Operand, Products, Staged, Stored};
use std::collections::HashMap;
use std::error::Error;
use std::io;
use std::time::Instant;

const ROWS: usize = 2048;
/// Matrices of a family in one command, so that no weight is in a cache from before.
const MOST: usize = 8;
/// Blocks of a chunk in one command: seven recurrent ones and the first two others.
const BLOCKS: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Arm {
    Own(Form),
    /// The same form over a matrix in the order of the file.
    File(Form),
    Splash,
    /// The fastest of LWIE's forms for each family, as the screen found them.
    Picked,
}

impl Arm {
    fn name(self) -> String {
        match self {
            Self::Own(form) => form.name(),
            Self::File(form) => format!("{}-file", form.name()),
            Self::Splash => "splash".into(),
            Self::Picked => "picked".into(),
        }
    }
}

/// What a prompt runs now, and what could take its place.
fn forms() -> Vec<Form> {
    let staged = Staged::new(48);
    let mut all: Vec<Form> = [4, 1, 2, 8].map(Form::Sets).to_vec();
    all.extend([
        staged,
        Staged { height: 32, ..staged },
        Staged { height: 64, ..staged },
        Staged { height: 32, share: true, ..staged },
        Staged { height: 64, share: true, ..staged },
        Staged { height: 32, simds: 4, share: true, ..staged },
        Staged { simds: 1, ..staged },
        Staged { simds: 4, ..staged },
        Staged { walk: 1, ..staged },
        Staged { walk: 4, ..staged },
        Staged { walk: 0, ..staged },
        Staged { step: 64, ..staged },
        Staged { decode: Decode::Subnormal, ..staged },
        Staged { height: 32, decode: Decode::Subnormal, ..staged },
        Staged { height: 64, decode: Decode::Subnormal, ..staged },
    ].map(Form::Staged));
    all
}

/// Forms that leave out the decode, or that and the way of the rows from memory.
fn peaks() -> Vec<Form> {
    let mut all = Vec::new();
    for height in [32, 48, 64] {
        all.extend([1, 2].map(|peak| Form::Staged(Staged { peak, ..Staged::new(height) })));
    }
    all.push(Form::Staged(Staged { peak: 2, step: 64, ..Staged::new(48) }));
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
        set.iter().map(|&at| {
            let shape = self.bench.all[at].shape;
            let shape = if arm == Arm::Splash { super::splash::part(shape).unwrap_or(shape) } else { shape };
            (shape.inputs * shape.outputs * ROWS) as f64
        }).sum()
    }

    /// GPU milliseconds of the products of `set`, one after another.
    fn command(&self, set: &[usize], arm: Arm) -> io::Result<f64> {
        let mut command = self.bench.device.command()?;
        for (index, &at) in set.iter().enumerate() {
            let matrix = &self.bench.all[at];
            if index > 0 {
                command.barrier();
            }
            let arm = if arm == Arm::Picked { self.picked[&matrix.shape] } else { arm };
            let (form, arranged) = match arm {
                Arm::Own(form) => (form, true),
                Arm::File(form) => (form, false),
                Arm::Splash => {
                    let splash = self.bench.splash.as_ref().expect("the mode loads Splash's kernels");
                    splash.prefill(&mut command, &self.splash[&matrix.shape.format], matrix.tensor, &self.input, &self.output, ROWS);
                    continue;
                }
                Arm::Picked => unreachable!("the pick is another arm"),
            };
            let weights = if arranged { &self.bench.arranged } else { self.bench.file.as_ref().expect("the mode loads both orders") };
            let operand = Operand { shape: matrix.shape, view: weights.view(matrix.tensor)?, arranged };
            self.products[&form].encode(&mut command, operand, &self.input, &self.output, Stored::Float, ROWS);
        }
        let times = command.commit().wait()?;
        Ok((times.end - times.start) * 1e3)
    }

    /// Every arm in every round, in mirrored orders, each after one command that is not
    /// measured. Prints the arms and returns their medians.
    fn compare(&self, name: &str, set: &[usize], arms: &[Arm], rounds: usize) -> io::Result<Vec<f64>> {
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
        Ok(arms.iter().zip(times).map(|(&arm, mut times)| {
            let mut against: Vec<_> = times.iter().zip(&first).map(|(time, first)| time / first).collect();
            let (against, time) = (median(&mut against), median(&mut times));
            println!(
                "{name}\t{}\t{time:.3}\t{:.3}\t{:.3}\t{against:.3}\t{:.2}",
                arm.name(), times[0], times[times.len() - 1], self.work(set, arm) / time / 1e9,
            );
            time
        }).collect())
    }
}

pub fn run(bench: &mut Bench<'_>, families: Vec<Family>, rounds: usize) -> Result<(), Box<dyn Error>> {
    let families: Vec<_> = families.into_iter()
        // A prompt has another kernel for the router, and it needs the head for one row.
        .filter(|(_, shape, _)| shape.format != Format::F32 && shape.outputs < 200_000)
        .collect();
    let mut state = 1_u64;
    let widest = families.iter().map(|(_, shape, _)| shape.inputs).max().ok_or("The model has no matrices")?;
    let halves: Vec<u16> = (0..ROWS * widest).map(|_| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (((state >> 40) as f32 / (1 << 23) as f32 - 1.0).to_bits() >> 16) as u16
    }).collect();
    let most = families.iter().map(|(_, shape, _)| shape.outputs).max().unwrap_or(0);
    let (forms, peaks) = (forms(), peaks());

    let start = Instant::now();
    // Compilations of different forms run at once.
    let (device, wanted) = (&bench.device, &families);
    let products = std::thread::scope(|scope| {
        let workers: Vec<_> = forms.iter().chain(&peaks).map(|&form| scope.spawn(move || {
            let matrices = wanted.iter().flat_map(|&(_, shape, _)| {
                let file = matches!(shape.format, Format::Q8_0 | Format::BF16);
                [Some(true), file.then_some(false)].into_iter().flatten().map(move |arranged| (shape, arranged, Stored::Float))
            });
            Ok((form, Products::new(device, form, matrices)?))
        })).collect();
        workers.into_iter().map(|worker| worker.join().expect("compilation does not panic")).collect::<io::Result<HashMap<_, _>>>()
    })?;
    let splash = bench.splash.as_ref().ok_or("The mode loads Splash's kernels")?.prefill_kernels()?;
    println!("# {} forms compiled in {:.1} s", products.len(), start.elapsed().as_secs_f64());
    let mut own = Prompt {
        input: bench.device.buffer_of(&halves)?.whole(), output: bench.device.buffer(ROWS * most * 4)?.whole(),
        bench, products, splash, picked: HashMap::new(),
    };

    println!("matrices\tarm\tms\tleast\tmost\tof_first\t1e12_products_per_s");
    for (name, shape, set) in &families {
        let mut arms: Vec<_> = forms.iter().map(|&form| Arm::Own(form)).collect();
        let choices = arms.len();
        // The shared expert, which passes read in the order of the file.
        let shared = set.iter().any(|&at| own.bench.all[at].tensor.name.contains("shexp"));
        let set = &set[..set.len().min(MOST)];
        if shared {
            arms.extend(forms.iter().map(|&form| Arm::File(form)));
        }
        arms.extend(peaks.iter().map(|&form| Arm::Own(form)));
        if own.splash.contains_key(&shape.format) {
            arms.push(Arm::Splash);
        }
        let times = own.compare(name, set, &arms, rounds)?;
        let best = (0..choices).min_by(|&a, &b| times[a].total_cmp(&times[b])).expect("there are forms");
        println!("# {name}: picked {}", arms[best].name());
        own.picked.insert(*shape, arms[best]);
    }

    // The products of whole blocks in their order, so that the kernels take turns.
    let known = |at: &usize| own.picked.contains_key(&own.bench.all[*at].shape);
    let block = |at: &usize| {
        let name = &own.bench.all[*at].tensor.name;
        name.strip_prefix("blk.").and_then(|rest| rest.split('.').next()).and_then(|number| number.parse::<usize>().ok())
    };
    let chunk: Vec<_> = (0..own.bench.all.len()).filter(known).filter(|at| block(at).is_some_and(|block| block < BLOCKS)).collect();
    let mut arms = vec![Arm::Own(Form::Sets(4)), Arm::Own(Form::Sets(4)), Arm::Picked];
    arms.extend(forms[1..].iter().chain(&peaks).map(|&form| Arm::Own(form)));
    own.compare(&format!("chunk-{BLOCKS}-blocks"), &chunk, &arms, rounds)?;
    // Splash's kernels take no BF16 matrix, so this comparison leaves those out.
    let stored: Vec<_> = chunk.into_iter().filter(|&at| own.splash.contains_key(&own.bench.all[at].shape.format)).collect();
    own.compare("chunk-quantized", &stored, &[Arm::Own(Form::Sets(4)), Arm::Picked, Arm::Splash], rounds)?;
    Ok(())
}
