//! LWIE's and Splash's dense kernels in the same rounds, over the same matrices
//! and rows. LWIE's run over rows of f32, as the module takes them, and over rows
//! already in BF16, as Splash has them.

use super::{median, print, splash, Arm, Bench, Family, PASSES};
use lwie_qwen4_metal::dense_product::{Choice, Shape};
use lwie_qwen4_metal::qwen4::Trunk;
use std::error::Error;
use std::io;

/// The most that the error of a row may be over its size, both as root mean squares.
const LIMIT: f64 = 5e-3;

/// Kernels over rows of BF16: every kind in the groups that the module and the
/// screen in `dense-products-screen.md` chose.
fn stored(shape: Shape, rows: usize) -> Vec<Choice> {
    let mut groups: Vec<_> = PASSES
        .iter()
        .map(|&rows| Choice::new(shape, rows))
        .map(|choice| (choice.simds, choice.parts, choice.spread))
        .collect();
    groups.extend([
        (4, 1, false),
        (4, 2, true),
        (4, 4, false),
        (4, 4, true),
        (8, 4, true),
        (8, 8, false),
        (8, 8, true),
        (4, 8, true),
        (4, 16, true),
        (8, 32, true),
        (16, 16, true),
        (32, 32, true),
    ]);
    groups.sort_unstable();
    groups.dedup();
    let mut all = vec![Choice::over_bf16(shape, rows)];
    for (simds, parts, spread) in groups {
        let kinds = [
            (false, false, rows <= 4),
            (true, false, rows >= 2),
            (true, true, rows >= 2),
        ];
        for (matrix, direct, _) in kinds.into_iter().filter(|kind| kind.2) {
            let choice = Choice {
                matrix,
                direct,
                rounded: true,
                spread,
                ..Choice::lanes(simds, parts)
            };
            if choice.valid(shape) && choice.fits(shape, rows) && !all.contains(&choice) {
                all.push(choice);
            }
        }
    }
    all
}

/// Compares Splash's products with sums in registers over the same rows.
fn check(bench: &mut Bench<'_>, at: usize) -> io::Result<f64> {
    let (shape, wide) = (bench.all[at].shape, bench.wide(at));
    let mut worst = 0.0_f64;
    for rows in PASSES {
        let exact = Choice::new(shape, 1);
        bench.compile(&[(shape, exact, rows)])?;
        let count = rows * shape.outputs;
        bench.command(&[at], Arm::Own(exact), rows, false)?;
        // SAFETY: `command` waits for the device.
        let expected: Vec<f32> = unsafe { bench.result(at).read(0, count) };
        // SAFETY: as above.
        unsafe { bench.result(at).write(0, &vec![0_f32; count]) };
        bench.command(&[at], Arm::Splash, rows, false)?;
        let actual: Vec<f32> = if wide {
            // SAFETY: as above.
            unsafe { bench.result(at).read(0, count) }
        } else {
            // SAFETY: as above.
            unsafe { bench.result(at).read::<u16>(0, count) }
                .into_iter()
                .map(|half| f32::from_bits(u32::from(half) << 16))
                .collect()
        };
        for (expected, actual) in expected
            .chunks_exact(shape.outputs)
            .zip(actual.chunks_exact(shape.outputs))
        {
            let error: f64 = expected
                .iter()
                .zip(actual)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum();
            let size: f64 = expected.iter().map(|&value| f64::from(value).powi(2)).sum();
            let share = (error / size).sqrt();
            if share.is_nan() || share > LIMIT {
                return Err(io::Error::other(format!(
                    "Splash's product of {} by {rows} rows is {share:.1e} off",
                    bench.all[at].tensor.name
                )));
            }
            worst = worst.max(share);
        }
    }
    Ok(worst)
}

pub fn run(
    bench: &mut Bench<'_>,
    trunk: &Trunk<'_>,
    families: Vec<Family>,
    projections: Vec<usize>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    // The parts that both engines run.
    let mut kept = Vec::new();
    for (name, shape, set) in families {
        let Some(part) = splash::part(shape) else {
            continue;
        };
        for &at in &set {
            bench.all[at].shape = part;
        }
        println!(
            "# {name}: Splash's largest error {:.1e}",
            check(bench, set[0])?
        );
        let mut wanted = Vec::new();
        for rows in PASSES {
            wanted.push((shape, Choice::new(shape, rows), rows));
            wanted.extend(
                stored(shape, rows)
                    .into_iter()
                    .map(|choice| (shape, choice, rows)),
            );
        }
        bench.compile(&wanted)?;
        for rows in PASSES {
            for chain in [false, true] {
                let arms: Vec<_> = [Arm::Best, Arm::Splash]
                    .into_iter()
                    .chain(stored(shape, rows).into_iter().map(Arm::Own))
                    .collect();
                let times = bench.rounds(&set, &arms, rows, chain, 4)?;
                print(
                    &format!("screen {name}"),
                    bench.bytes(&set),
                    rows,
                    chain,
                    &arms,
                    times.clone(),
                );
                let fastest = arms
                    .iter()
                    .zip(times)
                    .filter_map(|(arm, mut times)| match arm {
                        Arm::Own(choice) => Some((median(&mut times), *choice)),
                        _ => None,
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .ok_or("No kernel over BF16 takes the matrix")?;
                bench.stored.insert((shape, rows, chain), fastest.1);
            }
        }
        kept.push((name, set));
    }
    // New rounds, so that the choice from the screen does not favour its winner.
    let mut head = projections.clone();
    head.push(
        bench
            .all
            .iter()
            .position(|matrix| matrix.tensor.name == trunk.output.name)
            .ok_or("The head is not among the matrices")?,
    );
    kept.extend([
        ("projections".into(), projections),
        ("projections-head".into(), head),
    ]);
    let arms = [Arm::Best, Arm::Again, Arm::Splash, Arm::Stored, Arm::Read];
    for (name, set) in &kept {
        for rows in PASSES {
            for chain in [false, true] {
                let times = bench.rounds(set, &arms, rows, chain, rounds)?;
                print(name, bench.bytes(set), rows, chain, &arms, times);
            }
        }
    }
    Ok(())
}
