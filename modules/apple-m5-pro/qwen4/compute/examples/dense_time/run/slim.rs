//! A shorter kernel that splits the work as Splash's does, beside the module's choices
//! over rows of BF16 and beside Splash's own kernels. Every product waits for the one
//! before. The matrices of the stream mixes are left out: the engine has other kernels
//! for them, so what `paired` finds there says nothing about these products.

use super::{median, print, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Kernel, Shape};
use std::collections::HashMap;
use std::error::Error;

const ROWS: [usize; 5] = [1, 2, 4, 8, 16];
/// Rounds of a screen.
const SCREEN: usize = 4;
/// Arms of the screen that new rounds time again.
const KEPT: usize = 3;

fn of_a_mix(shape: Shape) -> bool {
    shape.inputs == 8192 || shape.format == Format::Q6_K && shape.inputs == 256
}

fn choices(shape: Shape, rows: usize) -> Vec<Choice> {
    let mut all = Vec::new();
    for (simds, parts) in [
        (4, 2),
        (4, 4),
        (8, 2),
        (8, 4),
        (8, 8),
        (16, 4),
        (16, 8),
        (16, 16),
        (32, 32),
    ] {
        for decode in [Decode::Mantissa, Decode::Subnormal] {
            for short in [false, true] {
                let choice = Choice {
                    rounded: true,
                    direct: true,
                    slim: true,
                    short,
                    decode,
                    ..Choice::units(simds, parts).spread()
                };
                if choice.valid(shape) && choice.fits(shape, rows) {
                    all.push(choice);
                }
            }
        }
    }
    all
}

pub fn run(
    bench: &mut Bench<'_>,
    families: Vec<Family>,
    projections: Vec<usize>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    // Only slim kernels, and the fastest of either kind.
    let mut picked = [HashMap::new(), HashMap::new()];
    let families: Vec<_> = families
        .into_iter()
        .filter(|(_, shape, _)| {
            !of_a_mix(*shape) && !matches!(shape.format, Format::F32 | Format::BF16)
        })
        .collect();
    let splash = bench
        .splash
        .as_ref()
        .ok_or("The mode loads Splash's kernels")?;
    for format in [Format::Q5_K, Format::Q8_0, Format::Q6_K] {
        println!(
            "# code of Splash's matrix kernel for {format:?}: {} bytes",
            splash.code_bytes(format)?
        );
    }
    for (name, shape, set) in &families {
        for rows in ROWS {
            let module = Choice::over_bf16(*shape, rows);
            let own = choices(*shape, rows);
            let mut wanted: Vec<_> = own.iter().map(|&choice| (*shape, choice, rows)).collect();
            wanted.extend([module, Choice::new(*shape, rows)].map(|choice| (*shape, choice, rows)));
            bench.compile(&wanted)?;
            let mut arms = vec![
                Arm::Rounded,
                Arm::Rounded,
                Arm::Best,
                Arm::Splash,
                Arm::Read,
            ];
            let fixed = arms.len();
            arms.extend(own.iter().copied().map(Arm::Own));
            let times = bench.rounds(set, &arms, rows, true, SCREEN)?;
            print(
                &format!("screen {name}"),
                bench.bytes(set),
                rows,
                true,
                &arms,
                times.clone(),
            );
            let mut fastest: Vec<_> = own
                .into_iter()
                .zip(times.into_iter().skip(fixed))
                .map(|(choice, mut times)| (median(&mut times), choice))
                .collect();
            fastest.sort_by(|a, b| a.0.total_cmp(&b.0));

            // New rounds, so that the choice from the screen does not favour its winner.
            let mut last: Vec<_> = fastest
                .iter()
                .take(KEPT)
                .map(|(_, choice)| *choice)
                .collect();
            // The groups of Splash.
            last.extend(
                fastest.iter().map(|(_, choice)| *choice).find(|choice| {
                    (choice.simds, choice.parts) == (8, 8) && !last.contains(choice)
                }),
            );
            arms.truncate(fixed);
            arms.extend(last.iter().copied().map(Arm::Own));
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(set), rows, true, &arms, times.clone());
            let mut medians = times.into_iter().map(|mut times| median(&mut times));
            let before = medians.next().ok_or("No arm ran")?;
            let (time, winner) = last
                .iter()
                .copied()
                .zip(medians.skip(fixed - 1))
                .map(|(choice, time)| (time, choice))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .ok_or("No slim kernel takes the matrix")?;
            for choice in [module, winner] {
                println!(
                    "# code {name} {rows} {}: {} bytes",
                    Arm::Own(choice).name(),
                    Kernel::code_bytes(&bench.device, *shape, choice, rows, false)?
                );
            }
            picked[0].insert((*shape, rows, true), winner);
            picked[1].insert(
                (*shape, rows, true),
                if time < before { winner } else { module },
            );
        }
    }

    let known = |at: &usize| families.iter().any(|(_, _, set)| set.contains(at));
    let in_order: Vec<_> = projections.into_iter().filter(known).collect();
    let place = |at: &usize| families.iter().position(|(_, _, set)| set.contains(at));
    let (mut by_shape, mut by_format) = (in_order.clone(), in_order.clone());
    by_shape.sort_by_key(place);
    by_format.sort_by_key(|&at| bench.all[at].shape.format != Format::Q5_K);
    for (kind, winners) in ["slim", "fastest"].into_iter().zip(picked) {
        bench.stored = winners;
        for (name, set) in [
            ("as in a pass", &in_order),
            ("by format", &by_format),
            ("by shape", &by_shape),
        ] {
            for rows in ROWS {
                let arms = [
                    Arm::Rounded,
                    Arm::Rounded,
                    Arm::Best,
                    Arm::Splash,
                    Arm::Picked,
                    Arm::Read,
                ];
                let times = bench.rounds(set, &arms, rows, true, rounds)?;
                print(
                    &format!("products without the mixes, {name}, {kind}"),
                    bench.bytes(set),
                    rows,
                    true,
                    &arms,
                    times,
                );
            }
        }
    }
    Ok(())
}
