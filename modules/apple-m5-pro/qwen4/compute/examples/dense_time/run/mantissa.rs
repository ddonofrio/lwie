//! Decoding that converts no integer to a float, in registers and in the matrix
//! units, against the module's choices. Every product waits for the one before.

use super::{median, print, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Shape};
use std::collections::HashMap;
use std::error::Error;

const ROWS: [usize; 5] = [1, 2, 4, 8, 16];
/// Arms of the screen over each kind of rows that new rounds time again.
const KEPT: usize = 3;

pub fn choices(shape: Shape, rows: usize) -> Vec<Choice> {
    let mut all = vec![Choice::new(shape, rows), Choice::over_bf16(shape, rows)];
    if rows <= 4 {
        let modules = [1, 2, 4]
            .map(|rows| Choice::new(shape, rows))
            .into_iter()
            .filter(|choice| !choice.matrix);
        let others = [
            Choice::lanes(8, 8).spread(),
            Choice::lanes(8, 4).spread(),
            Choice::lanes(4, 4).spread(),
        ];
        for base in modules.chain(others) {
            for ahead in 0..=3 {
                for decode in [Decode::Centred, Decode::Mantissa] {
                    let choice = Choice {
                        ahead,
                        decode,
                        ..base
                    };
                    all.extend([choice, choice.rounded()]);
                }
            }
        }
    }
    if rows >= 2 {
        let mut groups = vec![
            (4, 2, true),
            (4, 4, false),
            (4, 4, true),
            (8, 4, true),
            (8, 8, true),
            (16, 16, true),
        ];
        let new = Choice::new(shape, rows.max(8));
        groups.push((new.simds, new.parts, new.spread));
        for (simds, parts, spread) in groups {
            for decode in [Decode::Mantissa, Decode::Subnormal] {
                for (rounded, direct, short) in [
                    (false, false, false),
                    (true, false, false),
                    (true, true, false),
                    (true, true, true),
                ] {
                    all.push(Choice {
                        spread,
                        rounded,
                        direct,
                        short,
                        decode,
                        ..Choice::units(simds, parts)
                    });
                }
            }
        }
    }
    let mut seen = Vec::new();
    all.retain(|choice| {
        choice.valid(shape) && choice.fits(shape, rows) && !seen.contains(choice) && {
            seen.push(*choice);
            true
        }
    });
    all
}

pub fn run(
    bench: &mut Bench<'_>,
    families: Vec<Family>,
    projections: Vec<usize>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    // The fastest over rows of f32, and over rows of either kind.
    let mut picked = [HashMap::new(), HashMap::new()];
    for (name, shape, set) in &families {
        for rows in ROWS {
            if matches!(shape.format, Format::F32 | Format::BF16) {
                let choices = [Choice::new(*shape, rows), Choice::over_bf16(*shape, rows)];
                for (winners, choice) in picked.iter_mut().zip(choices) {
                    winners.insert((*shape, rows, true), choice);
                }
                continue;
            }
            let own = choices(*shape, rows);
            bench.compile(
                &own.iter()
                    .map(|&choice| (*shape, choice, rows))
                    .collect::<Vec<_>>(),
            )?;
            let mut arms = vec![Arm::Best, Arm::Again, Arm::Read];
            arms.extend(own.iter().copied().map(Arm::Own));
            let times = bench.rounds(set, &arms, rows, true, 2)?;
            print(
                &format!("screen {name}"),
                bench.bytes(set),
                rows,
                true,
                &arms,
                times.clone(),
            );
            let mut fastest: Vec<_> = own
                .iter()
                .zip(times.into_iter().skip(3))
                .map(|(choice, mut times)| (median(&mut times), *choice))
                .collect();
            fastest.sort_by(|a, b| a.0.total_cmp(&b.0));

            // New rounds, so that the choice from the screen does not favour its winner.
            let last: Vec<_> = [false, true]
                .into_iter()
                .flat_map(|rounded| {
                    fastest
                        .iter()
                        .map(|(_, choice)| *choice)
                        .filter(move |choice| choice.rounded == rounded)
                        .take(KEPT)
                })
                .collect();
            arms.truncate(3);
            arms.extend(last.iter().copied().map(Arm::Own));
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(set), rows, true, &arms, times.clone());
            let last: Vec<_> = last
                .into_iter()
                .zip(times.into_iter().skip(3))
                .map(|(choice, mut times)| (median(&mut times), choice))
                .collect();
            for (winners, rounded) in picked.iter_mut().zip([false, true]) {
                let winner = last
                    .iter()
                    .filter(|(_, choice)| rounded || !choice.rounded)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .ok_or("No kernel takes the rows")?
                    .1;
                winners.insert((*shape, rows, true), winner);
            }
        }
        bench.kernels.clear();
    }

    let known = |at: &usize| families.iter().any(|(_, _, set)| set.contains(at));
    let sets = [
        ("projections", projections),
        ("pass", (0..bench.all.len()).collect::<Vec<_>>()),
    ];
    for (kind, winners) in ["f32 rows", "either rows"].into_iter().zip(picked) {
        let mut wanted: Vec<_> = winners
            .iter()
            .map(|(&(shape, rows, _), &choice)| (shape, choice, rows))
            .collect();
        wanted.extend(
            families.iter().flat_map(|(_, shape, _)| {
                ROWS.map(|rows| (*shape, Choice::new(*shape, rows), rows))
            }),
        );
        bench.compile(&wanted)?;
        bench.stored = winners;
        for (name, set) in &sets {
            let set: Vec<_> = set.iter().copied().filter(known).collect();
            if set.is_empty() {
                continue;
            }
            for rows in ROWS {
                let arms = [Arm::Best, Arm::Again, Arm::Read, Arm::Picked];
                let times = bench.rounds(&set, &arms, rows, true, rounds)?;
                print(
                    &format!("{name}, {kind}"),
                    bench.bytes(&set),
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
