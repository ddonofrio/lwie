//! What a weight costs on its way from the file's bits into the matrix units, for
//! each family of coded weights, and what one way gives when all of them take it.
//! Every product waits for the one before.

use super::{median, print, with, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{row_class, Choice, Decode, Operands, Shape};
use std::error::Error;

const ROWS: [usize; 4] = [3, 4, 8, 16];
/// Rounds of a screen.
const SCREEN: usize = 2;
/// Arms of the screen that new rounds time again.
const KEPT: usize = 4;

/// Every way to decode, over rows of f32, over rows of BF16 and over rows of BF16
/// that the units read themselves.
pub fn choices(shape: Shape, rows: usize) -> Vec<Choice> {
    let new = Choice::new(shape, rows);
    let mut groups = vec![(4, 4, true), (8, 4, true), (8, 8, false), (8, 8, true)];
    if new.matrix {
        groups.push((new.simds, new.parts, new.spread));
    }
    groups.sort_unstable();
    groups.dedup();
    // Three rows cost the matrix units what four do, so a few arms are enough there.
    let every: &[_] = if rows == 3 {
        &[Decode::Centred, Decode::Half]
    } else {
        &[
            Decode::Centred,
            Decode::Offset,
            Decode::Unpacked,
            Decode::Half,
            Decode::Alone,
            Decode::Skipped,
        ]
    };
    let decodings = groups
        .iter()
        .flat_map(|&group| every.iter().map(move |&decode| (group, decode)));
    // The codes as they are cost the lanes other work, so other groups can suit them.
    let late = [
        (4, 1, false),
        (4, 2, true),
        (8, 2, true),
        (16, 4, true),
        (16, 16, true),
    ]
    .iter()
    .chain(&groups)
    .flat_map(|&group| [Decode::Late, Decode::LateHeld].map(|decode| (group, decode)));
    let mut all = Vec::new();
    for ((simds, parts, spread), decode) in decodings.chain(late) {
        for (rounded, direct) in [(false, false), (true, false), (true, true)] {
            for short in [false, true] {
                for blocks in [false, true] {
                    let choice = Choice {
                        spread,
                        rounded,
                        direct,
                        short,
                        blocks,
                        decode,
                        ..Choice::units(simds, parts)
                    };
                    let part = matches!(decode, Decode::Alone | Decode::Skipped);
                    if choice.valid(shape)
                        && choice.fits(shape, rows)
                        && !(part && (blocks || !direct))
                        && !all.contains(&choice)
                    {
                        all.push(choice);
                    }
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
    for (name, shape, set) in families
        .iter()
        .filter(|(_, shape, _)| !matches!(shape.format, Format::F32 | Format::BF16))
    {
        for rows in ROWS {
            let mut wanted: Vec<_> = choices(*shape, rows)
                .into_iter()
                .map(|choice| (*shape, choice, rows))
                .collect();
            wanted.push((*shape, Choice::new(*shape, rows), row_class(rows)));
            bench.compile(&wanted)?;
            let mut arms = vec![Arm::Best, Arm::Again, Arm::Read];
            arms.extend(choices(*shape, rows).into_iter().map(Arm::Own));
            let times = bench.rounds(set, &arms, rows, true, SCREEN)?;
            print(
                &format!("screen {name}"),
                bench.bytes(set),
                rows,
                true,
                &arms,
                times.clone(),
            );
            // New rounds, so that the choice from the screen does not favour its winner.
            let mut fastest: Vec<_> = arms
                .iter()
                .zip(times)
                .filter_map(|(arm, mut times)| match arm {
                    Arm::Own(choice)
                        if !matches!(choice.decode, Decode::Alone | Decode::Skipped) =>
                    {
                        Some((median(&mut times), *arm, *choice))
                    }
                    _ => None,
                })
                .collect();
            fastest.sort_by(|a, b| a.0.total_cmp(&b.0));
            arms.truncate(3);
            arms.extend(fastest.iter().take(KEPT).map(|(_, arm, _)| *arm));
            // Rows of f32 stay an option if the kernels before pay too much for BF16,
            // and weights in FP16 show what the codes as they are gain.
            let kinds: [fn(&Choice) -> bool; 3] = [
                |choice| !choice.rounded,
                |choice| choice.decode.late(),
                |choice| !choice.decode.late(),
            ];
            for kind in kinds {
                if let Some((_, arm, _)) = fastest
                    .iter()
                    .find(|(_, arm, choice)| kind(choice) && !arms.contains(arm))
                {
                    arms.push(*arm);
                }
            }
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(set), rows, true, &arms, times);
        }
        bench.kernels.clear();
    }
    together(bench, projections, rounds)
}

/// Each way for all the matrices of a set at once, over the choices of the module.
fn together(
    bench: &mut Bench<'_>,
    projections: Vec<usize>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    let mut ways = Vec::new();
    for (rounded, direct, short) in [
        (false, false, false),
        (false, false, true),
        (true, false, false),
        (true, true, false),
        (true, true, true),
    ] {
        for decode in [
            Decode::Centred,
            Decode::Offset,
            Decode::Unpacked,
            Decode::Half,
            Decode::Late,
            Decode::LateHeld,
        ] {
            // Only the codes as they are allow short tiles without rows in memory.
            if short && !direct && !decode.late() {
                continue;
            }
            ways.extend([false, true].map(|blocks| {
                Arm::With(
                    Operands {
                        decode,
                        blocks,
                        direct,
                        short,
                    },
                    rounded,
                )
            }));
        }
    }
    for (name, set) in [
        ("projections", projections),
        ("pass", (0..bench.all.len()).collect()),
    ] {
        for rows in ROWS {
            let shapes: Vec<_> = set.iter().map(|&at| bench.all[at].shape).collect();
            let mut wanted: Vec<_> = shapes
                .iter()
                .map(|&shape| (shape, Choice::new(shape, rows), row_class(rows)))
                .collect();
            for arm in &ways {
                if let Arm::With(operands, rounded) = *arm {
                    wanted.extend(shapes.iter().map(|&shape| {
                        (shape, with(shape, rows, operands, rounded), row_class(rows))
                    }));
                }
            }
            bench.compile(&wanted)?;
            let mut arms = vec![Arm::Best, Arm::Again, Arm::Read];
            arms.extend(ways.iter().copied().filter(|arm| {
                rows <= 8 || !matches!(arm, Arm::With(operands, _) if operands.short)
            }));
            let times = bench.rounds(&set, &arms, rows, true, 2)?;
            print(
                &format!("screen {name}"),
                bench.bytes(&set),
                rows,
                true,
                &arms,
                times.clone(),
            );
            let mut fastest: Vec<_> = arms
                .iter()
                .zip(times)
                .skip(3)
                .map(|(arm, mut times)| (median(&mut times), *arm))
                .collect();
            fastest.sort_by(|a, b| a.0.total_cmp(&b.0));
            arms.truncate(3);
            arms.extend(fastest.iter().take(KEPT).map(|(_, arm)| *arm));
            let times = bench.rounds(&set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(&set), rows, true, &arms, times);
        }
    }
    Ok(())
}
