//! The kernels when their code is not loaded. In a pass a kernel comes back only after
//! those of the rest of its block, and `switches` shows that even copies of one kernel
//! take longer when more than two of them take turns. So here other code runs before
//! every product, in every arm. The winners then run in the order of a pass, without it.

use super::{choices, decoding, mantissa, median, print, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Kernel, Shape};
use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write;
use std::rc::Rc;
use std::time::{Duration, Instant};

const ROWS: [usize; 5] = [1, 2, 4, 8, 16];
/// Rounds of a screen.
const SCREEN: usize = 2;
/// Arms of the screen over each kind of rows that new rounds time again.
const KEPT: usize = 4;
/// Once the screens have taken this long, the families left keep the module's choices.
const SCREENS: Duration = Duration::from_secs(540);
/// Groups of the other code, four for each core.
pub const GROUPS: usize = 64;
/// Its statements. Each has a constant of its own, so none can share its code.
const STATEMENTS: u32 = 2000;

fn other_code() -> String {
    let mut source = String::from(
        "#include <metal_stdlib>
using namespace metal;
kernel void other_code(device uint *output [[buffer(0)]], constant uint &seed [[buffer(1)]],
                       uint lane [[thread_position_in_grid]]) {
    uint x = lane * seed;
",
    );
    for statement in 0..STATEMENTS {
        let own = statement.wrapping_mul(0x9e37_79b9) | 1;
        writeln!(
            source,
            "    x = (x ^ (x >> {})) * {own}u;",
            7 + statement % 11
        )
        .expect("a string takes every line");
    }
    source + "    if (x == 0x9e3779b9u) output[lane] = x;\n}\n"
}

fn candidates(shape: Shape, rows: usize) -> Vec<Choice> {
    let mut all = mantissa::choices(shape, rows);
    if rows <= 2 {
        all.extend(
            choices(shape)
                .into_iter()
                .filter(|choice| choice.tiles && !choice.matrix && !choice.rounded),
        );
    } else {
        all.extend(decoding::choices(shape, rows).into_iter().filter(|choice| {
            choice.decode.late() || matches!(choice.decode, Decode::Centred | Decode::Half)
        }));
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
    let other = Rc::new(
        bench
            .device
            .library(&other_code(), &[])?
            .pipeline("other_code", 32)?,
    );
    let start = Instant::now();
    // The fastest over rows of f32, and over rows of BF16.
    let mut picked = [HashMap::new(), HashMap::new()];
    for (name, shape, set) in &families {
        for rows in ROWS {
            let modules = [Choice::new(*shape, rows), Choice::over_bf16(*shape, rows)];
            let late = start.elapsed() > SCREENS;
            if late || matches!(shape.format, Format::F32 | Format::BF16) {
                if late {
                    println!("# {name}, {rows} rows: no time left, the module's choices stay");
                }
                picked
                    .iter_mut()
                    .zip(modules)
                    .for_each(|(winners, choice)| {
                        winners.insert((*shape, rows, true), choice);
                    });
                continue;
            }
            let own = candidates(*shape, rows);
            bench.compile(
                &own.iter()
                    .map(|&choice| (*shape, choice, rows))
                    .collect::<Vec<_>>(),
            )?;
            bench.evict = Some(other.clone());
            let mut arms = vec![Arm::Best, Arm::Again, Arm::Read, Arm::Rounded];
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
                .iter()
                .zip(times.into_iter().skip(fixed))
                .map(|(choice, mut times)| (median(&mut times), *choice))
                .collect();
            fastest.sort_by(|a, b| a.0.total_cmp(&b.0));

            // New rounds, so that the choice from the screen does not favour its winner.
            let mut last: Vec<_> = [false, true]
                .into_iter()
                .flat_map(|rounded| {
                    fastest
                        .iter()
                        .map(|(_, choice)| *choice)
                        .filter(move |choice| choice.rounded == rounded)
                        .take(KEPT)
                })
                .collect();
            last.extend(
                modules
                    .iter()
                    .filter(|choice| !last.contains(choice))
                    .copied()
                    .collect::<Vec<_>>(),
            );
            arms.truncate(fixed);
            arms.extend(last.iter().copied().map(Arm::Own));
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(
                &format!("cold {name}"),
                bench.bytes(set),
                rows,
                true,
                &arms,
                times.clone(),
            );
            let last: Vec<_> = last
                .into_iter()
                .zip(times.into_iter().skip(fixed))
                .map(|(choice, mut times)| (median(&mut times), choice))
                .collect();
            for (winners, rounded) in picked.iter_mut().zip([false, true]) {
                let winner = last
                    .iter()
                    .filter(|(_, choice)| choice.rounded == rounded)
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .ok_or("No kernel takes the rows")?
                    .1;
                winners.insert((*shape, rows, true), winner);
            }

            // The other way to have cold code: eight copies in turn. It checks the first one.
            bench.evict = None;
            if !matches!(rows, 1 | 4) {
                continue;
            }
            for (winners, module) in picked.iter().zip(modules) {
                for choice in [module, winners[&(*shape, rows, true)]] {
                    bench.copies = (0..8)
                        .map(|_| Kernel::new(&bench.device, *shape, choice, rows, false))
                        .collect::<Result<_, _>>()?;
                    let arms = [Arm::Own(choice), Arm::Copies(8), Arm::Warmed(8)];
                    let times = bench.rounds(set, &arms, rows, true, rounds)?;
                    print(
                        &format!("copies {name}"),
                        bench.bytes(set),
                        rows,
                        true,
                        &arms,
                        times,
                    );
                }
            }
        }
        bench.kernels.clear();
    }

    let known = |at: &usize| families.iter().any(|(_, _, set)| set.contains(at));
    let sets = [
        ("projections", projections),
        ("pass", (0..bench.all.len()).collect::<Vec<_>>()),
    ];
    for (kind, winners) in ["f32 rows", "BF16 rows"].into_iter().zip(picked) {
        let mut wanted: Vec<_> = winners
            .iter()
            .map(|(&(shape, rows, _), &choice)| (shape, choice, rows))
            .collect();
        wanted.extend(families.iter().flat_map(|(_, shape, _)| {
            ROWS.into_iter().flat_map(|rows| {
                [Choice::new(*shape, rows), Choice::over_bf16(*shape, rows)]
                    .map(|choice| (*shape, choice, rows))
            })
        }));
        bench.compile(&wanted)?;
        bench.stored = winners;
        for (name, set) in &sets {
            let set: Vec<_> = set.iter().copied().filter(known).collect();
            if set.is_empty() {
                continue;
            }
            for rows in ROWS {
                let arms = [Arm::Best, Arm::Again, Arm::Read, Arm::Rounded, Arm::Picked];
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
