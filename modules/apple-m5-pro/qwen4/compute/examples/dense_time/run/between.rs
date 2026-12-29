//! The products of a pass of three rows, which runs the kernels of four, against
//! kernels of its own. Every product waits for the one before.

use super::{choices, median, print, Arm, Bench, Family};
use lwie_qwen4_metal::dense_product::{row_class, Choice};
use std::error::Error;

const ROWS: usize = 3;
/// Passes on both sides of the steps in the time of the module's choices.
const AROUND: [usize; 6] = [2, 3, 4, 8, 9, 16];
/// Arms of the screen, in registers and in the matrix units, that new rounds time again.
const KEPT: usize = 3;

pub fn run(
    bench: &mut Bench<'_>,
    families: Vec<Family>,
    projections: Vec<usize>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    let mut picked = Vec::new();
    for (name, shape, set) in &families {
        let [two, four] = [2, 4].map(|rows| Choice::new(*shape, rows));
        let mut own = choices(*shape);
        own.retain(|choice| choice.tiles && !choice.rounded);
        own.extend(
            [two, four]
                .into_iter()
                .filter(|choice| !own.contains(choice))
                .collect::<Vec<_>>(),
        );
        own.retain(|choice| choice.fits(*shape, ROWS));
        let mut wanted: Vec<_> = own.iter().map(|&choice| (*shape, choice, ROWS)).collect();
        wanted.push((*shape, four, row_class(ROWS)));
        bench.compile(&wanted)?;

        let mut arms = vec![Arm::Best, Arm::Again, Arm::Read];
        arms.extend(own.iter().copied().map(Arm::Own));
        let times = bench.rounds(set, &arms, ROWS, true, 2)?;
        print(
            &format!("screen {name}"),
            bench.bytes(set),
            ROWS,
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
        let mut last: Vec<_> = [two, four]
            .into_iter()
            .filter(|choice| choice.fits(*shape, ROWS))
            .collect();
        for matrix in [false, true] {
            last.extend(
                fastest
                    .iter()
                    .map(|(_, choice)| *choice)
                    .filter(|choice| choice.matrix == matrix)
                    .take(KEPT),
            );
        }
        let mut seen = Vec::new();
        last.retain(|choice| {
            !seen.contains(choice) && {
                seen.push(*choice);
                true
            }
        });
        arms.truncate(3);
        arms.extend(last.iter().copied().map(Arm::Own));
        let times = bench.rounds(set, &arms, ROWS, true, rounds)?;
        print(name, bench.bytes(set), ROWS, true, &arms, times.clone());
        let winner = last
            .iter()
            .zip(times.into_iter().skip(3))
            .map(|(choice, mut times)| (median(&mut times), *choice))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or("No kernel fits three rows")?
            .1;
        bench.stored.insert((*shape, ROWS, true), winner);
        picked.push((*shape, winner, ROWS));
        bench.kernels.clear();
    }

    picked.extend(families.iter().flat_map(|(_, shape, _)| {
        AROUND.map(|rows| (*shape, Choice::new(*shape, rows), row_class(rows)))
    }));
    bench.compile(&picked)?;
    // The sets hold every family only when no name leaves one out.
    let known = |at: &usize| families.iter().any(|(_, _, set)| set.contains(at));
    let sets = [
        ("projections", projections),
        ("pass", (0..bench.all.len()).collect()),
    ];
    for (name, mut set) in sets {
        set.retain(known);
        if set.is_empty() {
            continue;
        }
        for rows in AROUND {
            let mut arms = vec![Arm::Best, Arm::Again, Arm::Read];
            if rows == ROWS {
                arms.push(Arm::Picked);
            }
            let times = bench.rounds(&set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(&set), rows, true, &arms, times);
        }
    }
    Ok(())
}
