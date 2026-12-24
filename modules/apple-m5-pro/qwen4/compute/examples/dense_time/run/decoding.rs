//! What a weight costs on its way from the file's bits into the matrix units, for
//! the families whose time grows most with the rows of a pass.

use super::{median, print, Arm, Bench, Family, RISING};
use lwie_qwen4_metal::dense_product::{Choice, Decode, Shape};
use std::error::Error;

const ROWS: [usize; 3] = [4, 8, 16];
/// Arms of the screen that new rounds time again.
const KEPT: usize = 4;

/// Every way to decode, over rows of f32, over rows of BF16 and over rows of BF16
/// that the units read themselves.
fn choices(shape: Shape, rows: usize) -> Vec<Choice> {
    let new = Choice::new(shape, rows);
    let mut groups = vec![(4, 4, true), (8, 4, true), (8, 8, false), (8, 8, true)];
    if new.matrix {
        groups.push((new.simds, new.parts, new.spread));
    }
    groups.sort_unstable();
    groups.dedup();
    let mut all = Vec::new();
    for (simds, parts, spread) in groups {
        for (rounded, direct, short) in [(false, false, false), (true, false, false), (true, true, false), (true, true, true)] {
            for blocks in [false, true] {
                for decode in [Decode::Centred, Decode::Offset, Decode::Unpacked, Decode::Half, Decode::Alone, Decode::Skipped] {
                    let choice = Choice { spread, rounded, direct, short, blocks, decode, ..Choice::units(simds, parts) };
                    // The two parts of the time need no arm for each way to load a row.
                    let part = matches!(decode, Decode::Alone | Decode::Skipped);
                    if choice.valid(shape) && choice.fits(rows) && !(part && (blocks || !direct)) {
                        all.push(choice);
                    }
                }
            }
        }
    }
    all
}

pub fn run(bench: &mut Bench<'_>, families: Vec<Family>, rounds: usize) -> Result<(), Box<dyn Error>> {
    for (name, shape, set) in families.iter().filter(|(_, shape, _)| RISING.contains(shape)) {
        for rows in ROWS {
            let mut wanted: Vec<_> = choices(*shape, rows).into_iter().map(|choice| (*shape, choice, rows)).collect();
            wanted.push((*shape, Choice::new(*shape, rows), rows));
            bench.compile(&wanted)?;
            for chain in [false, true] {
                let mut arms = vec![Arm::Best, Arm::Again, Arm::Read];
                arms.extend(choices(*shape, rows).into_iter().map(Arm::Own));
                let times = bench.rounds(set, &arms, rows, chain, 4)?;
                print(&format!("screen {name}"), bench.bytes(set), rows, chain, &arms, times.clone());
                // New rounds, so that the choice from the screen does not favour its winner.
                let mut fastest: Vec<_> = arms.iter().zip(times).filter_map(|(arm, mut times)| match arm {
                    Arm::Own(choice) if !matches!(choice.decode, Decode::Alone | Decode::Skipped) => Some((median(&mut times), *arm)),
                    _ => None,
                }).collect();
                fastest.sort_by(|a, b| a.0.total_cmp(&b.0));
                arms.truncate(3);
                arms.extend(fastest.iter().take(KEPT).map(|(_, arm)| *arm));
                // Rows of f32 stay an option if the kernels before pay too much for BF16.
                let exact = fastest.iter().map(|(_, arm)| *arm).find(|arm| matches!(arm, Arm::Own(choice) if !choice.rounded));
                if let Some(arm) = exact.filter(|arm| !arms.contains(arm)) {
                    arms.push(arm);
                }
                let times = bench.rounds(set, &arms, rows, chain, rounds)?;
                print(name, bench.bytes(set), rows, chain, &arms, times);
            }
        }
        bench.kernels.clear();
    }
    Ok(())
}
