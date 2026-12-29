//! What it costs to follow a product with one of another kernel. The same matrices
//! run in the order of a pass and sorted by shape, with the module's kernels and with
//! as few kernels as the formats allow. `cycles` tells what of a change costs. Every product waits for the one before.

use super::{print, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Kernel, Shape};
use std::error::Error;

const ROWS: [usize; 4] = [1, 2, 4, 8];

/// One kernel for a format, where the sizes of the matrix allow it.
pub fn few(shape: Shape, rows: usize) -> Choice {
    let parts = if shape.inputs == 256 { 4 } else { 8 };
    if rows <= 2 {
        return Choice::lanes(8, parts).spread().decode(
            if matches!(shape.format, Format::F32 | Format::BF16) {
                Decode::Centred
            } else {
                Decode::Mantissa
            },
        );
    }
    match shape.format {
        Format::F32 | Format::BF16 => Choice::units(8, parts).spread().rounded(),
        Format::Q5_K => Choice::over_bf16(shape, rows),
        _ => Choice {
            direct: true,
            short: rows <= 8,
            ..Choice::units(8, parts)
                .spread()
                .rounded()
                .decode(Decode::Subnormal)
        },
    }
}

/// A family of large matrices and one of small ones.
const CYCLED: [Shape; 2] = [
    Shape {
        format: Format::Q5_K,
        inputs: 2048,
        outputs: 12_288,
    },
    Shape {
        format: Format::Q8_0,
        inputs: 2048,
        outputs: 512,
    },
];

/// Several kernels in turn over one family. The copies have the same code in pipelines
/// of their own. The others do the same work with other code and one size of group, and
/// the last of them change that size and the memory of a group too. Each also runs alone,
/// so that a cycle can be compared with the mean of its kernels.
fn cycles(
    bench: &mut Bench<'_>,
    name: &str,
    shape: Shape,
    set: &[usize],
    rows: usize,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    let base = if rows <= 2 {
        Choice::lanes(8, 8)
    } else {
        Choice::units(8, 8)
    };
    let of = |simds, spread, decode| Choice {
        simds,
        spread,
        decode,
        ..base
    };
    let all = [
        of(8, true, Decode::Mantissa),
        of(8, true, Decode::Centred),
        of(8, false, Decode::Mantissa),
        of(8, false, Decode::Centred),
        of(16, true, Decode::Mantissa),
        of(16, true, Decode::Centred),
        of(32, true, Decode::Mantissa),
        of(32, true, Decode::Centred),
    ];
    bench.cycle = all
        .into_iter()
        .filter(|choice| choice.valid(shape) && choice.fits(shape, rows))
        .collect();
    bench.compile(
        &bench
            .cycle
            .iter()
            .map(|&choice| (shape, choice, rows))
            .collect::<Vec<_>>(),
    )?;
    bench.copies = (0..8)
        .map(|_| Kernel::new(&bench.device, shape, all[0], rows, false))
        .collect::<Result<_, _>>()?;
    let mut arms = vec![
        Arm::Own(all[0]),
        Arm::Copies(1),
        Arm::Copies(2),
        Arm::Copies(4),
        Arm::Copies(8),
        Arm::Warmed(8),
    ];
    arms.extend(bench.cycle[1..].iter().copied().map(Arm::Own));
    arms.extend(
        [2, 4, 6, 8]
            .into_iter()
            .filter(|&count| count <= bench.cycle.len())
            .map(Arm::Cycle),
    );
    let times = bench.rounds(set, &arms, rows, true, rounds)?;
    print(
        &format!("cycles {name}"),
        bench.bytes(set),
        rows,
        true,
        &arms,
        times,
    );
    Ok(())
}

pub fn run(
    bench: &mut Bench<'_>,
    families: Vec<Family>,
    projections: Vec<usize>,
    rounds: usize,
) -> Result<(), Box<dyn Error>> {
    for rows in ROWS {
        let mut wanted = Vec::new();
        for (_, shape, _) in &families {
            wanted.extend(
                [
                    Choice::new(*shape, rows),
                    Choice::over_bf16(*shape, rows),
                    few(*shape, rows),
                ]
                .map(|choice| (*shape, choice, rows)),
            );
        }
        // Two kernels that do the same work, for one family.
        let (name, shape, set) = families
            .iter()
            .find(|(_, shape, _)| shape.format == Format::Q5_K)
            .ok_or("No matrix is Q5_K")?;
        let twins = [Decode::Mantissa, Decode::Centred].map(|decode| {
            if rows <= 2 {
                Choice::lanes(4, 8).spread().decode(decode)
            } else {
                Choice {
                    short: rows <= 8,
                    direct: true,
                    ..Choice::units(8, 8).spread().rounded().decode(decode)
                }
            }
        });
        wanted.extend(twins.map(|choice| (*shape, choice, rows)));
        bench.compile(&wanted)?;
        let arms = [
            Arm::Own(twins[0]),
            Arm::Own(twins[1]),
            Arm::Turns(twins[0], twins[1]),
        ];
        let times = bench.rounds(set, &arms, rows, true, rounds)?;
        print(
            &format!("turns {name}"),
            bench.bytes(set),
            rows,
            true,
            &arms,
            times,
        );

        for shape in CYCLED {
            let Some((name, shape, set)) = families.iter().find(|(_, own, _)| *own == shape) else {
                continue;
            };
            cycles(bench, name, *shape, set, rows, rounds)?;
        }

        let mut by_shape = projections.clone();
        by_shape.sort_by_key(|&at| families.iter().position(|(_, _, set)| set.contains(&at)));
        for (name, set) in [("as in a pass", &projections), ("by shape", &by_shape)] {
            let arms = [Arm::Best, Arm::Again, Arm::Read, Arm::Rounded, Arm::Few];
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(
                &format!("projections, {name}"),
                bench.bytes(set),
                rows,
                true,
                &arms,
                times,
            );
        }
        for (name, shape, set) in families
            .iter()
            .filter(|(_, _, set)| projections.contains(&set[0]))
        {
            let arms = [Arm::Best, Arm::Rounded, Arm::Few];
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(set), rows, true, &arms, times);
            debug_assert!(set.iter().all(|&at| bench.all[at].shape == *shape));
        }
    }
    Ok(())
}
