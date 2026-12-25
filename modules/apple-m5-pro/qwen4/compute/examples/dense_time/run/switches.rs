//! What it costs to follow a product with one of another kernel. The same matrices
//! run in the order of a pass and sorted by shape, with the module's kernels and with
//! as few kernels as the formats allow. Every product waits for the one before.

use super::{print, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Shape};
use std::error::Error;

const ROWS: [usize; 4] = [1, 2, 4, 8];

/// One kernel for a format, where the sizes of the matrix allow it.
pub fn few(shape: Shape, rows: usize) -> Choice {
    let parts = if shape.inputs == 256 { 4 } else { 8 };
    if rows <= 2 {
        return Choice::lanes(8, parts).spread().decode(if matches!(shape.format, Format::F32 | Format::BF16) { Decode::Centred } else { Decode::Mantissa });
    }
    match shape.format {
        Format::F32 | Format::BF16 => Choice::units(8, parts).spread().rounded(),
        Format::Q5_K => Choice::over_bf16(shape, rows),
        _ => Choice { direct: true, short: rows <= 8, ..Choice::units(8, parts).spread().rounded().decode(Decode::Subnormal) },
    }
}

pub fn run(bench: &mut Bench<'_>, families: Vec<Family>, projections: Vec<usize>, rounds: usize) -> Result<(), Box<dyn Error>> {
    for rows in ROWS {
        let mut wanted = Vec::new();
        for (_, shape, _) in &families {
            wanted.extend([Choice::new(*shape, rows), Choice::over_bf16(*shape, rows), few(*shape, rows)].map(|choice| (*shape, choice, rows)));
        }
        // Two kernels that do the same work, for one family.
        let (name, shape, set) = families.iter().find(|(_, shape, _)| shape.format == Format::Q5_K).ok_or("No matrix is Q5_K")?;
        let twins = [Decode::Mantissa, Decode::Centred].map(|decode| if rows <= 2 {
            Choice::lanes(4, 8).spread().decode(decode)
        } else {
            Choice { short: rows <= 8, direct: true, ..Choice::units(8, 8).spread().rounded().decode(decode) }
        });
        wanted.extend(twins.map(|choice| (*shape, choice, rows)));
        bench.compile(&wanted)?;
        let arms = [Arm::Own(twins[0]), Arm::Own(twins[1]), Arm::Turns(twins[0], twins[1])];
        let times = bench.rounds(set, &arms, rows, true, rounds)?;
        print(&format!("turns {name}"), bench.bytes(set), rows, true, &arms, times);

        let mut by_shape = projections.clone();
        by_shape.sort_by_key(|&at| families.iter().position(|(_, _, set)| set.contains(&at)));
        for (name, set) in [("as in a pass", &projections), ("by shape", &by_shape)] {
            let arms = [Arm::Best, Arm::Again, Arm::Read, Arm::Rounded, Arm::Few];
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(&format!("projections, {name}"), bench.bytes(set), rows, true, &arms, times);
        }
        for (name, shape, set) in families.iter().filter(|(_, _, set)| projections.contains(&set[0])) {
            let arms = [Arm::Best, Arm::Rounded, Arm::Few];
            let times = bench.rounds(set, &arms, rows, true, rounds)?;
            print(name, bench.bytes(set), rows, true, &arms, times);
            debug_assert!(set.iter().all(|&at| bench.all[at].shape == *shape));
        }
    }
    Ok(())
}
