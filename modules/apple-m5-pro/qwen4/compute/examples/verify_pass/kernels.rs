use super::time::{keep, median, read, Text};
use crate::trees::{pass, Kind};
use lwie_qwen4_metal::engine::{Engine, Replay, Settings};
use lwie_qwen4_metal::metal::{Kernel, Played};
use lwie_qwen4_metal::order::{changes, Order};
use lwie_qwen4_metal::qwen4::LAYERS;
use std::io;

/// A replay needs two scratches for each block.
pub fn prepare(settings: &mut Settings) {
    settings.experts.scratches = 2 * LAYERS;
}

/// The fewest dispatches of a kernel whose own cost is measured.
const OFTEN: usize = 5;

struct Arm {
    name: String,
    replay: Replay,
}

fn arm(name: String, order: Order, apart: bool) -> Arm {
    Arm {
        name,
        replay: Replay {
            played: Played { order, apart },
            ..Replay::WHOLE
        },
    }
}

fn arms() -> Vec<Arm> {
    vec![
        arm("as run".into(), Order::AsRun, false),
        arm("again".into(), Order::AsRun, false),
        arm("by kernel".into(), Order::ByKernel, false),
        arm("in blocks".into(), Order::InBlocks, false),
        arm("apart".into(), Order::AsRun, true),
        arm("apart, by kernel".into(), Order::ByKernel, true),
    ]
}

/// The same comparison for each kernel that a pass runs often: all its groups stand
/// together, and the others keep their order. So only this kernel finds its code there.
fn each(table: &[Kernel]) -> Vec<Arm> {
    let mut arms = vec![
        arm("as run".into(), Order::AsRun, false),
        arm("again".into(), Order::AsRun, false),
    ];
    let mut found: Vec<&Kernel> = Vec::new();
    for kernel in table {
        if found.contains(&kernel) {
            continue;
        }
        let dispatches = table.iter().filter(|one| *one == kernel).count();
        if dispatches >= OFTEN {
            arms.push(arm(
                format!("{} {}, {dispatches} dispatches", found.len(), kernel.name),
                Order::Together(found.len()),
                false,
            ));
        }
        found.push(kernel);
    }
    arms
}

/// Runs finished passes again, and gives the kernels of the first arm. In every pass each
/// arm runs once, from another first arm and in turn forward and backward, so that each
/// is compared with the first of its pass.
fn compare(engine: &mut Engine, text: &Text, rows: usize, arms: &[Arm]) -> io::Result<Vec<Kernel>> {
    let (mut session, mut spare) = (engine.session()?, engine.session()?);
    read(engine, &mut session, &text.tokens[..text.from])?;
    let mut times = vec![Vec::with_capacity(text.passes); arms.len()];
    let mut counts = vec![(0, 0, 0); arms.len()];
    let mut table = Vec::new();
    for index in 0..text.passes {
        let own = pass(
            Kind::Tree,
            &text.tokens,
            &text.best,
            session.tokens() as usize,
            rows,
        );
        // The second time every expert is there.
        engine.verify(&mut session, &own.tokens, &own.parents)?;
        keep(engine, &mut session, &[])?;
        let stepped = engine.verify(&mut session, &own.tokens, &own.parents)?;
        for turn in 0..if stepped.reads == 0 { arms.len() } else { 0 } {
            let place = if index % 2 == 0 {
                turn
            } else {
                arms.len() - 1 - turn
            };
            let arm = (index / 2 + place) % arms.len();
            let (time, kernels) = engine.replay(&session, &mut spare, arms[arm].replay)?;
            times[arm].push((time.end - time.start) * 1e3);
            counts[arm] = (time.dispatches, time.barriers, changes(&kernels));
            if arm == 0 {
                table = kernels;
            }
        }
        keep(engine, &mut session, &own.kept)?;
    }
    println!(
        "# {rows} rows: {} of {} passes missed no expert",
        times[0].len(),
        text.passes
    );
    if times[0].len() < 2 {
        return Err(io::Error::other("Too few passes found every expert"));
    }
    for ((arm, own), (dispatches, barriers, changes)) in arms.iter().zip(&times).zip(counts) {
        let less: Vec<_> = times[0]
            .iter()
            .zip(own)
            .map(|(whole, own)| whole - own)
            .collect();
        let count = less.len() as f64;
        let mean = less.iter().sum::<f64>() / count;
        let error =
            (less.iter().map(|one| (one - mean).powi(2)).sum::<f64>() / (count - 1.0) / count)
                .sqrt();
        println!(
            "{rows}\t{}\t{dispatches}\t{barriers}\t{changes}\t{:.3}\t{:.3}\t{mean:.3}\t{error:.3}",
            arm.name,
            median(own.clone()),
            median(less),
        );
    }
    Ok(table)
}

pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("rows\tarm\tdispatches\tbarriers\tchanges\tmedian\tless than as run\tmean less\tstandard error");
    for rows in [1, 4, 8] {
        let table = compare(engine, text, rows, &arms())?;
        compare(engine, text, rows, &each(&table))?;
    }
    Ok(())
}
