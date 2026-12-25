use super::time::{keep, median, read, Text};
use crate::trees::{pass, Kind};
use lwie_qwen4_metal::engine::{Engine, Replay, Settings};
use lwie_qwen4_metal::metal::{Device, Kernel, Played, Variant};
use lwie_qwen4_metal::order::{changes, Order};
use lwie_qwen4_metal::qwen4::LAYERS;
use std::io;

const SMALL: usize = 0;

/// What the engine needs before it compiles its kernels.
pub fn prepare(device: &Device, settings: &mut Settings) {
    settings.experts.scratches = 2 * LAYERS;
    device.compile_variants(vec![Variant { name: "small", small: true, macros: &[] }]);
}

struct Arm {
    name: &'static str,
    replay: Replay,
    variant: Option<usize>,
}

fn arms() -> Vec<Arm> {
    let whole = Replay::WHOLE;
    let arm = |name, order, apart, without_empty, variant| {
        Arm { name, replay: Replay { played: Played { order, apart, without_empty }, ..whole }, variant }
    };
    vec![
        arm("as run", Order::AsRun, false, false, None),
        arm("again", Order::AsRun, false, false, None),
        arm("by kernel", Order::ByKernel, false, false, None),
        arm("in blocks", Order::InBlocks, false, false, None),
        arm("apart", Order::AsRun, true, false, None),
        arm("apart, by kernel", Order::ByKernel, true, false, None),
        arm("no empty", Order::AsRun, false, true, None),
        arm("small", Order::AsRun, false, false, Some(SMALL)),
        arm("small, by kernel", Order::ByKernel, false, false, Some(SMALL)),
    ]
}

/// Runs finished passes again. In every pass each arm runs once, from another first arm
/// and in turn forward and backward, so that each is compared with `as run` of its pass.
pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    let arms = arms();
    let mut tables = Vec::new();
    println!("rows\tarm\tdispatches\tbarriers\tchanges\tmedian\tless than as run\tmean less\tstandard error");
    for rows in [1, 4, 8] {
        let (mut session, mut spare) = (engine.session()?, engine.session()?);
        read(engine, &mut session, &text.tokens[..text.from])?;
        let mut times = vec![Vec::with_capacity(text.passes); arms.len()];
        let mut counts = vec![(0, 0, 0); arms.len()];
        let mut table = Vec::new();
        for index in 0..text.passes {
            let own = pass(Kind::Tree, &text.tokens, &text.best, session.tokens() as usize, rows);
            // The second time every expert is there.
            engine.verify(&mut session, &own.tokens, &own.parents)?;
            keep(engine, &mut session, &[])?;
            let stepped = engine.verify(&mut session, &own.tokens, &own.parents)?;
            for turn in 0..if stepped.reads == 0 { arms.len() } else { 0 } {
                let place = if index % 2 == 0 { turn } else { arms.len() - 1 - turn };
                let arm = (index / 2 + place) % arms.len();
                engine.device().use_variant(arms[arm].variant);
                let ran = engine.replay(&session, &mut spare, arms[arm].replay);
                engine.device().use_variant(None);
                let (time, kernels) = ran?;
                times[arm].push((time.end - time.start) * 1e3);
                counts[arm] = (time.dispatches, time.barriers, changes(&kernels));
                if arm == 0 {
                    table = kernels;
                }
            }
            keep(engine, &mut session, &own.kept)?;
        }
        println!("# {rows} rows: {} of {} passes missed no expert", times[0].len(), text.passes);
        if times[0].len() < 2 {
            return Err(io::Error::other("Too few passes found every expert"));
        }
        for ((arm, own), (dispatches, barriers, changes)) in arms.iter().zip(&times).zip(counts) {
            let less: Vec<_> = times[0].iter().zip(own).map(|(whole, own)| whole - own).collect();
            let count = less.len() as f64;
            let mean = less.iter().sum::<f64>() / count;
            let error = (less.iter().map(|one| (one - mean).powi(2)).sum::<f64>() / (count - 1.0) / count).sqrt();
            println!(
                "{rows}\t{}\t{dispatches}\t{barriers}\t{changes}\t{:.3}\t{:.3}\t{mean:.3}\t{error:.3}",
                arm.name, median(own.clone()), median(less),
            );
        }
        tables.push((rows, table));
        bits(engine, text, rows)?;
    }
    for (rows, table) in tables {
        kernels(engine.device(), rows, &table);
    }
    Ok(())
}

/// Whether passes with the small kernels give the same rows and tokens.
fn bits(engine: &mut Engine, text: &Text, rows: usize) -> io::Result<()> {
    let mut found = Vec::new();
    for variant in [None, Some(SMALL)] {
        engine.device().use_variant(variant);
        let mut session = engine.session()?;
        read(engine, &mut session, &text.tokens[..text.from])?;
        let mut own = Vec::with_capacity(text.passes);
        for _ in 0..text.passes {
            let tree = pass(Kind::Tree, &text.tokens, &text.best, session.tokens() as usize, rows);
            let best = engine.verify(&mut session, &tree.tokens, &tree.parents)?.best;
            own.push((best, (0..rows).map(|row| engine.hidden_after(row)).collect::<Vec<_>>()));
            keep(engine, &mut session, &tree.kept)?;
        }
        found.push(own);
    }
    engine.device().use_variant(None);
    let equal = found[0].iter().zip(&found[1]).filter(|(usual, small)| usual == small).count();
    println!("# {rows} rows: the small kernels give the same bits in {equal} of {} passes", text.passes);
    Ok(())
}

/// The kernels of a pass, with the bytes of a file that has one of them alone.
fn kernels(device: &Device, rows: usize, ran: &[Kernel]) {
    let mut table: Vec<(&Kernel, usize, usize)> = Vec::new();
    for kernel in ran {
        let index = table.iter().position(|(one, ..)| *one == kernel).unwrap_or_else(|| {
            table.push((kernel, 0, 0));
            table.len() - 1
        });
        table[index].1 += 1;
        table[index].2 += usize::from(kernel.empty);
    }
    println!("rows\tkernel\tdispatches\tempty\tbytes\tbytes small");
    for (kernel, dispatches, empty) in table {
        let bytes = match kernel.code_bytes(device) {
            Ok(bytes) => bytes.iter().map(|one| one.map_or("none".into(), |bytes| bytes.to_string())).collect::<Vec<_>>().join("\t"),
            Err(error) => error.to_string(),
        };
        println!("{rows}\t{}\t{dispatches}\t{empty}\t{bytes}", kernel.name());
    }
}
