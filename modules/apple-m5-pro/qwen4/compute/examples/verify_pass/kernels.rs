use super::time::{keep, median, read, Text};
use crate::trees::{pass, Kind};
use lwie_qwen4_metal::engine::{Engine, Replay, Settings};
use lwie_qwen4_metal::metal::{Device, Kernel, Played, Variant};
use lwie_qwen4_metal::order::{changes, Order};
use lwie_qwen4_metal::qwen4::LAYERS;
use std::io;

/// The other ways to compile the kernels. Those with one row serve no larger pass.
const VARIANTS: [Variant; 5] = [
    Variant { name: "small", small: true, macros: &[] },
    Variant { name: "lean", small: false, macros: &[("LEAN", 1)] },
    Variant { name: "lean, one down", small: false, macros: &[("LEAN", 1), ("ONE_DOWN", 1)] },
    Variant { name: "lean, one row", small: false, macros: &[("LEAN", 1), ("MOST_TILE", 1)] },
    Variant { name: "lean, one row, one down", small: false, macros: &[("LEAN", 1), ("MOST_TILE", 1), ("ONE_DOWN", 1)] },
];

/// The variants that a pass of `rows` rows can use.
fn usable(rows: usize) -> impl Iterator<Item = usize> {
    (0..VARIANTS.len()).filter(move |&index| rows == 1 || VARIANTS[index].macros.iter().all(|(name, _)| *name != "MOST_TILE"))
}

/// What the engine needs before it compiles its kernels.
pub fn prepare(device: &Device, settings: &mut Settings) {
    settings.experts.scratches = 2 * LAYERS;
    device.compile_variants(VARIANTS.to_vec());
}

/// Passes that compare the bits of a variant with the usual ones.
const PASSES: usize = 16;

/// The fewest dispatches of a kernel whose own cost is measured.
const OFTEN: usize = 5;

struct Arm {
    name: String,
    replay: Replay,
    variant: Option<usize>,
}

fn arms(rows: usize) -> Vec<Arm> {
    let whole = Replay::WHOLE;
    let arm = |name: &str, order, apart, without_empty, variant| {
        Arm { name: String::from(name), replay: Replay { played: Played { order, apart, without_empty, warm: 0 }, ..whole }, variant }
    };
    let mut arms = vec![
        arm("as run", Order::AsRun, false, false, None),
        arm("again", Order::AsRun, false, false, None),
        arm("by kernel", Order::ByKernel, false, false, None),
        arm("in blocks", Order::InBlocks, false, false, None),
        arm("apart", Order::AsRun, true, false, None),
        arm("apart, by kernel", Order::ByKernel, true, false, None),
        arm("no empty", Order::AsRun, false, true, None),
        // Tells the price of the kernels alone from that of their changes.
        arm("small, by kernel", Order::ByKernel, false, false, Some(0)),
    ];
    arms.extend([("warm 1", 1), ("warm 20", 20), ("warm 40", 40)].map(|(name, warm)| {
        Arm { name: String::from(name), replay: Replay { played: Played { warm, ..whole.played }, ..whole }, variant: None }
    }));
    arms.extend(usable(rows).map(|index| arm(VARIANTS[index].name, Order::AsRun, false, false, Some(index))));
    arms
}

/// The same comparison for each kernel that a pass runs often: all its groups stand
/// together, and the others keep their order. So only this kernel finds its code there.
fn each(table: &[Kernel]) -> Vec<Arm> {
    let whole = Replay::WHOLE;
    let arm = |name, order| Arm { name, replay: Replay { played: Played { order, ..whole.played }, ..whole }, variant: None };
    let mut arms = vec![arm("as run".into(), Order::AsRun), arm("again".into(), Order::AsRun)];
    let mut found: Vec<&Kernel> = Vec::new();
    for kernel in table {
        if found.contains(&kernel) {
            continue;
        }
        let dispatches = table.iter().filter(|one| *one == kernel).count();
        if dispatches >= OFTEN {
            arms.push(arm(format!("{} {}, {dispatches} dispatches", found.len(), kernel.name()), Order::Together(found.len())));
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
    Ok(table)
}

pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    let mut tables = Vec::new();
    println!("rows\tarm\tdispatches\tbarriers\tchanges\tmedian\tless than as run\tmean less\tstandard error");
    for rows in [1, 4, 8] {
        let table = compare(engine, text, rows, &arms(rows))?;
        compare(engine, text, rows, &each(&table))?;
        tables.push((rows, table));
        bits(engine, text, rows)?;
    }
    for (rows, table) in tables {
        kernels(engine.device(), rows, &table);
    }
    Ok(())
}

/// Whether passes with other kernels give the same rows and tokens.
fn bits(engine: &mut Engine, text: &Text, rows: usize) -> io::Result<()> {
    let mut usual = Vec::new();
    for variant in [None].into_iter().chain(usable(rows).map(Some)) {
        let mut session = engine.session()?;
        read(engine, &mut session, &text.tokens[..text.from])?;
        engine.device().use_variant(variant);
        let mut own = Vec::with_capacity(PASSES);
        for _ in 0..PASSES.min(text.passes) {
            let tree = pass(Kind::Tree, &text.tokens, &text.best, session.tokens() as usize, rows);
            let best = engine.verify(&mut session, &tree.tokens, &tree.parents)?.best;
            own.push((best, (0..rows).map(|row| engine.hidden_after(row)).collect::<Vec<_>>()));
            keep(engine, &mut session, &tree.kept)?;
        }
        engine.device().use_variant(None);
        let Some(variant) = variant else {
            usual = own;
            continue;
        };
        let equal = usual.iter().zip(&own).filter(|(usual, own)| usual == own).count();
        println!("# {rows} rows, {}: the same bits in {equal} of {} passes", VARIANTS[variant].name, own.len());
    }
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
    println!("rows\tkernel\tdispatches\tempty\tbytes\t{}", VARIANTS.map(|one| one.name).join("\t"));
    for (kernel, dispatches, empty) in table {
        let bytes = match kernel.code_bytes(device) {
            Ok(bytes) => bytes.iter().map(|one| one.map_or("none".into(), |bytes| bytes.to_string())).collect::<Vec<_>>().join("\t"),
            Err(error) => error.to_string(),
        };
        println!("{rows}\t{}\t{dispatches}\t{empty}\t{bytes}", kernel.name());
    }
}
