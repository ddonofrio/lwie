//! The products before the mixers with the outputs of a whole head in each threadgroup, as a
//! kernel needs them that does the work of the head inside the product (issue 162). No arm does
//! that work, so an arm shows what the grid costs against the engine's own, alone and in the
//! order of a pass. The wait that a joined kernel saves has to be more.

use super::{median, print, Arm, Bench, Family};
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Shape};
use std::collections::HashMap;
use std::error::Error;

const ROWS: [usize; 3] = [1, 2, 4];
const SCREEN: usize = 4;
/// Arms of the screen that new rounds time again, among those with the engine's bits and
/// among the others.
const KEPT: usize = 2;
/// Outputs of the queries and keys of the 16 key heads. Each has two value heads, and with a
/// group for each value head these outputs are computed twice.
pub const AGAIN: usize = 4096;

/// The ends of the names of the products that run beside the one before.
const BESIDE: [&str; 5] = ["ssm_beta_alpha.weight", "attn_k.weight", "attn_v.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"];

/// The matrices of one shape before the mixers.
struct Work {
    shape: Shape,
    /// The ends of their names.
    names: &'static [&'static str],
    /// Outputs of a group.
    outputs: usize,
    twice: bool,
}

const RECURRENT: Shape = Shape { format: Format::Q5_K, inputs: 2048, outputs: 12_288 };
const QKV: &[&str] = &["attn_qkv_gate.weight"];
const WORK: [Work; 4] = [
    // Query, key, and the values and gates of both value heads, 128 of each.
    Work { shape: RECURRENT, names: QKV, outputs: 768, twice: false },
    // Query, key, value and gate of a value head.
    Work { shape: RECURRENT, names: QKV, outputs: 512, twice: true },
    // The attention's heads, with a query apart from its gate.
    Work { shape: Shape { format: Format::Q8_0, inputs: 2048, outputs: 8192 }, names: &["attn_q.weight"], outputs: 256, twice: false },
    Work { shape: Shape { format: Format::Q8_0, inputs: 2048, outputs: 512 }, names: &["attn_k.weight", "attn_v.weight"], outputs: 256, twice: false },
];

/// What the engine runs: rows of BF16 from two rows on (`Rounded::FASTEST`).
pub fn engine(shape: Shape, rows: usize) -> Choice {
    if rows > 1 { Choice::over_bf16(shape, rows) } else { Choice::new(shape, rows) }
}

/// Splits that give a group the outputs of `work`.
fn choices(work: &Work, rows: usize) -> Vec<Choice> {
    let engine = engine(work.shape, rows);
    let mut loads = vec![engine];
    if engine.matrix {
        loads.push(Choice { short: !engine.short, ..engine });
        loads.extend([Decode::LateHeld, Decode::Subnormal].map(|decode| Choice { decode, short: decode.late(), slim: false, ..engine }));
    } else {
        loads.extend([0, 1, 2].map(|ahead| engine.ahead(ahead)));
    }
    let mut all = Vec::new();
    for load in loads {
        for simds in [4, 8, 16, 32] {
            for parts in [engine.parts, 1, 2, 4, 8, 16] {
                let choice = Choice { simds, parts, spread: engine.spread && (parts > 1 || load.slim), ..load };
                let grouped = Some(choice).filter(|choice| choice.valid(work.shape)).and_then(|choice| choice.grouped(work.outputs));
                all.extend(grouped.filter(|choice| choice.fits(work.shape, rows) && !all.contains(choice)));
            }
        }
    }
    all
}

/// Whether a choice adds and rounds as the engine's does.
fn same_bits(choice: Choice, engine: Choice) -> bool {
    Choice { simds: engine.simds, turns: engine.turns, ahead: engine.ahead, ..choice } == engine
}

pub fn run(bench: &mut Bench<'_>, families: Vec<Family>, _: Vec<usize>, rounds: usize) -> Result<(), Box<dyn Error>> {
    let named = |bench: &Bench<'_>, names: &[&str]| -> Vec<usize> {
        let ends = |name: &str| names.iter().any(|end| name.strip_suffix(end).is_some_and(|front| front.ends_with('.')));
        (0..bench.all.len()).filter(|&at| ends(&bench.all[at].tensor.name)).collect()
    };
    bench.beside = named(bench, &BESIDE).into_iter().collect();
    println!("# {} products run beside the one before", bench.beside.len());

    for rows in ROWS {
        bench.compile(&families.iter().map(|(_, shape, _)| (*shape, engine(*shape, rows), rows)).collect::<Vec<_>>())?;
        // No matrix has another choice in the arm that repeats the first.
        bench.placed = vec![HashMap::new(); 4];
        for (index, work) in WORK.iter().enumerate() {
            let set = named(bench, work.names);
            if set.iter().any(|&at| bench.all[at].shape != work.shape) || set.is_empty() {
                return Err(format!("{:?} do not have the shape {:?}", work.names, work.shape).into());
            }
            let name = format!("{} by {}", work.names.join("+"), work.outputs);
            let (module, own) = (engine(work.shape, rows), choices(work, rows));
            bench.compile(&own.iter().map(|&choice| (work.shape, choice, rows)).collect::<Vec<_>>())?;
            let arm = |choice| if work.twice { Arm::Twice(choice) } else { Arm::Own(choice) };
            let mut arms = vec![Arm::Engine, Arm::Placed(0), Arm::Read];
            let fixed = arms.len();
            arms.extend(own.iter().copied().map(arm));
            let times = bench.rounds(&set, &arms, rows, true, SCREEN)?;
            print(&format!("screen {name}"), bench.bytes(&set), rows, true, &arms, times.clone());
            let mut fastest: Vec<_> = own.iter().zip(times.into_iter().skip(fixed)).map(|(choice, mut times)| (median(&mut times), *choice)).collect();
            fastest.sort_by(|a, b| a.0.total_cmp(&b.0));

            // New rounds, so that the choice from the screen does not favour its winner.
            let last: Vec<_> = [true, false].into_iter()
                .flat_map(|same| fastest.iter().map(|(_, choice)| *choice).filter(move |&choice| same_bits(choice, module) == same).take(KEPT)).collect();
            arms.truncate(fixed);
            arms.extend(last.iter().copied().map(arm));
            let times = bench.rounds(&set, &arms, rows, true, rounds)?;
            print(&name, bench.bytes(&set), rows, true, &arms, times.clone());
            if work.twice {
                continue;
            }
            let winner = last.iter().zip(times.into_iter().skip(fixed)).map(|(choice, mut times)| (median(&mut times), *choice))
                .min_by(|a, b| a.0.total_cmp(&b.0)).ok_or("No kernel computes a whole head")?.1;
            for place in [if index == 0 { 1 } else { 2 }, 3] {
                bench.placed[place].extend(set.iter().map(|&at| (at, winner)));
            }
        }

        let attention = named(bench, &["attn_q.weight", "attn_k.weight", "attn_v.weight"]);
        let pass: Vec<_> = (0..bench.all.len()).collect();
        for (name, set, arms) in [
            ("queries, keys and values", attention, &[Arm::Engine, Arm::Placed(0), Arm::Placed(2)][..]),
            ("pass", pass, &[Arm::Engine, Arm::Placed(0), Arm::Placed(1), Arm::Placed(2), Arm::Placed(3)]),
        ] {
            let times = bench.rounds(&set, arms, rows, true, 2 * rounds)?;
            print(name, bench.bytes(&set), rows, true, arms, times);
        }
        bench.kernels.clear();
    }
    Ok(())
}
