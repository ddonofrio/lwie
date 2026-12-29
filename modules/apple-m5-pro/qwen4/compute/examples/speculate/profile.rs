//! Runs the passes of a recorded reply again, to time their parts.

use lwie_qwen4_metal::engine::{Engine, Form, Session, Stepped};
use lwie_qwen4_metal::metal::{Command, Device, Times};
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::speculation::{read_prompt, Cycle, Guesser, SIZES};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io;
use std::ops::Range;

/// The milliseconds in which at least one of the commands ran.
fn busy(times: &[Times]) -> f64 {
    let mut spans: Vec<_> = times.iter().map(|times| (times.start, times.end)).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut sum, mut until) = (0.0, f64::NEG_INFINITY);
    for (start, end) in spans {
        sum += (end - start.max(until)).max(0.0);
        until = until.max(end);
    }
    sum * 1e3
}

fn alone(device: &Device, encode: impl FnOnce(&mut Command) -> io::Result<()>) -> io::Result<f64> {
    let mut command = device.command()?;
    encode(&mut command)?;
    Ok(busy(&[command.commit().wait()?]))
}

/// Runs a pass that keeps no row.
fn pass(
    engine: &mut Engine,
    session: &mut Session,
    cycle: &Cycle,
    rows: usize,
    apart: bool,
) -> io::Result<Stepped<Vec<Vec<Candidate>>>> {
    engine.form = Form {
        apart,
        clocked: false,
        ..engine.form
    };
    let stepped = engine.verify(session, &cycle.tokens[..rows], &cycle.parents[..rows])?;
    alone(&engine.device().clone(), |command| {
        // SAFETY: the command ends before another pass.
        unsafe { engine.keep(command, session, &[]) }
    })?;
    Ok(stepped)
}

fn parts(stepped: &Stepped<Vec<Vec<Candidate>>>) -> Option<BTreeMap<String, f64>> {
    // A step of the host cuts a part in two, and the parts then have no names.
    (stepped.parts.len() == stepped.times.len()).then(|| {
        let mut sums = BTreeMap::new();
        for (part, times) in stepped.parts.iter().zip(&stepped.times) {
            *sums.entry(format!("{part:?}")).or_default() += busy(&[*times]);
        }
        sums
    })
}

/// Goes through the text of the cycles again and gives a line for each of those in
/// `measured`. Its pass runs once to bring its experts into memory, and then twice
/// as it is and once with each part in a command of its own. With `sizes`, so do
/// its first 1, 2, 4 and 8 rows, which are a tree too. A cycle whose pass ran twice has
/// no line, because the second run took another mechanism.
pub fn replay(
    device: &Device,
    engine: &mut Engine,
    mut guesser: impl Guesser,
    prompt: &[u32],
    cycles: &[Cycle],
    measured: Range<usize>,
    sizes: bool,
) -> io::Result<Vec<Value>> {
    let own = engine.form;
    let mut session = engine.session()?;
    read_prompt(
        device,
        engine,
        &mut session,
        &mut guesser,
        prompt,
        None,
        &[],
    )?;
    let mut text = prompt.to_vec();
    let mut kept: &[usize] = &[];
    let mut best = Vec::new();
    let mut found = Vec::new();
    for (index, cycle) in cycles.iter().enumerate().take(measured.end) {
        text.push(cycle.tokens[0]);
        let commit = if index == 0 {
            0.0
        } else {
            // SAFETY: the command ends before another pass.
            alone(device, |command| unsafe {
                engine.keep(command, &mut session, kept)
            })?
        };
        guesser.follow(&text, &best);
        let draft = alone(device, |command| {
            guesser.encode(command, &text, session.captures(), kept)
        })?;

        let all = cycle.tokens.len();
        if measured.contains(&index) && !cycle.lost {
            pass(engine, &mut session, cycle, all, false)?;
            let mut runs = Vec::new();
            for rows in SIZES
                .into_iter()
                .filter(|&rows| sizes && rows < all)
                .chain([all])
            {
                // Each way is as often the first of a cycle as another.
                let mut order = [("fused", false), ("again", false), ("apart", true)];
                order.rotate_left(index % 3);
                let mut run = json!({ "rows": rows });
                let mut best: Option<Vec<Vec<Candidate>>> = None;
                for (name, apart) in order {
                    let stepped = pass(engine, &mut session, cycle, rows, apart)?;
                    run[name] = json!({ "device": busy(&stepped.times), "missing": stepped.reads, "encode": stepped.encode.as_secs_f64() * 1e3 });
                    if apart {
                        run["parts"] = json!(parts(&stepped));
                    }
                    if best.get_or_insert_with(|| stepped.best.clone()) != &stepped.best {
                        return Err(io::Error::other(format!(
                            "The ways to run cycle {index} with {rows} rows give different scores"
                        )));
                    }
                }
                runs.push(run);
            }
            found.push(json!({ "cycle": index, "rows": all, "commit": commit, "draft": draft, "runs": runs }));
        }

        // The rows that stay have to be those of the last pass.
        engine.form = own;
        let stepped = engine.verify(&mut session, &cycle.tokens, &cycle.parents)?;
        kept = &cycle.kept;
        for (place, &row) in kept.iter().enumerate() {
            let next = kept
                .get(place + 1)
                .map(|&row| cycle.tokens[row])
                .or_else(|| cycles.get(index + 1).map(|cycle| cycle.tokens[0]));
            // The reply drew each token from the best ones after the one before.
            if next.is_some_and(|next| stepped.best[row].iter().all(|one| one.id != next)) {
                return Err(io::Error::other(format!(
                    "Cycle {index} no longer finds the token after row {row}"
                )));
            }
        }
        best = stepped.best;
        text.extend(kept[1..].iter().map(|&row| cycle.tokens[row]));
    }
    engine.form = own;
    Ok(found)
}
