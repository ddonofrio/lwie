//! Times the forms of the expert products in whole passes.

use super::time::{keep, median, read, Text, FIRST};
use super::trees::{pass, Kind};
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::expert_step::{ExpertStep, Form, Matrices, Options};
use std::error::Error;

/// Times of one pass, in milliseconds.
#[derive(Clone, Copy)]
struct Times {
    device: f64,
    total: f64,
}

/// A name and the expert step with that form.
type Arm = (&'static str, ExpertStep);

/// With `--short`, the forms with less code against the usual one. Every form runs the same passes, one after the other, with every expert in memory.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (plain, usual) = (Form::PLAIN, Form::default());
    let forms = if arguments.iter().any(|argument| argument == "--short") { vec![
        ("usual", usual),
        ("again", usual),
        ("short units", Form { short_units: true, ..usual }),
        ("short lanes", Form { short_lanes: true, ..usual }),
        ("short route", Form { short_route: true, ..usual }),
        ("short", Form { short_units: true, short_lanes: true, short_route: true, ..usual }),
    ] } else { vec![
        ("plain", plain),
        ("again", plain),
        ("narrow", Form { narrow: true, ..plain }),
        ("narrow-wide", Form { ahead: false, rounded: false, ..usual }),
        ("unrounded", Form { rounded: false, ..usual }),
        ("usual", usual),
        ("shared tiles", Form { tiled_shared: true, ..usual }),
    ] };
    let mut arms = forms.into_iter()
        .map(|(name, form)| Ok((name, ExpertStep::new(engine.device(), &Options { form, ..Options::default() })?)))
        .collect::<Result<Vec<Arm>, std::io::Error>>()?;
    let sizes = arguments.iter().position(|argument| argument == "--rows").map(|at| {
        arguments.get(at + 1).ok_or("--rows needs sizes")?.split(',').map(|size| Ok(size.parse()?)).collect::<Result<Vec<usize>, Box<dyn Error>>>()
    }).transpose()?.unwrap_or_else(|| vec![1, 2, 4, 8, 16]);
    println!("rows\tarm\tpasses\tdevice\ttotal\tless device\tlower quarter\tupper quarter\tfirst half\tsecond half\tless total\trepeated");
    let mut tiled = engine.tiled_shared()?;
    for rows in sizes {
        compare(engine, text, rows, &mut arms, &mut tiled)?;
    }
    Ok(())
}

/// The differences are those from the first arm in the same pass, and the figures
/// their medians. A pass in which an arm reads an expert or runs again does not count.
fn compare(engine: &mut Engine, text: &Text, rows: usize, arms: &mut [Arm], tiled: &mut [Matrices]) -> Result<(), Box<dyn Error>> {
    let mut session = engine.session()?;
    read(engine, &mut session, &text.tokens[..text.from])?;
    let mut found: Vec<Vec<Times>> = vec![Vec::new(); arms.len()];
    let mut repeated = vec![0; arms.len()];
    for index in 0..FIRST + text.passes {
        let own = pass(Kind::Tree, &text.tokens, &text.best, session.tokens() as usize, rows);
        // Brings the experts, and writes the recurrent state if it is time to.
        engine.verify(&mut session, &own.tokens, &own.parents)?;
        let mut times = vec![None; arms.len()];
        for turn in 0..arms.len() {
            // Each arm starts as often as the others, and follows either neighbour.
            let place = if index % 2 == 0 { turn } else { arms.len() - 1 - turn };
            let arm = (place + index / 2) % arms.len();
            keep(engine, &mut session, &[])?;
            let apart = arms[arm].1.form().tiled_shared;
            engine.exchange_experts(&mut arms[arm].1);
            if apart {
                engine.exchange_matrices(tiled);
            }
            let stepped = engine.verify(&mut session, &own.tokens, &own.parents);
            engine.exchange_experts(&mut arms[arm].1);
            if apart {
                engine.exchange_matrices(tiled);
            }
            let stepped = stepped?;
            repeated[arm] += usize::from(stepped.repeated);
            if stepped.reads == 0 && !stepped.repeated {
                let device = stepped.times[stepped.times.len() - 1].end - stepped.times[0].start;
                times[arm] = Some(Times { device: 1e3 * device, total: 1e3 * stepped.total.as_secs_f64() });
            }
        }
        if let (true, Some(times)) = (index >= FIRST, times.into_iter().collect::<Option<Vec<_>>>()) {
            for (found, times) in found.iter_mut().zip(times) {
                found.push(times);
            }
        }
        keep(engine, &mut session, &own.kept)?;
    }
    if found[0].len() < 4 {
        return Err(format!("Only {} passes of {rows} rows had every expert in memory", found[0].len()).into());
    }
    for (arm, (name, _)) in arms.iter().enumerate() {
        let less = |part: fn(&Times) -> f64| found[0].iter().zip(&found[arm]).map(|(first, own)| part(first) - part(own)).collect::<Vec<_>>();
        let device = less(|times| times.device);
        let (first, second) = device.split_at(device.len() / 2);
        let mut sorted = device.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        println!(
            "{rows}\t{name}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}",
            device.len(), median(found[arm].iter().map(|times| times.device).collect()), median(found[arm].iter().map(|times| times.total).collect()),
            median(device.clone()), sorted[sorted.len() / 4], sorted[sorted.len() * 3 / 4], median(first.to_vec()), median(second.to_vec()),
            median(less(|times| times.total)), repeated[arm],
        );
    }
    Ok(())
}
