//! Compares ways to run a pass on the same passes, one after the other.

use super::time::{keep, median, read, Text, FIRST};
use super::trees::{pass, Kind};
use lwie_qwen4_metal::engine::Engine;
use std::error::Error;

/// Times of one pass, in milliseconds.
#[derive(Clone, Copy)]
struct Times {
    device: f64,
    total: f64,
}

/// The sizes after `--rows`.
pub fn sizes(arguments: &[String]) -> Result<Vec<usize>, Box<dyn Error>> {
    let Some(at) = arguments.iter().position(|argument| argument == "--rows") else {
        return Ok(vec![1, 2, 4, 8, 16]);
    };
    arguments
        .get(at + 1)
        .ok_or("--rows needs sizes")?
        .split(',')
        .map(|size| Ok(size.parse()?))
        .collect()
}

/// Times every arm at these numbers of rows, with every expert in memory. `turn` puts
/// an arm into the engine, with true, and takes it out again.
pub fn compare<Arm>(
    engine: &mut Engine,
    text: &Text,
    sizes: &[usize],
    arms: &mut [(&str, Arm)],
    mut turn: impl FnMut(&mut Engine, &mut Arm, bool),
) -> Result<(), Box<dyn Error>> {
    println!("rows\tarm\tpasses\tdevice\ttotal\tless device\tlower quarter\tupper quarter\tfirst half\tsecond half\tless total\trepeated");
    for &rows in sizes {
        compare_at(engine, text, rows, arms, &mut turn)?;
    }
    Ok(())
}

/// The differences are those from the first arm in the same pass, and the figures
/// their medians. A pass in which an arm reads an expert or runs again does not count.
fn compare_at<Arm>(
    engine: &mut Engine,
    text: &Text,
    rows: usize,
    arms: &mut [(&str, Arm)],
    turned: &mut impl FnMut(&mut Engine, &mut Arm, bool),
) -> Result<(), Box<dyn Error>> {
    let mut session = engine.session()?;
    read(engine, &mut session, &text.tokens[..text.from])?;
    let mut found: Vec<Vec<Times>> = vec![Vec::new(); arms.len()];
    let mut repeated = vec![0; arms.len()];
    for index in 0..FIRST + text.passes {
        let own = pass(
            Kind::Tree,
            &text.tokens,
            &text.best,
            session.tokens() as usize,
            rows,
        );
        // Brings the experts, and writes the recurrent state if it is time to.
        engine.verify(&mut session, &own.tokens, &own.parents)?;
        let mut times = vec![None; arms.len()];
        for turn in 0..arms.len() {
            // Each arm starts as often as the others, and follows either neighbour.
            let place = if index % 2 == 0 {
                turn
            } else {
                arms.len() - 1 - turn
            };
            let arm = (place + index / 2) % arms.len();
            keep(engine, &mut session, &[])?;
            turned(engine, &mut arms[arm].1, true);
            let stepped = engine.verify(&mut session, &own.tokens, &own.parents);
            turned(engine, &mut arms[arm].1, false);
            let stepped = stepped?;
            repeated[arm] += usize::from(stepped.repeated);
            if stepped.reads == 0 && !stepped.repeated {
                let device = stepped.times[stepped.times.len() - 1].end - stepped.times[0].start;
                times[arm] = Some(Times {
                    device: 1e3 * device,
                    total: 1e3 * stepped.total.as_secs_f64(),
                });
            }
        }
        if let (true, Some(times)) = (
            index >= FIRST,
            times.into_iter().collect::<Option<Vec<_>>>(),
        ) {
            for (found, times) in found.iter_mut().zip(times) {
                found.push(times);
            }
        }
        keep(engine, &mut session, &own.kept)?;
    }
    if found[0].len() < 4 {
        return Err(format!(
            "Only {} passes of {rows} rows had every expert in memory",
            found[0].len()
        )
        .into());
    }
    for (arm, (name, ..)) in arms.iter().enumerate() {
        let less = |part: fn(&Times) -> f64| {
            found[0]
                .iter()
                .zip(&found[arm])
                .map(|(first, own)| part(first) - part(own))
                .collect::<Vec<_>>()
        };
        let device = less(|times| times.device);
        let (first, second) = device.split_at(device.len() / 2);
        let mut sorted = device.clone();
        sorted.sort_unstable_by(f64::total_cmp);
        println!(
            "{rows}\t{name}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{}",
            device.len(),
            median(found[arm].iter().map(|times| times.device).collect()),
            median(found[arm].iter().map(|times| times.total).collect()),
            median(device.clone()),
            sorted[sorted.len() / 4],
            sorted[sorted.len() * 3 / 4],
            median(first.to_vec()),
            median(second.to_vec()),
            median(less(|times| times.total)),
            repeated[arm],
        );
    }
    Ok(())
}
