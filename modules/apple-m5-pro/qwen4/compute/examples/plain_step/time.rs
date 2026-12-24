use super::run::number;
use lwie_qwen4_metal::engine::{Engine, Form, Part, Stepped};
use lwie_qwen4_metal::metal::Times;
use std::collections::BTreeMap;
use std::error::Error;
use std::io;

/// Tokens of the text that the case `repeated` goes on with, again and again.
const CYCLE: usize = 4;

/// The milliseconds of a step.
struct Sample {
    total: f64,
    /// From the start of the first command to the end of the last.
    device: f64,
    /// Inside that, the time without a command.
    empty: f64,
    encode: f64,
    fetch: f64,
    reads: f64,
    waits: f64,
}

impl Sample {
    fn new(stepped: &Stepped) -> Self {
        let times = &stepped.times;
        let (first, last) = (times[0], times[times.len() - 1]);
        let empty: f64 = times.windows(2).map(|pair| (pair[1].start - pair[0].end).max(0.0)).sum();
        Self {
            total: stepped.total.as_secs_f64() * 1e3,
            device: (last.end - first.start) * 1e3,
            empty: empty * 1e3,
            encode: stepped.encode.as_secs_f64() * 1e3,
            fetch: stepped.fetch.as_secs_f64() * 1e3,
            reads: stepped.reads as f64,
            waits: stepped.waits as f64,
        }
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

/// Reads `text` from its start and gives the steps of its last `steps` tokens.
fn visit(engine: &mut Engine, form: Form, text: &[u32], steps: usize) -> io::Result<Vec<Stepped>> {
    // Only the measured steps have the form that slows them down.
    engine.form = Form { apart: false, ..form };
    let mut session = engine.session()?;
    let mut measured = Vec::with_capacity(steps);
    for (index, &token) in text.iter().enumerate() {
        if index + steps == text.len() {
            engine.form = form;
        }
        let stepped = engine.step(&mut session, token)?;
        if index + steps >= text.len() {
            measured.push(stepped);
        }
    }
    Ok(measured)
}

pub fn run(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (line, from) = (number(arguments, "--line", 0)?, number(arguments, "--from", 850)?);
    let (steps, visits) = (number(arguments, "--steps", 200)?, number(arguments, "--visits", 2)?);
    let text = texts.get(line).ok_or_else(|| format!("There is no line {line}"))?;
    if from < CYCLE || steps == 0 || visits == 0 || from + steps > text.len() {
        return Err(format!("{steps} steps from token {from} do not fit a text of {} tokens", text.len()).into());
    }
    let code = text[..from + steps].to_vec();
    // The first cycles bring the experts of the repeated tokens into the store.
    let cycle = text[from - CYCLE..from].iter().copied();
    let repeated: Vec<_> = text[..from].iter().copied().chain(cycle.cycle().take(2 * steps)).collect();

    let best = Form::default();
    let arms = [
        ("one", best),
        ("again", best),
        ("early", Form { early: true, ..best }),
        ("state-every-step", Form { patience: 0, ..best }),
        ("host-step", Form { host_step: true, ..best }),
    ];
    println!("case\tvisit\tarm\ttotal\tdevice\tempty\tencode\tfetch\treads\twaits\ttotal mean");
    for (case, text) in [("repeated", &repeated), ("text", &code)] {
        // Brings the store to the state that every visit starts from.
        let last = visit(engine, best, text, steps)?.pop().expect("a visit has a step");
        let count = |part: fn(&Times) -> usize| last.times.iter().map(part).sum::<usize>();
        println!("# {case}\t{} commands, {} dispatches, {} barriers", last.times.len(), count(|one| one.dispatches), count(|one| one.barriers));
        for round in 0..visits {
            let mut order: Vec<_> = arms.iter().collect();
            if round % 2 == 1 {
                order.reverse();
            }
            for (name, form) in order {
                let samples: Vec<_> = visit(engine, *form, text, steps)?.iter().map(Sample::new).collect();
                let of = |part: fn(&Sample) -> f64| median(samples.iter().map(part).collect());
                println!(
                    "{case}\t{round}\t{name}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.2}\t{:.2}\t{:.3}",
                    of(|one| one.total), of(|one| one.device), of(|one| one.empty), of(|one| one.encode), of(|one| one.fetch),
                    mean(samples.iter().map(|one| one.reads)), mean(samples.iter().map(|one| one.waits)),
                    mean(samples.iter().map(|one| one.total)),
                );
            }
        }
        parts(engine, case, text, steps)?;
    }
    engine.form = best;
    Ok(())
}

/// The median time of each part of a step, whose commands run one after another.
fn parts(engine: &mut Engine, case: &str, text: &[u32], steps: usize) -> io::Result<()> {
    let mut sums: BTreeMap<Part, (usize, Vec<f64>)> = BTreeMap::new();
    let measured = visit(engine, Form { apart: true, ..Form::default() }, text, steps)?;
    for stepped in &measured {
        if stepped.times.len() != stepped.parts.len() {
            println!("# {case}: this machine needs host steps, so the parts have no times of their own");
            return Ok(());
        }
        let mut step: BTreeMap<Part, (usize, f64)> = BTreeMap::new();
        for (part, times) in stepped.parts.iter().zip(&stepped.times) {
            let (count, sum) = step.entry(*part).or_default();
            *count += 1;
            *sum += (times.end - times.start) * 1e3;
        }
        for (part, (count, sum)) in step {
            let entry = sums.entry(part).or_default();
            entry.0 = count;
            entry.1.push(sum);
        }
    }
    let mut all = 0.0;
    for (part, (count, times)) in sums {
        let time = median(times);
        all += time;
        println!("# {case}\t{part:?}\t{count} commands\t{time:.3} ms");
    }
    println!("# {case}\tall parts\t{all:.3} ms");
    Ok(())
}
