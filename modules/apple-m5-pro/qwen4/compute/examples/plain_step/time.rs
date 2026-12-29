use super::run::number;
use lwie_qwen4_metal::engine::{Engine, Form, Part, Replay, Stepped};
use lwie_qwen4_metal::metal::Times;
use lwie_qwen4_metal::recurrent::ROWS;
use std::collections::BTreeMap;
use std::error::Error;
use std::io;

/// Tokens of the text that the case `repeated` goes on with, again and again.
pub const CYCLE: usize = 4;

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
        let empty: f64 = times
            .windows(2)
            .map(|pair| (pair[1].start - pair[0].end).max(0.0))
            .sum();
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

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

pub fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

/// Reads `text` from its start and gives the steps of its last `steps` tokens,
/// each in the form that `form` has for it.
fn read(
    engine: &mut Engine,
    text: &[u32],
    steps: usize,
    form: impl Fn(usize) -> Form,
) -> io::Result<Vec<Stepped>> {
    // Only the measured steps have forms that slow them down.
    engine.form = Form {
        apart: false,
        host_step: false,
        ..form(0)
    };
    let mut session = engine.session()?;
    let (before, measured) = text.split_at(text.len() - steps);
    for &token in before {
        engine.step(&mut session, token)?;
    }
    measured
        .iter()
        .enumerate()
        .map(|(index, &token)| {
            engine.form = form(index);
            engine.step(&mut session, token)
        })
        .collect()
}

/// A group of arms that take turns, from step to step or from text to text.
struct Turns {
    arms: Vec<(&'static str, Form)>,
    by_step: bool,
}

impl Turns {
    /// Reads the text once for each arm, so that every arm runs every token.
    fn round(
        &self,
        engine: &mut Engine,
        text: &[u32],
        steps: usize,
        round: usize,
    ) -> io::Result<Vec<Vec<Sample>>> {
        let count = self.arms.len();
        let mut samples: Vec<Vec<Option<Sample>>> = (0..count)
            .map(|_| (0..steps).map(|_| None).collect())
            .collect();
        for turn in 0..count {
            // Odd rounds turn the other way, so that no arm always follows the same one.
            let arm = |index: usize| {
                let ahead = if self.by_step { index % count } else { 0 };
                (round
                    + turn
                    + if round.is_multiple_of(2) {
                        ahead
                    } else {
                        count - ahead
                    })
                    % count
            };
            for (index, stepped) in read(engine, text, steps, |index| self.arms[arm(index)].1)?
                .iter()
                .enumerate()
            {
                samples[arm(index)][index] = Some(Sample::new(stepped));
            }
        }
        Ok(samples
            .into_iter()
            .map(|own| {
                own.into_iter()
                    .map(|one| one.expect("every arm ran every token"))
                    .collect()
            })
            .collect())
    }

    fn print(&self, case: &str, round: usize, samples: &[Vec<Sample>]) {
        for ((name, _), own) in self.arms.iter().zip(samples) {
            let of = |part: fn(&Sample) -> f64| median(own.iter().map(part).collect());
            let less = |part: fn(&Sample) -> f64| {
                median(
                    samples[0]
                        .iter()
                        .zip(own)
                        .map(|(one, own)| part(one) - part(own))
                        .collect(),
                )
            };
            println!(
                "{case}\t{round}\t{name}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.2}\t{:.2}\t{:.3}\t{:.3}\t{:.3}",
                of(|one| one.total), of(|one| one.device), of(|one| one.empty), of(|one| one.encode), of(|one| one.fetch),
                mean(own.iter().map(|one| one.reads)), mean(own.iter().map(|one| one.waits)), mean(own.iter().map(|one| one.total)),
                less(|one| one.total), less(|one| one.device),
            );
        }
    }
}

/// The two texts, which end with the steps to time.
pub struct Cases {
    pub steps: usize,
    pub text: Vec<u32>,
    pub repeated: Vec<u32>,
}

pub fn cases(
    texts: &[Vec<u32>],
    line: usize,
    steps: usize,
    arguments: &[String],
) -> Result<Cases, Box<dyn Error>> {
    let (from, steps) = (
        number(arguments, "--from", 850)?,
        number(arguments, "--steps", steps)?,
    );
    let text = texts
        .get(line)
        .ok_or_else(|| format!("There is no line {line}"))?;
    if from < CYCLE || steps == 0 || from + steps > text.len() {
        return Err(format!(
            "{steps} steps from token {from} do not fit a text of {} tokens",
            text.len()
        )
        .into());
    }
    // The first cycles bring the experts of the repeated tokens into the store.
    let cycle = text[from - CYCLE..from].iter().copied();
    let repeated = text[..from]
        .iter()
        .copied()
        .chain(cycle.cycle().take(2 * steps))
        .collect();
    Ok(Cases {
        steps,
        text: text[..from + steps].to_vec(),
        repeated,
    })
}

/// Runs the dispatches of a step again with and without the barriers between
/// them, after every step that missed no expert.
pub fn waits(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let Cases {
        steps,
        repeated: text,
        ..
    } = cases(texts, number(arguments, "--line", 0)?, 200, arguments)?;
    let whole = Replay::WHOLE;
    let arms = [
        ("whole", whole),
        ("again", whole),
        (
            "whole-free",
            Replay {
                waits: false,
                ..whole
            },
        ),
        (
            "without-passes",
            Replay {
                passes: false,
                ..whole
            },
        ),
        (
            "passes",
            Replay {
                rest: false,
                ..whole
            },
        ),
        (
            "passes-free",
            Replay {
                waits: false,
                rest: false,
                ..whole
            },
        ),
    ];
    // The replay is one command, so the step beside it is one too.
    engine.form = Form {
        early: false,
        ..Form::default()
    };
    let (mut session, mut spare) = (engine.session()?, engine.session()?);
    let (mut own, mut times, mut counts) = (Vec::new(), vec![Vec::new(); arms.len()], [(0, 0); 6]);
    for (index, &token) in text.iter().enumerate() {
        let stepped = engine.step(&mut session, token)?;
        if index + steps < text.len() || stepped.reads > 0 {
            continue;
        }
        own.push((stepped.times[0].end - stepped.times[0].start) * 1e3);
        for place in 0..arms.len() {
            let arm = (index + place) % arms.len();
            let (ran, _) = engine.replay(&session, &mut spare, arms[arm].1)?;
            times[arm].push((ran.end - ran.start) * 1e3);
            counts[arm] = (ran.dispatches, ran.barriers);
        }
    }
    if own.is_empty() {
        return Err("No step ran as one command without missing an expert".into());
    }
    println!(
        "# {} of {steps} steps missed no expert. The step itself: {:.3} ms",
        own.len(),
        median(own.clone())
    );
    println!("arm\tdispatches\tbarriers\tmedian\tleast\tmost\tless than whole");
    for (((name, _), own), (dispatches, barriers)) in arms.iter().zip(&times).zip(counts) {
        let saved = times[0]
            .iter()
            .zip(own)
            .map(|(whole, own)| whole - own)
            .collect();
        let (least, most) = own
            .iter()
            .fold((f64::MAX, 0.0_f64), |(least, most), &time| {
                (least.min(time), most.max(time))
            });
        println!(
            "{name}\t{dispatches}\t{barriers}\t{:.3}\t{least:.3}\t{most:.3}\t{:.3}",
            median(own.clone()),
            median(saved)
        );
    }
    Ok(())
}

pub fn run(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let rounds = number(arguments, "--rounds", 4)?;
    let Cases {
        steps,
        text,
        repeated,
    } = cases(texts, number(arguments, "--line", 0)?, 200, arguments)?;
    let other = cases(texts, number(arguments, "--other", 2)?, 200, arguments)?.text;

    let best = Form::default();
    let one = Form {
        early: false,
        ..best
    };
    let forms = Turns {
        arms: vec![
            ("one", one),
            ("again", one),
            ("early", best),
            (
                "host-step",
                Form {
                    host_step: true,
                    ..one
                },
            ),
        ],
        by_step: true,
    };
    // A session keeps the patience of its start.
    let states = Turns {
        arms: vec![
            ("one-state", best),
            ("again-state", best),
            (
                "state-every-step",
                Form {
                    patience: 0,
                    ..best
                },
            ),
            (
                "state-after-16",
                Form {
                    patience: ROWS,
                    ..best
                },
            ),
        ],
        by_step: false,
    };
    println!("case\tround\tarm\ttotal\tdevice\tempty\tencode\tfetch\treads\twaits\ttotal mean\tless total\tless device");
    for (case, text) in [("repeated", &repeated), ("text", &text), ("other", &other)] {
        // Brings the store to the state that every reading starts from.
        let last = read(engine, text, steps, |_| best)?
            .pop()
            .expect("a reading has a step");
        let count = |part: fn(&Times) -> usize| last.times.iter().map(part).sum::<usize>();
        println!(
            "# {case}\t{} commands, {} dispatches, {} barriers",
            last.times.len(),
            count(|one| one.dispatches),
            count(|one| one.barriers)
        );
        for round in 0..rounds {
            forms.print(case, round, &forms.round(engine, text, steps, round)?);
            if case == "repeated" {
                states.print(case, round, &states.round(engine, text, steps, round)?);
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
    let measured = read(engine, text, steps, |_| Form {
        apart: true,
        ..Form::default()
    })?;
    for stepped in &measured {
        if stepped.times.len() != stepped.parts.len() {
            println!(
                "# {case}: this machine needs host steps, so the parts have no times of their own"
            );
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
