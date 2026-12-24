use super::run::number;
use lwie_qwen4_metal::engine::{Engine, Form, Part, Replay, Stepped, Wait};
use lwie_qwen4_metal::metal::Times;
use lwie_qwen4_metal::recurrent::ROWS;
use std::collections::BTreeMap;
use std::error::Error;
use std::io;

/// Tokens of the text that the case `repeated` goes on with, again and again.
const CYCLE: usize = 4;

const COLUMNS: &str = "case\tround\tarm\ttotal\tdevice\tempty\tencode\tfetch\treads\twaits\ttotal mean\tless total\tless device\trepeated";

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
    /// Whether the step ran twice.
    repeated: bool,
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
            repeated: stepped.repeated,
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

/// Reads `text` from its start and gives the steps of its last `steps` tokens,
/// each in the form that `form` has for it.
fn read(engine: &mut Engine, text: &[u32], steps: usize, form: impl Fn(usize) -> Form) -> io::Result<Vec<Stepped>> {
    // Only the measured steps have forms that slow them down.
    engine.form = Form { apart: false, host_step: false, ..form(0) };
    let mut session = engine.session()?;
    let (before, measured) = text.split_at(text.len() - steps);
    for &token in before {
        engine.step(&mut session, token)?;
    }
    measured.iter().enumerate().map(|(index, &token)| {
        engine.form = form(index);
        engine.step(&mut session, token)
    }).collect()
}

/// A group of arms that take turns, from step to step or from text to text.
struct Turns {
    arms: Vec<(&'static str, Form)>,
    by_step: bool,
}

impl Turns {
    /// Reads the text once for each arm, so that every arm runs every token.
    fn round(&self, engine: &mut Engine, text: &[u32], steps: usize, round: usize) -> io::Result<Vec<Vec<Sample>>> {
        let count = self.arms.len();
        let mut samples: Vec<Vec<Option<Sample>>> = (0..count).map(|_| (0..steps).map(|_| None).collect()).collect();
        for turn in 0..count {
            let arm = |index| (round + turn + if self.by_step { index } else { 0 }) % count;
            for (index, stepped) in read(engine, text, steps, |index| self.arms[arm(index)].1)?.iter().enumerate() {
                samples[arm(index)][index] = Some(Sample::new(stepped));
            }
        }
        Ok(samples.into_iter().map(|own| own.into_iter().map(|one| one.expect("every arm ran every token")).collect()).collect())
    }

    fn print(&self, case: &str, round: usize, samples: &[Vec<Sample>]) {
        for ((name, _), own) in self.arms.iter().zip(samples) {
            let of = |part: fn(&Sample) -> f64| median(own.iter().map(part).collect());
            let less = |part: fn(&Sample) -> f64| median(samples[0].iter().zip(own).map(|(one, own)| part(one) - part(own)).collect());
            println!(
                "{case}\t{round}\t{name}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:.2}\t{:.2}\t{:.3}\t{:.3}\t{:.3}\t{}",
                of(|one| one.total), of(|one| one.device), of(|one| one.empty), of(|one| one.encode), of(|one| one.fetch),
                mean(own.iter().map(|one| one.reads)), mean(own.iter().map(|one| one.waits)), mean(own.iter().map(|one| one.total)),
                less(|one| one.total), less(|one| one.device), own.iter().filter(|one| one.repeated).count(),
            );
        }
    }
}

/// The two texts, which end with the steps to time.
struct Cases {
    steps: usize,
    text: Vec<u32>,
    repeated: Vec<u32>,
}

fn cases(texts: &[Vec<u32>], line: usize, arguments: &[String]) -> Result<Cases, Box<dyn Error>> {
    let (from, steps) = (number(arguments, "--from", 850)?, number(arguments, "--steps", 200)?);
    let text = texts.get(line).ok_or_else(|| format!("There is no line {line}"))?;
    if from < CYCLE || steps == 0 || from + steps > text.len() {
        return Err(format!("{steps} steps from token {from} do not fit a text of {} tokens", text.len()).into());
    }
    // The first cycles bring the experts of the repeated tokens into the store.
    let cycle = text[from - CYCLE..from].iter().copied();
    let repeated = text[..from].iter().copied().chain(cycle.cycle().take(2 * steps)).collect();
    Ok(Cases { steps, text: text[..from + steps].to_vec(), repeated })
}

/// Runs the dispatches of a step again with and without the barriers between
/// them, after every step that missed no expert. With `--rows`, the steps are
/// passes that check so many tokens of the text.
pub fn waits(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let Cases { steps, repeated: text, .. } = cases(texts, number(arguments, "--line", 0)?, arguments)?;
    let rows = number(arguments, "--rows", 1)?;
    let parents: Vec<_> = (0..rows).map(|row| row.checked_sub(1)).collect();
    let whole = Replay { waits: true, without: None, listed: false, passes: true, rest: true };
    let mut arms = vec![
        ("whole".to_owned(), whole),
        ("again".to_owned(), whole),
        ("whole-free".to_owned(), Replay { waits: false, ..whole }),
        ("whole-listed".to_owned(), Replay { listed: true, ..whole }),
        ("without-passes".to_owned(), Replay { passes: false, ..whole }),
        ("passes".to_owned(), Replay { rest: false, ..whole }),
        ("passes-free".to_owned(), Replay { waits: false, rest: false, ..whole }),
    ];
    // One kind of wait left out at a time.
    arms.extend(Wait::ALL.map(|wait| (format!("without-{wait:?}"), Replay { without: Some(wait), ..whole })));
    // The replay is one command, so the step beside it is one too.
    engine.form = Form { early: false, ..Form::default() };
    let (mut session, mut spare) = (engine.session()?, engine.session()?);
    let (mut own, mut times, mut counts) = (Vec::new(), vec![Vec::new(); arms.len()], vec![(0, 0); arms.len()]);
    let timed = text.len() - steps;
    for (index, tokens) in text.chunks_exact(rows).enumerate() {
        let (reads, passes) = if rows == 1 {
            let stepped = engine.step(&mut session, tokens[0])?;
            (stepped.reads, stepped.times)
        } else {
            let stepped = engine.verify(&mut session, tokens, &parents)?;
            (stepped.reads, stepped.times)
        };
        let times_it = index * rows >= timed && reads == 0 && passes.len() == 1;
        if times_it {
            own.push((passes[0].end - passes[0].start) * 1e3);
        }
        for place in 0..if times_it { arms.len() } else { 0 } {
            let arm = (index + place) % arms.len();
            let ran = engine.replay(&session, &mut spare, arms[arm].1)?;
            times[arm].push((ran.end - ran.start) * 1e3);
            counts[arm] = (ran.dispatches, ran.barriers);
        }
        if rows > 1 {
            let mut command = engine.device().command()?;
            // SAFETY: the command ends before the next pass.
            unsafe { engine.keep(&mut command, &mut session, &(0..rows).collect::<Vec<_>>())? };
            command.commit().wait()?;
        }
    }
    if own.is_empty() {
        return Err("No step ran as one command without missing an expert".into());
    }
    println!("# {} of {} passes missed no expert. The step itself: {:.3} ms", own.len(), steps / rows, median(own.clone()));
    println!("arm\tdispatches\tbarriers\tmedian\tleast\tmost\tless than whole");
    for (((name, _), own), (dispatches, barriers)) in arms.iter().zip(&times).zip(counts) {
        let saved = times[0].iter().zip(own).map(|(whole, own)| whole - own).collect();
        let (least, most) = own.iter().fold((f64::MAX, 0.0_f64), |(least, most), &time| (least.min(time), most.max(time)));
        println!("{name}\t{dispatches}\t{barriers}\t{:.3}\t{least:.3}\t{most:.3}\t{:.3}", median(own.clone()), median(saved));
    }
    Ok(())
}

pub fn run(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let rounds = number(arguments, "--rounds", 3)?;
    let Cases { steps, text, repeated } = cases(texts, number(arguments, "--line", 0)?, arguments)?;
    let other = cases(texts, number(arguments, "--other", 2)?, arguments)?.text;

    let best = Form::default();
    let one = Form { early: false, ..best };
    let forms = Turns {
        arms: vec![
            ("one", one),
            ("again", one),
            ("early", best),
            ("host-step", Form { host_step: true, ..one }),
        ],
        by_step: true,
    };
    // A session keeps the patience of its start.
    let states = Turns {
        arms: vec![
            ("one-state", best),
            ("again-state", best),
            ("state-every-step", Form { patience: 0, ..best }),
            ("state-after-16", Form { patience: ROWS, ..best }),
        ],
        by_step: false,
    };
    println!("{COLUMNS}");
    for (case, text) in [("repeated", &repeated), ("text", &text), ("other", &other)] {
        // Brings the store to the state that every reading starts from.
        let last = read(engine, text, steps, |_| best)?.pop().expect("a reading has a step");
        let count = |part: fn(&Times) -> usize| last.times.iter().map(part).sum::<usize>();
        println!("# {case}\t{} commands, {} dispatches, {} barriers", last.times.len(), count(|one| one.dispatches), count(|one| one.barriers));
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

/// Times the forms in which a dispatch starts beside the one before it. The
/// engine needs `Settings::overlap`.
pub fn tails(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let rounds = number(arguments, "--rounds", 3)?;
    let Cases { steps, text, repeated } = cases(texts, number(arguments, "--line", 0)?, arguments)?;
    let best = Form::default();
    let forms = Turns {
        arms: vec![
            ("one", best),
            ("again", best),
            ("early-mix", Form { early_mix: true, ..best }),
            ("early-state", Form { early_state: true, ..best }),
            ("early-inputs", Form { early_inputs: true, ..best }),
            ("early-output", Form { early_output: true, ..best }),
            ("early-route", Form { early_route: true, ..best }),
            ("same-bits", Form { early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..best }),
            ("both", Form { early_mix: true, early_state: true, ..best }),
            ("settle-beside", Form { settle_beside: true, ..best }),
            ("all", Form { early_mix: true, early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..best }),
        ],
        by_step: true,
    };
    let eager = Form { patience: 0, ..best };
    let states = Turns {
        arms: vec![
            ("one-state", best), ("again-state", best), ("state-every-step", eager),
            ("state-every-step-beside", Form { settle_beside: true, ..eager }),
        ],
        by_step: false,
    };
    println!("{COLUMNS}");
    for (case, text) in [("repeated", &repeated), ("text", &text)] {
        // Brings the store to the state that every reading starts from.
        read(engine, text, steps, |_| best)?;
        for round in 0..rounds {
            forms.print(case, round, &forms.round(engine, text, steps, round)?);
            if case == "repeated" {
                states.print(case, round, &states.round(engine, text, steps, round)?);
            }
        }
    }
    engine.form = best;
    Ok(())
}

/// The median time of each part of a step, whose commands run one after another.
fn parts(engine: &mut Engine, case: &str, text: &[u32], steps: usize) -> io::Result<()> {
    let mut sums: BTreeMap<Part, (usize, Vec<f64>)> = BTreeMap::new();
    let measured = read(engine, text, steps, |_| Form { apart: true, ..Form::default() })?;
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
