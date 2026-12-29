use super::scorings;
use lwie_qwen4_metal::dense::Layout;
use lwie_qwen4_metal::engine::{Engine, Form, Part, Session, Settings, Stepped};
use lwie_qwen4_metal::memory::{Limits, Parts, Plan};
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::model::Model;
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::{gguf, qwen4};
use std::collections::BTreeMap;
use std::{error::Error, fs, io, path::Path, time::Instant};

/// Tokens of each pass that brings the text to a length.
const READ: usize = 16;
/// Rows of the timed passes, in the order of their visits.
const VISITS: [usize; 4] = [1, 8, 8, 1];
/// Tokens whose passes are counted on both sides of a change of the store.
const NEAR: usize = 256;

pub type Verified = Stepped<Vec<Vec<Candidate>>>;

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Reads tokens as a chain and keeps them all, so that every pass goes on from a
/// text of this length.
pub fn pass(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> io::Result<Verified> {
    pass_keeping(engine, session, tokens, tokens.len())
}

/// Reads tokens as a chain and keeps the first `kept` of them.
pub fn pass_keeping(
    engine: &mut Engine,
    session: &mut Session,
    tokens: &[u32],
    kept: usize,
) -> io::Result<Verified> {
    let parents: Vec<_> = (0..tokens.len()).map(|row| row.checked_sub(1)).collect();
    let stepped = engine.verify(session, tokens, &parents)?;
    let mut command = engine.device().command()?;
    // SAFETY: the command ends before the next pass.
    unsafe { engine.keep(&mut command, session, &(0..kept).collect::<Vec<_>>())? };
    command.commit().wait()?;
    Ok(stepped)
}

/// What a further row costs at the length that the session has. Passes of each number
/// of rows take turns over the text. Each runs twice over the same tokens: the first
/// time with the experts that it misses, and then with all of them in memory.
fn rows(
    engine: &mut Engine,
    session: &mut Session,
    text: &[u32],
    sizes: &[usize],
    passes: usize,
) -> io::Result<()> {
    let tokens = session.tokens();
    let mut found: Vec<[Vec<Verified>; 2]> =
        sizes.iter().map(|_| [Vec::new(), Vec::new()]).collect();
    for round in 0..passes {
        for turn in 0..sizes.len() {
            let index = (round + turn) % sizes.len();
            let from = session.tokens() as usize;
            let read = &text[from..from + sizes[index]];
            found[index][0].push(pass_keeping(engine, session, read, 0)?);
            found[index][1].push(pass(engine, session, read)?);
        }
    }
    for (size, both) in sizes.iter().zip(&found) {
        for (reading, all) in both.iter().enumerate() {
            let total = |one: &Verified| one.total.as_secs_f64() * 1e3;
            let present: Vec<_> = all.iter().filter(|one| one.reads == 0).map(total).collect();
            println!(
                "row\t{tokens}\t{size}\t{reading}\t{:.3}\t{:.3}\t{:.2}\t{:.2}\t{}\t{:.3}",
                median(all.iter().map(total).collect()),
                all.iter().map(total).sum::<f64>() / passes as f64,
                all.iter().map(|one| one.reads).sum::<usize>() as f64 / passes as f64,
                all.iter().map(|one| one.waits).sum::<usize>() as f64 / passes as f64,
                present.len(),
                if present.is_empty() {
                    f64::NAN
                } else {
                    median(present)
                },
            );
        }
    }
    Ok(())
}

/// Brings the session to `end` tokens, and prints each change of the store.
fn read(engine: &mut Engine, session: &mut Session, text: &[u32], end: usize) -> io::Result<()> {
    // The missing experts and the time of each pass, and the passes before which the
    // store changed.
    let (mut passes, mut changes) = (Vec::new(), Vec::new());
    while (session.tokens() as usize) < end {
        let from = session.tokens() as usize;
        let tokens = &text[from..end.min(from + READ)];
        let (slots, start) = (engine.slots(), Instant::now());
        engine.make_room(session, (from + tokens.len()) as u64)?;
        if engine.slots() != slots {
            changes.push((passes.len(), from, slots, engine.slots(), start.elapsed()));
        }
        let stepped = pass(engine, session, tokens)?;
        passes.push((stepped.reads, stepped.total.as_secs_f64() * 1e3));
    }
    let near = |from: usize, to: usize| {
        let near = &passes[from.min(passes.len())..to.min(passes.len())];
        let time = near.iter().map(|(_, time)| time).sum::<f64>() / near.len().max(1) as f64;
        format!(
            "{}\t{time:.3}",
            near.iter().map(|(reads, _)| reads).sum::<usize>()
        )
    };
    for (index, from, before, after, time) in changes {
        println!(
            "room\t{from}\t{before}\t{after}\t{:.3}\t{}\t{}",
            time.as_secs_f64() * 1e3,
            near(index.saturating_sub(NEAR / READ), index),
            near(index, index + NEAR / READ),
        );
    }
    Ok(())
}

/// Times passes at the length that the session has. They add their tokens to it.
fn visits(
    engine: &mut Engine,
    session: &mut Session,
    text: &[u32],
    passes: usize,
) -> io::Result<()> {
    for apart in [false, true] {
        engine.form = Form {
            apart,
            ..Form::default()
        };
        for (visit, rows) in VISITS.into_iter().enumerate() {
            let tokens = session.tokens();
            let mut found = Vec::with_capacity(passes);
            for _ in 0..passes {
                let from = session.tokens() as usize;
                found.push(pass(engine, session, &text[from..from + rows])?);
            }
            if apart {
                parts(tokens, visit, rows, &found);
                continue;
            }
            let of = |part: fn(&Verified) -> f64| median(found.iter().map(part).collect());
            let mean = |part: fn(&Verified) -> usize| {
                found.iter().map(part).sum::<usize>() as f64 / passes as f64
            };
            println!(
                "pass\t{tokens}\t{visit}\t{rows}\t{:.3}\t{:.3}\t{:.2}\t{:.2}",
                of(|one| one.total.as_secs_f64() * 1e3),
                of(|one| (one.times[one.times.len() - 1].end - one.times[0].start) * 1e3),
                mean(|one| one.reads),
                mean(|one| one.waits),
            );
        }
    }
    engine.form = Form::default();
    Ok(())
}

/// The median time of each part of a pass, whose commands run one after another.
fn parts(tokens: u32, visit: usize, rows: usize, found: &[Verified]) {
    let mut all: BTreeMap<Part, Vec<f64>> = BTreeMap::new();
    for one in found {
        if one.times.len() != one.parts.len() {
            println!("# This machine needs host steps, so the parts have no times of their own");
            return;
        }
        let mut sums: BTreeMap<Part, f64> = BTreeMap::new();
        for (part, times) in one.parts.iter().zip(&one.times) {
            *sums.entry(*part).or_default() += (times.end - times.start) * 1e3;
        }
        sums.into_iter()
            .for_each(|(part, time)| all.entry(part).or_default().push(time));
    }
    for (part, times) in all {
        println!(
            "part\t{tokens}\t{visit}\t{rows}\t{part:?}\t{:.3}",
            median(times)
        );
    }
}

fn memory(engine: &Engine, session: &Session) -> io::Result<()> {
    println!(
        "memory\t{}\t{}\t{}",
        session.tokens(),
        engine.slots(),
        footprint()?
    );
    Ok(())
}

fn option<'a>(arguments: &'a [String], name: &str, default: &'a str) -> Result<&'a str, String> {
    let Some(at) = arguments.iter().position(|argument| argument == name) else {
        return Ok(default);
    };
    arguments
        .get(at + 1)
        .map(String::as_str)
        .ok_or_else(|| format!("{name} needs a value"))
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, sequences, rest @ ..] = arguments.as_slice() else {
        return Err("Pass the first file of the model and a file of sequences".into());
    };
    let line: usize = option(rest, "--line", "0")?.parse()?;
    let passes: usize = option(rest, "--passes", "64")?.parse()?;
    let stops = option(rest, "--at", "1000,32000,100000")?
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    let text = fs::read_to_string(sequences)?
        .lines()
        .nth(line)
        .ok_or_else(|| format!("There is no line {line}"))?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    let sizes = option(rest, "--rows", "")?
        .split(',')
        .filter(|size| !size.is_empty())
        .map(str::parse)
        .collect::<Result<Vec<usize>, _>>()?;
    // The visits run twice, whole and in parts.
    let timed = passes
        * if sizes.is_empty() {
            2 * VISITS.iter().sum::<usize>()
        } else {
            sizes.iter().sum()
        };
    if passes == 0 || stops[0] == 0 || stops.windows(2).any(|pair| pair[1] < pair[0] + timed) {
        return Err(format!(
            "The lengths have to rise by {timed} tokens or more, which their passes read"
        )
        .into());
    }
    let needed = stops[stops.len() - 1] + timed;
    if needed > text.len() {
        return Err(format!(
            "The passes need {needed} tokens, and the text has {}",
            text.len()
        )
        .into());
    }

    let directory = gguf::open(Path::new(path))?;
    let dense = Layout::new(&qwen4::bind(&directory)?.trunk).total();
    let plan = Plan::new(Limits::default(), Parts::planned(dense))?;
    let mut engine = Engine::load(Model::load(directory, plan)?, 0, Settings::default())?;
    println!(
        "# {:?} {:?}",
        engine.experts().mechanism(),
        engine.experts().reason()
    );
    println!("# room\ttokens\tslots before\tslots after\tms\tmissing in {NEAR} tokens before\tms of a pass\tmissing after\tms of a pass");
    println!("# pass\ttokens\tvisit\trows\ttotal\tdevice\tmissing\twaits");
    println!("# part\ttokens\tvisit\trows\tpart\tms");
    println!("# row\ttokens\trows\treading\tmedian\tmean\tmissing\twaits\tpasses without missing\ttheir median");
    println!("# memory\ttokens\tslots\tfootprint");
    let mut session = engine.session()?;
    if rest.iter().any(|argument| argument == "--scorings") {
        println!("# scoring\ttokens\trows\tarm\tms\tless than exact\tlower quarter\tupper quarter\tless than near\tlower quarter\tupper quarter\tplaces\tscores alone ms\tchoice alone ms\tattention alone ms");
        println!("# shared\ttokens\trows\tblocks that a row has in common with the row before");
        let mut arms = scorings::arms(engine.device())?;
        for &stop in &stops {
            let from = session.tokens() as usize;
            engine.prompt(&mut session, &text[from..stop], &Default::default())?;
            std::thread::sleep(std::time::Duration::from_secs(
                stop.saturating_sub(from) as u64 / 5000,
            ));
            scorings::compare(&mut engine, &mut session, &text, &sizes, passes, &mut arms)?;
        }
        return memory(&engine, &session).map_err(Into::into);
    }
    for &stop in &stops {
        read(&mut engine, &mut session, &text, stop)?;
        if sizes.is_empty() {
            visits(&mut engine, &mut session, &text, passes)?;
        } else {
            rows(&mut engine, &mut session, &text, &sizes, passes)?;
        }
        memory(&engine, &session)?;
    }
    if !sizes.is_empty() {
        return Ok(());
    }

    // A new text gives the experts their memory back. Its passes tell whether a
    // store that shrank and grew is as fast as the first one.
    drop(session);
    let mut session = engine.session()?;
    println!("# A new text");
    read(&mut engine, &mut session, &text, stops[0])?;
    visits(&mut engine, &mut session, &text, passes)?;
    memory(&engine, &session)?;
    println!("# {:?}", engine.counters());
    Ok(())
}
