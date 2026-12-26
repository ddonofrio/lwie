use lwie_qwen4_metal::attention::choice::Scoring;
use lwie_qwen4_metal::dense::Layout;
use lwie_qwen4_metal::engine::{Engine, Form, Part, Session, Settings, Stepped};
use lwie_qwen4_metal::memory::{Limits, Parts, Plan};
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::model::Model;
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::prompt::Options;
use lwie_qwen4_metal::{gguf, qwen4};
use std::collections::BTreeMap;
use std::{error::Error, fs, io, path::Path, time::Instant};

/// Tokens of each pass that brings the text to a length.
const READ: usize = 16;
/// Tokens before a length that passes read with `--prompt`, so that the store holds the
/// experts of replies again.
const SETTLE: usize = 1024;
/// Tokens whose passes are counted on both sides of a change of the store.
const NEAR: usize = 256;

type Verified = Stepped<Vec<Vec<Candidate>>>;

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Reads tokens as a chain and keeps them all, so that every pass goes on from a
/// text of this length.
fn pass(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> io::Result<Verified> {
    let parents: Vec<_> = (0..tokens.len()).map(|row| row.checked_sub(1)).collect();
    let stepped = engine.verify(session, tokens, &parents)?;
    let mut command = engine.device().command()?;
    // SAFETY: the command ends before the next pass.
    unsafe { engine.keep(&mut command, session, &(0..tokens.len()).collect::<Vec<_>>())? };
    command.commit().wait()?;
    Ok(stepped)
}

/// Runs a chain and leaves the text as it was.
fn trial(engine: &mut Engine, session: &mut Session, tokens: &[u32]) -> io::Result<Verified> {
    let parents: Vec<_> = (0..tokens.len()).map(|row| row.checked_sub(1)).collect();
    let stepped = engine.verify(session, tokens, &parents)?;
    let mut command = engine.device().command()?;
    // SAFETY: the command ends before the next pass.
    unsafe { engine.keep(&mut command, session, &[])? };
    command.commit().wait()?;
    Ok(stepped)
}

/// Times both ways to score the blocks on the same tokens, in mirrored turns. The first
/// pass over them brings their experts and is not timed. `begin` and `end` go out at
/// once, so that a program that reads them can date the interval.
fn scorings(engine: &mut Engine, session: &mut Session, text: &[u32], passes: usize, rows: usize) -> io::Result<()> {
    const WAYS: [Scoring; 2] = [Scoring::Exact, Scoring::Near];
    let tokens = session.tokens();
    println!("begin\t{tokens}\t{rows}");
    for place in 0..passes {
        let from = session.tokens() as usize;
        let own = &text[from..from + rows];
        trial(engine, session, own)?;
        let (mut total, mut device, mut reads) = ([0.0; 2], [0.0; 2], 0);
        for turn in 0..4 {
            // Near, exact, exact, near, and the other way around at the next place.
            let way = usize::from((turn == 0 || turn == 3) == (place % 2 == 0));
            engine.form.scoring = Some(WAYS[way]);
            let one = trial(engine, session, own)?;
            total[way] += one.total.as_secs_f64() * 1e3 / 2.0;
            device[way] += (one.times[one.times.len() - 1].end - one.times[0].start) * 1e3 / 2.0;
            reads += one.reads;
        }
        engine.form.scoring = None;
        println!("scoring\t{tokens}\t{rows}\t{place}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{reads}", total[0], total[1], device[0], device[1]);
        pass(engine, session, own)?;
    }
    println!("end\t{tokens}\t{rows}");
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
        format!("{}\t{time:.3}", near.iter().map(|(reads, _)| reads).sum::<usize>())
    };
    for (index, from, before, after, time) in changes {
        println!(
            "room\t{from}\t{before}\t{after}\t{:.3}\t{}\t{}", time.as_secs_f64() * 1e3,
            near(index.saturating_sub(NEAR / READ), index), near(index, index + NEAR / READ),
        );
    }
    Ok(())
}

/// Times passes at the length that the session has, a visit for each count of rows.
/// They add their tokens to it.
fn visits(engine: &mut Engine, session: &mut Session, text: &[u32], passes: usize, visits: &[usize]) -> io::Result<()> {
    for apart in [false, true] {
        engine.form = Form { apart, ..Form::default() };
        for (visit, &rows) in visits.iter().enumerate() {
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
            let mean = |part: fn(&Verified) -> usize| found.iter().map(part).sum::<usize>() as f64 / passes as f64;
            println!(
                "pass\t{tokens}\t{visit}\t{rows}\t{:.3}\t{:.3}\t{:.2}\t{:.2}",
                of(|one| one.total.as_secs_f64() * 1e3),
                of(|one| (one.times[one.times.len() - 1].end - one.times[0].start) * 1e3),
                mean(|one| one.reads), mean(|one| one.waits),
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
        sums.into_iter().for_each(|(part, time)| all.entry(part).or_default().push(time));
    }
    for (part, times) in all {
        println!("part\t{tokens}\t{visit}\t{rows}\t{part:?}\t{:.3}", median(times));
    }
}

fn memory(engine: &Engine, session: &Session) -> io::Result<()> {
    println!("memory\t{}\t{}\t{}", session.tokens(), engine.slots(), footprint()?);
    Ok(())
}

fn option<'a>(arguments: &'a [String], name: &str, default: &'a str) -> Result<&'a str, String> {
    let Some(at) = arguments.iter().position(|argument| argument == name) else { return Ok(default) };
    arguments.get(at + 1).map(String::as_str).ok_or_else(|| format!("{name} needs a value"))
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, sequences, rest @ ..] = arguments.as_slice() else {
        return Err("Pass the first file of the model and a file of sequences".into());
    };
    let line: usize = option(rest, "--line", "0")?.parse()?;
    let passes: usize = option(rest, "--passes", "64")?.parse()?;
    let mut order = option(rest, "--rows", "1,8")?.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?;
    if order.iter().any(|rows| !(1..=READ).contains(rows)) {
        return Err(format!("A pass has 1 to {READ} rows").into());
    }
    // There and back, so that a drift of the machine falls on every count of rows.
    order.extend_from_within(..);
    let half = order.len() / 2;
    order[half..].reverse();
    let stops = option(rest, "--at", "1000,32000,100000")?.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()?;
    let text = fs::read_to_string(sequences)?.lines().nth(line).ok_or_else(|| format!("There is no line {line}"))?
        .split_whitespace().map(str::parse).collect::<Result<Vec<u32>, _>>()?;
    // Each count of rows takes two visits, which run whole and in parts. The ways to score
    // take one, and keep its tokens once.
    let ways = rest.iter().any(|argument| argument == "--scorings");
    if ways {
        order.truncate(half);
    }
    let timed = if ways { 1 } else { 2 } * passes * order.iter().sum::<usize>();
    if passes == 0 || stops[0] == 0 || stops.windows(2).any(|pair| pair[1] < pair[0] + timed) {
        return Err(format!("The lengths have to rise by {timed} tokens or more, which their passes read").into());
    }
    let needed = stops[stops.len() - 1] + timed;
    if needed > text.len() {
        return Err(format!("The passes need {needed} tokens, and the text has {}", text.len()).into());
    }

    let directory = gguf::open(Path::new(path))?;
    let dense = Layout::new(&qwen4::bind(&directory)?.trunk).total();
    let plan = Plan::new(Limits::default(), Parts::planned(dense))?;
    let mut engine = Engine::load(Model::load(directory, plan)?, 0, Settings::default())?;
    println!("# {:?} {:?}", engine.experts().mechanism(), engine.experts().reason());
    println!("# room\ttokens\tslots before\tslots after\tms\tmissing in {NEAR} tokens before\tms of a pass\tmissing after\tms of a pass");
    println!("# pass\ttokens\tvisit\trows\ttotal\tdevice\tmissing\twaits");
    println!("# part\ttokens\tvisit\trows\tpart\tms");
    println!("# scoring\ttokens\trows\tplace\texact\tnear\tdevice, exact\tdevice, near\tmissing");
    println!("# memory\ttokens\tslots\tfootprint");
    let mut session = engine.session()?;
    let by_prompt = rest.iter().any(|argument| argument == "--prompt");
    for &stop in &stops {
        let from = session.tokens() as usize;
        if by_prompt && from + SETTLE < stop {
            engine.prompt(&mut session, &text[from..stop - SETTLE], &Options::default())?;
        }
        read(&mut engine, &mut session, &text, stop)?;
        if ways {
            for &rows in &order {
                scorings(&mut engine, &mut session, &text, passes, rows)?;
            }
        } else {
            visits(&mut engine, &mut session, &text, passes, &order)?;
        }
        memory(&engine, &session)?;
    }

    if by_prompt || ways {
        return Ok(());
    }
    // A new text gives the experts their memory back. Its passes tell whether a
    // store that shrank and grew is as fast as the first one.
    drop(session);
    let mut session = engine.session()?;
    println!("# A new text");
    read(&mut engine, &mut session, &text, stops[0])?;
    visits(&mut engine, &mut session, &text, passes, &order)?;
    memory(&engine, &session)?;
    println!("# {:?}", engine.counters());
    Ok(())
}
