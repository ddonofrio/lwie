use crate::trees::{line, pass, Kind};
use lwie_qwen4_metal::dense::Layout;
use lwie_qwen4_metal::dense_product::{Choice, MOST_ROWS};
use lwie_qwen4_metal::engine::{Engine, Form, Part, Plain, Session, Settings, Stepped};
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::memory::{Limits, Parts, Plan};
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::model::Model;
use lwie_qwen4_metal::output::Candidate;
use lwie_qwen4_metal::qwen4::{self, LAYERS};
use lwie_qwen4_metal::stream_mix::{Half, Norm, StreamMixes};
use std::{collections::BTreeMap, error::Error, fs, io, path::Path, time::Instant};

/// Tokens that the first store leaves room for. It shrinks for a longer text.
const CONTEXT: u64 = 4096;
/// Passes at the start of a visit that no figure counts.
pub const FIRST: usize = 8;

type Verified = Stepped<Vec<Vec<Candidate>>>;

pub struct Text {
    pub tokens: Vec<u32>,
    /// For each token, the best ones to follow it.
    pub best: Vec<Vec<u32>>,
    pub from: usize,
    pub passes: usize,
}

/// The figures of a visit: medians in milliseconds, and means of the counts.
pub struct Visit {
    pub total: f64,
    mean: f64,
    pub device: f64,
    empty: f64,
    encode: f64,
    fetch: f64,
    /// Different experts in a block, missing experts and blocks that waited.
    experts: f64,
    reads: f64,
    waits: f64,
    /// Reads of n-gram rows from the SSD.
    groups: f64,
    repeated: usize,
    /// The commit of the kept rows, as a command of its own that the host waits for.
    commit: f64,
}

pub const COLUMNS: &str = "total\ttotal mean\tdevice\tempty\tencode\tfetch\texperts\tmissing\twaits\tn-gram reads\trepeated\tcommit";

impl std::fmt::Display for Visit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            total,
            mean,
            device,
            empty,
            encode,
            fetch,
            experts,
            reads,
            waits,
            groups,
            repeated,
            commit,
        } = self;
        write!(
            f,
            "{total:.3}\t{mean:.3}\t{device:.3}\t{empty:.3}\t{encode:.3}\t{fetch:.3}\t"
        )?;
        write!(
            f,
            "{experts:.2}\t{reads:.2}\t{waits:.2}\t{groups:.1}\t{repeated}\t{commit:.3}"
        )
    }
}

fn number(arguments: &[String], name: &str, default: usize) -> Result<usize, Box<dyn Error>> {
    let Some(at) = arguments.iter().position(|argument| argument == name) else {
        return Ok(default);
    };
    Ok(arguments
        .get(at + 1)
        .ok_or_else(|| format!("{name} needs a value"))?
        .parse()?)
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        (values[middle - 1] + values[middle]) / 2.0
    }
}

pub fn keep(engine: &Engine, session: &mut Session, kept: &[usize]) -> io::Result<()> {
    let mut command = engine.device().command()?;
    // SAFETY: the command ends here, before another pass.
    unsafe { engine.keep(&mut command, session, kept)? };
    command.commit().wait().map(|_| ())
}

/// Reads tokens in chains, and gives the best ones to follow each.
pub fn read(
    engine: &mut Engine,
    session: &mut Session,
    tokens: &[u32],
) -> io::Result<Vec<Vec<u32>>> {
    let mut best = Vec::with_capacity(tokens.len());
    for part in tokens.chunks(MOST_ROWS) {
        let parents: Vec<_> = (0..part.len()).map(|row| row.checked_sub(1)).collect();
        let stepped = engine.verify(session, part, &parents)?;
        best.extend(
            stepped
                .best
                .iter()
                .map(|row| row.iter().map(|one| one.id).collect()),
        );
        keep(engine, session, &(0..part.len()).collect::<Vec<_>>())?;
    }
    Ok(best)
}

pub fn visit(
    engine: &mut Engine,
    text: &Text,
    kind: Kind,
    rows: usize,
    form: Form,
) -> io::Result<Visit> {
    run(engine, text, kind, rows, form).map(|(visit, _)| visit)
}

fn run(
    engine: &mut Engine,
    text: &Text,
    kind: Kind,
    rows: usize,
    form: Form,
) -> io::Result<(Visit, Vec<Verified>)> {
    // The tape takes its patience when the session starts.
    engine.form = form;
    let mut session = engine.session()?;
    // This brings the store to the same state in every visit.
    read(engine, &mut session, &text.tokens[..text.from])?;
    let mut passes: Vec<Verified> = Vec::with_capacity(text.passes);
    let mut commits = Vec::with_capacity(text.passes);
    let mut before = engine.counters().routed;
    for index in 0..FIRST + text.passes {
        if index == FIRST {
            before = engine.counters().routed;
        }
        let own = pass(
            kind,
            &text.tokens,
            &text.best,
            session.tokens() as usize,
            rows,
        );
        let stepped = engine.verify(&mut session, &own.tokens, &own.parents)?;
        let start = Instant::now();
        keep(engine, &mut session, &own.kept)?;
        if index >= FIRST {
            commits.push(start.elapsed().as_secs_f64());
            passes.push(stepped);
        }
    }
    let experts = (engine.counters().routed - before) as f64 / (text.passes * LAYERS) as f64;
    let of = |part: fn(&Verified) -> f64| passes.iter().map(part).collect::<Vec<_>>();
    let mean = |part: fn(&Verified) -> f64| of(part).iter().sum::<f64>() / passes.len() as f64;
    let milliseconds = |part: fn(&Verified) -> f64| 1e3 * median(of(part));
    let visit = Visit {
        commit: 1e3 * median(commits),
        total: milliseconds(|one| one.total.as_secs_f64()),
        mean: 1e3 * mean(|one| one.total.as_secs_f64()),
        device: milliseconds(|one| one.times[one.times.len() - 1].end - one.times[0].start),
        empty: milliseconds(|one| {
            one.times
                .windows(2)
                .map(|pair| (pair[1].start - pair[0].end).max(0.0))
                .sum()
        }),
        encode: milliseconds(|one| one.encode.as_secs_f64()),
        fetch: milliseconds(|one| one.fetch.as_secs_f64()),
        experts,
        reads: mean(|one| one.reads as f64),
        waits: mean(|one| one.waits as f64),
        groups: mean(|one| one.groups as f64),
        repeated: passes.iter().filter(|one| one.repeated).count(),
    };
    Ok((visit, passes))
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [path, mode, sequences, rest @ ..] = arguments.as_slice() else {
        return Err("Pass the first file of the model, `rows`, `forms`, `parts`, `mixes`, `bf16`, `kernels`, `experts` or `short-mixes`, and a file of sequences".into());
    };
    let index = number(rest, "--line", 0)?;
    let tokens = fs::read_to_string(sequences)?
        .lines()
        .nth(index)
        .ok_or_else(|| format!("There is no line {index}"))?
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()?;
    let (from, passes) = (number(rest, "--from", 800)?, number(rest, "--passes", 64)?);
    let needed = from + (FIRST + passes) * Kind::Tree.kept(MOST_ROWS);
    if from == 0 || passes == 0 || needed > tokens.len() {
        return Err(format!(
            "{passes} passes from token {from} need {needed} tokens, and the text has {}",
            tokens.len()
        )
        .into());
    }

    let directory = gguf::open(Path::new(path))?;
    let dense = Layout::new(&qwen4::bind(&directory)?.trunk).total();
    let plan = Plan::new(Limits::default(), Parts::planned(dense))?;
    let model = Model::load(directory, plan)?;
    let mut settings = Settings::default();
    if mode == "kernels" {
        super::kernels::prepare(&mut settings);
    }
    let mut engine = Engine::load(model, CONTEXT, settings)?;
    println!(
        "# {} expert slots, {:?} {:?}",
        engine.slots(),
        engine.experts().mechanism(),
        engine.experts().reason()
    );
    let mut session = engine.session()?;
    let best = read(&mut engine, &mut session, &tokens)?;
    drop(session);
    let text = Text {
        tokens,
        best,
        from,
        passes,
    };
    match mode.as_str() {
        "rows" => sizes(&mut engine, &text)?,
        "forms" => forms(&mut engine, &text)?,
        "mixes" => mixes(
            &mut engine,
            &text,
            number(rest, "--rounds", 4)?,
            number(rest, "--least", 1)?,
        )?,
        "bf16" => super::bf16::run(&mut engine, &text)?,
        "kernels" => super::kernels::run(&mut engine, &text)?,
        "parts" => parts(&mut engine, &text)?,
        "experts" => super::experts::run(&mut engine, &text, rest)?,
        "short-mixes" => super::short_mixes::run(&mut engine, &text, rest)?,
        _ => return Err(format!("Unknown mode {mode}").into()),
    }
    println!(
        "# Footprint {} bytes. {:?}",
        footprint()?,
        engine.counters()
    );
    Ok(())
}

fn sizes(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("kind\torder\trows\t{COLUMNS}");
    for kind in [Kind::Tree, Kind::Copies] {
        let mut times = vec![Vec::new(); MOST_ROWS];
        let upward: Vec<_> = (1..=MOST_ROWS).collect();
        let downward: Vec<_> = upward.iter().rev().copied().collect();
        for (order, sizes) in [("up", upward), ("down", downward)] {
            for rows in sizes {
                let found = visit(engine, text, kind, rows, Form::default())?;
                println!("{}\t{order}\t{rows}\t{found}", kind.name());
                times[rows - 1].push(found.total);
            }
        }
        let points: Vec<_> = times
            .into_iter()
            .enumerate()
            .map(|(index, times)| {
                (
                    (index + 1) as f64,
                    times.iter().sum::<f64>() / times.len() as f64,
                )
            })
            .collect();
        for (what, points) in [
            ("1 to 16 rows", &points[..]),
            ("2 to 16 rows", &points[1..]),
        ] {
            let (start, slope, worst) = line(points);
            println!(
                "# {}, {what}\t{start:.3} + {slope:.3} * rows ms, at most {worst:.3} ms off",
                kind.name()
            );
        }
    }
    Ok(())
}

/// The time of each part of a pass, whose commands run one after another. Their sum is
/// more than a pass takes, but it shows which part grows from one size to the next.
fn parts(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("kind\trows\tround\tpart\tcommands\tms");
    for round in 0..2 {
        let mut sizes = vec![1, 2, 3, 4, 6, 8, 9, 12, 16];
        if round == 1 {
            sizes.reverse();
        }
        for kind in [Kind::Tree, Kind::Copies] {
            for &rows in &sizes {
                let (_, passes) = run(
                    engine,
                    text,
                    kind,
                    rows,
                    Form {
                        apart: true,
                        ..Form::default()
                    },
                )?;
                let mut sums: BTreeMap<Part, (usize, Vec<f64>)> = BTreeMap::new();
                let mut lost = 0;
                for pass in &passes {
                    // A lost pass ran again with the host between the blocks.
                    if pass.repeated {
                        lost += 1;
                        continue;
                    }
                    if pass.times.len() != pass.parts.len() {
                        return Err(io::Error::other(
                            "The parts have times only where the kernels wait for the experts",
                        ));
                    }
                    let mut own: BTreeMap<Part, (usize, f64)> = BTreeMap::new();
                    for (part, times) in pass.parts.iter().zip(&pass.times) {
                        let (count, sum) = own.entry(*part).or_default();
                        *count += 1;
                        *sum += (times.end - times.start) * 1e3;
                    }
                    for (part, (count, sum)) in own {
                        let entry = sums.entry(part).or_default();
                        entry.0 = count;
                        entry.1.push(sum);
                    }
                }
                let mut all = 0.0;
                for (part, (count, times)) in sums {
                    let time = median(times);
                    all += time;
                    println!(
                        "{}\t{rows}\t{round}\t{part:?}\t{count}\t{time:.3}",
                        kind.name()
                    );
                }
                println!("{}\t{rows}\t{round}\tall\t\t{all:.3}", kind.name());
                if lost > 0 {
                    println!("# {lost} of these passes were lost and do not count");
                }
            }
        }
    }
    engine.form = Form::default();
    Ok(())
}

/// The mixes that norm in a dispatch of their own, with and without outputs that they
/// add, against those that norm as they multiply. Every arm but the last is short code.
fn mixes(engine: &mut Engine, text: &Text, rounds: usize, least: usize) -> io::Result<()> {
    let own = Form::default();
    // The set of kernels of an arm, 0 for those of the engine.
    let arms = [
        ("usual", 0, Plain::None),
        ("usual again", 0, Plain::None),
        ("before", 1, Plain::None),
        ("before, mixers plain", 1, Plain::Mixers),
        ("before, all plain", 1, Plain::All),
        ("before in 16 parts, all plain", 2, Plain::All),
        ("before in long code, all plain", 3, Plain::All),
    ];
    let before = |set: usize| {
        let of = |rounded| {
            let choose = |half: Half, norm, rows| {
                let choice = match (set, half) {
                    (3, _) => half.choice(norm, rows),
                    (2, Half::Down) => half.slim(16, 16, norm, rows),
                    _ => Choice {
                        short: false,
                        ..half.choice(Norm::Once, rows)
                    },
                };
                Choice {
                    rounded: rounded && half == Half::Up,
                    ..choice
                }
            };
            StreamMixes::with(engine.device(), choose, |_| Norm::Before)
        };
        Ok::<_, io::Error>([of(false)?, of(true)?])
    };
    // Set `n` waits at `n - 1`, or the kernels of the engine if it is in use.
    let mut waiting = [before(1)?, before(2)?, before(3)?].map(Some);
    let mut used = 0;
    println!("rows\tround\tarm\t{COLUMNS}");
    for rows in [1, 4, 8, 12, 16].into_iter().filter(|&rows| rows >= least) {
        for round in 0..rounds {
            for turn in 0..arms.len() {
                // Odd rounds go the other way.
                let place = if round % 2 == 0 {
                    turn
                } else {
                    arms.len() - 1 - turn
                };
                let (name, set, plain) = arms[(round / 2 + place) % arms.len()];
                for swap in [used, set]
                    .into_iter()
                    .filter(|&swap| used != set && swap > 0)
                {
                    let place = &mut waiting[swap - 1];
                    let other = place.take().expect("a set waits here");
                    *place = Some(engine.replace_mixes(other));
                }
                used = set;
                println!(
                    "{rows}\t{round}\t{name}\t{}",
                    visit(engine, text, Kind::Tree, rows, Form { plain, ..own })?
                );
            }
        }
    }
    if used > 0 {
        engine.replace_mixes(waiting[used - 1].take().expect("a set waits here"));
    }
    engine.form = own;
    Ok(())
}

fn forms(engine: &mut Engine, text: &Text) -> io::Result<()> {
    let one = Form {
        early: false,
        ..Form::default()
    };
    let early = Form::default();
    let arms = [
        ("one", one),
        ("again", one),
        ("early", early),
        (
            "early, 16 blocks",
            Form {
                blocks: 16,
                ..early
            },
        ),
        ("early, 8 blocks", Form { blocks: 8, ..early }),
        ("early, 4 blocks", Form { blocks: 4, ..early }),
        ("early, 2 blocks", Form { blocks: 2, ..early }),
        ("early, 1 block", Form { blocks: 1, ..early }),
        ("state every pass", Form { patience: 0, ..one }),
        ("state after 4", Form { patience: 4, ..one }),
        ("state after 8", Form { patience: 8, ..one }),
        (
            "host step",
            Form {
                host_step: true,
                ..one
            },
        ),
    ];
    println!("rows\tround\tarm\t{COLUMNS}");
    for rows in [1, 2, 4, 8, 16] {
        for round in 0..2 {
            let mut order: Vec<_> = arms.iter().collect();
            if round == 1 {
                order.reverse();
            }
            for (name, form) in order {
                println!(
                    "{rows}\t{round}\t{name}\t{}",
                    visit(engine, text, Kind::Tree, rows, *form)?
                );
            }
        }
    }
    engine.form = early;
    Ok(())
}
