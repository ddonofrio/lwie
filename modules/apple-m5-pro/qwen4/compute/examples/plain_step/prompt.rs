use super::run::{number, option};
use lwie_qwen4_metal::attention;
use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::dense_product::Decode;
use lwie_qwen4_metal::engine::{Engine, Prompt, Session};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::ngram::store::ROW_BYTES;
use lwie_qwen4_metal::output::Scored;
use lwie_qwen4_metal::prompt::product::{Form, Held, Selection, Staged};
use lwie_qwen4_metal::prompt::state::distance;
use lwie_qwen4_metal::prompt::{Few, Forms, Guess, Options, Probe};
use lwie_qwen4_metal::qwen4::{LAYERS, WIDTH};
use lwie_qwen4_metal::reference::DRAFT_BLOCKS;
use std::error::Error;
use std::time::Instant;

/// Rows of a group of the n-gram table, and what a read of one brings.
const GROUP_ROWS: usize = 8;
const ROW_READ: usize = 4096;

/// The arm that reads the prompt by plain steps.
const STEPS: &str = "steps";
/// Steps after a prompt whose mean `prime` prints apart.
const EARLY: usize = 64;
/// Last tokens of another text whose experts enter the store, with `--after`.
const OTHER: usize = 256;

/// The forms of the pass. Each differs from `best` in one thing.
fn arms() -> Vec<(String, Options)> {
    let best = Options::default();
    let parts = |parts| Few {
        tokens: usize::MAX,
        parts,
        ..Few::NONE
    };
    let room = |room| Few {
        tokens: usize::MAX,
        room,
        ..Few::NONE
    };
    let probe = |blocks| Probe {
        blocks,
        ..Probe::NONE
    };
    let named = [
        ("best", best),
        ("again", best),
        (
            "width-1024",
            Options {
                width: 1024,
                group: 8,
                ..best
            },
        ),
        (
            "width-4096",
            Options {
                width: 4096,
                group: 2,
                ..best
            },
        ),
        // Nothing hides the wait for the n-gram rows.
        (
            "rows-late",
            Options {
                lead: 0,
                rows_first: false,
                rows_early: false,
                row_readers: 0,
                grow_later: false,
                ..best
            },
        ),
        (
            "fresh",
            Options {
                inside: false,
                ..best
            },
        ),
        (
            "grow-first",
            Options {
                grow_later: false,
                ..best
            },
        ),
        // The blocks that the first half of a prompt's first group runs alone.
        ("lead-0", Options { lead: 0, ..best }),
        ("lead-3", Options { lead: 3, ..best }),
        ("lead-8", Options { lead: 8, ..best }),
        ("lead-10", Options { lead: 10, ..best }),
        (
            "readers-48",
            Options {
                row_readers: 48,
                ..best
            },
        ),
        // The last token takes a step after the pass.
        (
            "last-step",
            Options {
                answer: false,
                ..best
            },
        ),
        ("group-1", Options { group: 1, ..best }),
        ("group-2", Options { group: 2, ..best }),
        // Before the forms of issues 169 to 175 were the default.
        (
            "first",
            Options {
                products: Form::Sets(4).into(),
                forms: Forms::NONE,
                ..best
            },
        ),
        (
            "outputs-1",
            Options {
                products: Selection::WithOutputs(Form::BEST),
                ..best
            },
        ),
        (
            "one-form",
            Options {
                products: Selection::One(Form::BEST),
                ..best
            },
        ),
        // Four SIMD groups in a threadgroup for the output matrices of the mixers.
        (
            "sets-4",
            Options {
                products: Form::Sets(4).into(),
                ..best
            },
        ),
        (
            "sets-2",
            Options {
                products: Form::Sets(2).into(),
                ..best
            },
        ),
        (
            "sets-8",
            Options {
                products: Form::Sets(8).into(),
                ..best
            },
        ),
        // The products of the mixes with other sizes.
        (
            "mixes-64",
            Options {
                mixes: Staged {
                    height: 64,
                    ..Staged::BEST
                },
                ..best
            },
        ),
        // The first product of a mix with its inputs shared among SIMD groups.
        (
            "parts-2",
            Options {
                few: parts(2),
                ..best
            },
        ),
        (
            "parts-4",
            Options {
                few: parts(4),
                ..best
            },
        ),
        ("rooms-2", Options { rooms: 2, ..best }),
        ("rooms-4", Options { rooms: 4, ..best }),
        // Fewer experts wait for each other, and less memory leaves the store.
        (
            "room-4",
            Options {
                few: room(4),
                ..best
            },
        ),
        (
            "room-8",
            Options {
                few: room(8),
                ..best
            },
        ),
        (
            "room-16",
            Options {
                few: room(16),
                ..best
            },
        ),
        // What prompts of few tokens take, for none and for all.
        (
            "few-0",
            Options {
                few: Few::NONE,
                ..best
            },
        ),
        (
            "few-all",
            Options {
                few: Few {
                    tokens: usize::MAX,
                    ..Few::BEST
                },
                ..best
            },
        ),
        (
            "few-all-routes",
            Options {
                few: Few {
                    tokens: usize::MAX,
                    ..Few::BEST
                },
                ahead_from: usize::MAX,
                probe: Probe::NONE,
                ..best
            },
        ),
        // The experts of the last tokens stay in the store.
        ("prime-64", Options { prime: 64, ..best }),
        // A pass that waits for the routes of its first blocks, and then decides.
        // Likely experts read before the routes of their block are known. Without absent experts `guess-always` shows what the second router costs.
        (
            "guess-0",
            Options {
                guess: Guess::NONE,
                ..best
            },
        ),
        (
            "guess-always",
            Options {
                guess: Guess {
                    lacked: 0,
                    ..Guess::BEST
                },
                ..best
            },
        ),
        (
            "guess-4",
            Options {
                guess: Guess {
                    most: 4,
                    ..Guess::BEST
                },
                ..best
            },
        ),
        // Prompts of every length wait for their routes and guess, always or if the probe says so.
        // From 512 tokens on everything is read ahead, as before QWEN4-102.
        (
            "ahead-512",
            Options {
                ahead_from: 512,
                guess: Guess {
                    tokens: 511,
                    ..Guess::BEST
                },
                ..best
            },
        ),
        (
            "guess-long",
            Options {
                ahead_from: usize::MAX,
                probe: Probe {
                    ahead: 1_000_000_000,
                    ..Probe::BEST
                },
                guess: Guess {
                    tokens: usize::MAX,
                    ..Guess::BEST
                },
                ..best
            },
        ),
        (
            "guess-long-probe",
            Options {
                ahead_from: usize::MAX,
                guess: Guess {
                    tokens: usize::MAX,
                    ..Guess::BEST
                },
                ..best
            },
        ),
        // Those of 24 to 511 tokens without the choice to read everything ahead.
        (
            "probe-0-guess-0",
            Options {
                probe: probe(0),
                guess: Guess::NONE,
                ..best
            },
        ),
        (
            "probe-0",
            Options {
                probe: probe(0),
                ..best
            },
        ),
        (
            "probe-0-few-0",
            Options {
                probe: probe(0),
                few: Few::NONE,
                ..best
            },
        ),
        (
            "probe-1",
            Options {
                probe: probe(1),
                ..best
            },
        ),
        (
            "probe-4",
            Options {
                probe: probe(4),
                ..best
            },
        ),
        (
            "by-routes",
            Options {
                ahead_from: usize::MAX,
                probe: Probe::NONE,
                ..best
            },
        ),
        (
            "ahead",
            Options {
                ahead_from: 0,
                guess: Guess::NONE,
                ..best
            },
        ),
        // Its memory comes on top of the plan. Only for prompts of one short chunk.
        (
            "no-borrow",
            Options {
                borrow: false,
                ..best
            },
        ),
        // Counts the rows whose experts are not those of sums in f64. No times.
        (
            "checks",
            Options {
                checks: true,
                group: 1,
                ..best
            },
        ),
        // Prints the time of each stage of the pass too.
        (
            "stages",
            Options {
                apart: true,
                ..best
            },
        ),
        (STEPS, best),
    ];
    let staged = Staged::new(48);
    let quick = Staged {
        decode: Decode::Subnormal,
        ..staged
    };
    // Each has the name that `Form::name` gives it.
    let forms = [
        staged,
        // The form before `by-matrix`.
        quick,
        Staged { step: 64, ..quick },
        Staged {
            step: 64,
            gather: true,
            ..quick
        },
        Staged { batch: 32, ..quick },
        Staged {
            batch: 32,
            gather: true,
            ..quick
        },
        Staged {
            batch: 32,
            gather: true,
            simds: 1,
            ..quick
        },
    ]
    .map(Form::Staged);
    let held = Held {
        decode: Decode::Subnormal,
        ..Held::new(2)
    };
    let forms = forms.into_iter().chain(
        [
            held,
            Held { once: true, ..held },
            Held { sets: 3, ..held },
            Held { inputs: 64, ..held },
            Held {
                sets: 3,
                inputs: 64,
                ..held
            },
        ]
        .map(Form::Held),
    );
    named
        .map(|(name, options)| (name.to_owned(), options))
        .into_iter()
        .chain(forms.flat_map(|products| {
            [("", false), ("stages-", true)].map(|(stages, apart)| {
                (
                    stages.to_owned() + &products.name(),
                    Options {
                        products: products.into(),
                        apart,
                        ..best
                    },
                )
            })
        }))
        .collect()
}

/// An arm of `arms`, or `best`, `stages` or another one with forms: `+sort` is the
/// best one with that form too, `stages-sort` is `stages` without it, `+all` has every
/// form and `-all` none.
/// `@pair-4` at the end runs the routed experts in that form (`ExpertForm`).
pub fn arm(name: &str) -> Result<Options, String> {
    if let Some((name, form)) = name.split_once('@') {
        let options = arm(name)?;
        // The switch would put its own form in the place of `copied`.
        return Ok(Options {
            experts: form.parse()?,
            forms: options.forms - Forms::EXPERTS,
            ..options
        });
    }
    let known = arms();
    // The longest name, because `sets-8` is an arm of its own.
    let base = known
        .iter()
        .filter(|(known, _)| {
            name.strip_prefix(known.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with(['+', '-']))
        })
        .max_by_key(|(known, _)| known.len());
    let (mut options, mut rest) = match base {
        Some((known, options)) => (*options, &name[known.len()..]),
        None if name.starts_with(['+', '-']) => (Options::default(), name),
        None => {
            let names: Vec<_> = known.iter().map(|(name, _)| name.as_str()).collect();
            return Err(format!(
                "Unknown arm {name}. There are {}",
                names.join(", ")
            ));
        }
    };
    while let Some(sign) = rest.chars().next() {
        let end = rest[1..].find(['+', '-']).map_or(rest.len(), |end| end + 1);
        let form = match &rest[1..end] {
            "all" => Forms::all(),
            form => Forms::named(form).ok_or_else(|| {
                format!(
                    "Unknown form {form}. There are {}",
                    Forms::NAMES
                        .iter()
                        .map(|(name, _)| *name)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })?,
        };
        options.forms = if sign == '+' {
            options.forms | form
        } else {
            options.forms - form
        };
        rest = &rest[end..];
    }
    Ok(options)
}

fn list(arguments: &[String], name: &str, default: &str) -> Result<Vec<String>, String> {
    Ok(option(arguments, name)?
        .unwrap_or(default)
        .split(',')
        .map(str::to_owned)
        .collect())
}

/// Times prompts cut from the longest text, and the first token after each. The
/// arms take turns, in an order that turns around each visit. With `--after 1024` each
/// of them follows that many tokens of another text, whose last 256, or `--keep`, choose what the store holds.
/// With `--turn 24` the times are those of the last 24 tokens, as in the next turn of a
/// conversation. `--reply 200` reads the 200 tokens before them by steps.
pub fn run(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let text = texts
        .iter()
        .max_by_key(|text| text.len())
        .ok_or("Pass a text")?;
    let lengths = list(arguments, "--tokens", "1000")?
        .iter()
        .map(|length| length.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    if lengths
        .iter()
        .any(|&length| !(2..=text.len()).contains(&length))
    {
        return Err(format!("A prompt takes 2 to {} tokens of this text", text.len()).into());
    }
    let names = list(arguments, "--arms", "best,again")?;
    let arms = names
        .iter()
        .map(|name| Ok((name.as_str(), arm(name)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let visits = number(arguments, "--visits", 2)?;
    let other = match number(arguments, "--after", 0)? {
        0 => None,
        tokens => {
            let other = texts
                .iter()
                .filter(|other| *other != text)
                .find_map(|other| other.get(..tokens));
            Some(other.ok_or_else(|| format!("Pass another text of at least {tokens} tokens"))?)
        }
    };
    let kept = number(arguments, "--keep", OTHER)?;
    let turn = number(arguments, "--turn", 0)?;
    if turn > 0 && (turn < 2 || lengths.iter().any(|&length| length <= turn)) {
        return Err("A turn has at least 2 tokens, and a prompt more than its turn".into());
    }
    // The tokens before the turn that take steps, as those of a reply do.
    let reply = number(arguments, "--reply", 0)?;
    if reply > 0 && (turn == 0 || lengths.iter().any(|&length| length <= turn + reply)) {
        return Err("A reply stands between a prompt and a turn".into());
    }
    // Each visit then reads its n-gram rows from the SSD, as the first one of a text does.
    let cold = arguments.iter().any(|argument| argument == "--cold-rows");
    println!(
        "tokens\tvisit\tarm\tfirst token ms\tprompt ms\ttokens/s\tspan ms\tbusy ms\twaiting ms\tfor rows ms\texperts read\treading ms\tn-gram groups\t\
         fetching ms\tGB read\twork MB\tfootprint GB\tblocks a list\ttoken\tnext\tmargin"
    );
    for length in lengths {
        for visit in 0..=visits {
            let mut order = arms.clone();
            if visit % 2 == 1 {
                order.reverse();
            }
            for &(name, options) in &order {
                if let Some(other) = other {
                    let primed = Options {
                        prime: kept,
                        ..Options::default()
                    };
                    let mut session = engine.session()?;
                    engine.prompt(&mut session, other, &primed)?;
                }
                engine.prepare_prompt(&options)?;
                if cold {
                    engine.forget_rows();
                }
                let before = engine.counters().bytes;
                let mut session = engine.session()?;
                let first = if turn > 0 { length - turn } else { 0 };
                if turn > 0 {
                    engine.prompt(&mut session, &text[..first - reply], &options)?;
                    for &token in &text[first - reply..first] {
                        engine.step(&mut session, token)?;
                    }
                }
                let start = Instant::now();
                let answers = name != STEPS && engine.answers(&options);
                let mut read = if name == STEPS {
                    for &token in &text[first..length - 1] {
                        engine.step(&mut session, token)?;
                    }
                    Prompt {
                        total: start.elapsed(),
                        ..Prompt::default()
                    }
                } else if answers {
                    engine.prompt_with_answer(&mut session, &text[first..length], &options, &[])?
                } else {
                    engine.prompt(&mut session, &text[first..length - 1], &options)?
                };
                let best = if answers {
                    std::mem::take(&mut read.best)
                } else {
                    engine.step(&mut session, text[length - 1])?.best
                };
                let first = start.elapsed().as_secs_f64();
                let next = engine.step(&mut session, best[0].id)?.total;
                // The first round leaves the store as every later one finds it.
                if visit == 0 {
                    continue;
                }
                let ms = |time: std::time::Duration| time.as_secs_f64() * 1e3;
                let bytes = engine.counters().bytes - before
                    + read.reads as u64 * EXPERT_BYTES
                    + (read.ngram_reads * GROUP_ROWS * ROW_READ.max(ROW_BYTES)) as u64;
                println!(
                    "{length}\t{visit}\t{name}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\t{:.1}\t{}\t{:.1}\t{:.2}\t{:.0}\t{:.3}\t{:.0}\t{}\t{}\t{:.3}",
                    first * 1e3, ms(read.total), length as f64 / first, ms(read.span), ms(read.busy), ms(read.waiting), ms(read.rows_waiting), read.reads,
                    ms(read.reading), read.ngram_reads, ms(read.fetching), bytes as f64 / 1e9, read.memory as f64 / 1e6,
                    footprint()? as f64 / 1e9, read.joined[1] as f64 / read.joined[0].max(1) as f64,
                    best[0].id, best[1].id, best[0].score - best[1].score,
                );
                if options.checks {
                    println!(
                        "# {} of {} rows have other experts than sums in f64",
                        read.strays, read.checked
                    );
                }
                println!(
                    "# before {:.1} ms, memory {:.1} ms, after {:.1} ms, the step after the first token {:.1} ms, {} blocks read ahead, {} of {} guesses right, {} absent after {} lacked",
                    ms(read.before), ms(read.made), ms(read.after), ms(next), read.ahead, read.guessed, read.guesses, read.probed[0], read.probed[1]
                );
                for (stage, time, commands) in &read.stages {
                    println!("# {stage}\t{:.1} ms\t{commands} commands", ms(*time));
                }
            }
        }
    }
    Ok(())
}

/// Reads the start of each text by the pass and goes on by steps over the text
/// itself, so that every arm runs the same tokens. Another text comes before each
/// one, as in a new conversation. `--turn 24` times the last 24 tokens before the steps,
/// after a prompt of the others.
pub fn prime(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let (from, steps, visits) = (
        number(arguments, "--from", 800)?,
        number(arguments, "--steps", 256)?,
        number(arguments, "--visits", 2)?,
    );
    // The store of a new process, for one arm alone. Every other visit finds the experts of the one before.
    let cold = arguments.iter().any(|argument| argument == "--cold");
    let texts = if cold { &texts[..1] } else { texts };
    if !cold && texts.len() < 2
        || from < 2
        || steps < 2
        || texts.iter().any(|text| text.len() < from + steps)
    {
        return Err(format!(
            "Pass two texts, or one with --cold, of at least {} tokens",
            from + steps
        )
        .into());
    }
    let turn = number(arguments, "--turn", 0)?;
    if turn == 1 || turn >= from {
        return Err("A turn has at least 2 tokens, and the prompt more than its turn".into());
    }
    // `64-apart` reads the experts of 64 tokens after the prompt, and `64` takes them from the pass.
    // `last-step` keeps none and reads the last token by a step.
    let arms = list(arguments, "--prime", "0,16,64,64-apart,256")?
        .iter()
        .map(|arm| {
            if arm == "last-step" {
                return Ok(Options {
                    prime: 0,
                    answer: false,
                    ..Options::default()
                });
            }
            // Memory from the system, and none of the store's own.
            if arm == "fresh" {
                return Ok(Options {
                    inside: false,
                    ..Options::default()
                });
            }
            let count = arm.strip_suffix("-apart");
            Ok(Options {
                prime: count.unwrap_or(arm).parse()?,
                hand_over: count.is_none(),
                ..Options::default()
            })
        })
        .collect::<Result<Vec<_>, std::num::ParseIntError>>()?;
    if cold && arms.len() != 1 {
        return Err("Only the first arm of a process has a cold store".into());
    }
    println!("text\tvisit\tinside\tanswer\tprimed tokens\thanded over\tfirst token ms\tnext token ms\tits reads\tpriming ms\texperts primed\tread apart\tms a step\treads a step\tfirst 64: ms a step\treads a step");
    for visit in 0..=if cold { 0 } else { visits } {
        let mut order = arms.clone();
        if visit % 2 == 1 {
            order.reverse();
        }
        for options in order {
            for (index, text) in texts.iter().enumerate() {
                let mut session = engine.session()?;
                let held = if turn > 0 { from - turn } else { 0 };
                if held > 0 {
                    engine.prompt(&mut session, &text[..held], &options)?;
                }
                let start = Instant::now();
                let answers = engine.answers(&options);
                let read = if answers {
                    engine.prompt_with_answer(&mut session, &text[held..from], &options, &[])?
                } else {
                    let read = engine.prompt(&mut session, &text[held..from - 1], &options)?;
                    engine.step(&mut session, text[from - 1])?;
                    read
                };
                let first = start.elapsed().as_secs_f64() * 1e3;
                if cold {
                    println!("begin\tsteps");
                }
                let stepped = text[from..from + steps]
                    .iter()
                    .map(|&token| {
                        let stepped = engine.step(&mut session, token)?;
                        Ok((stepped.total.as_secs_f64() * 1e3, stepped.reads as f64))
                    })
                    .collect::<std::io::Result<Vec<_>>>()?;
                if cold {
                    println!("end\tsteps");
                }
                if visit == 0 && !cold {
                    continue;
                }
                let mean = |part: &[(f64, f64)]| {
                    let sum = part
                        .iter()
                        .fold((0.0, 0.0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
                    (sum.0 / part.len() as f64, sum.1 / part.len() as f64)
                };
                let (all, early) = (mean(&stepped), mean(&stepped[..steps.min(EARLY)]));
                println!(
                    "{index}\t{visit}\t{}\t{answers}\t{}\t{}\t{first:.1}\t{:.2}\t{}\t{:.1}\t{}\t{}\t{:.3}\t{:.2}\t{:.3}\t{:.2}",
                    options.inside, options.prime, options.hand_over, stepped[0].0, stepped[0].1, read.priming.as_secs_f64() * 1e3, read.primed, read.primed_apart, all.0, all.1, early.0, early.1,
                );
            }
        }
    }
    Ok(())
}

/// Reads the start of a text again and again and compares the captured rows, whose
/// bits have to stay. Rows that change show a read of memory that a command still
/// writes, or a sum that depends on what the store holds. The first pass is
/// compared with plain steps too.
pub fn repeat(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let (tokens, visits) = (
        number(arguments, "--tokens", 8192)?,
        number(arguments, "--visits", 20)?,
    );
    let text = texts
        .iter()
        .max_by_key(|text| text.len())
        .and_then(|text| text.get(..tokens))
        .ok_or("Pass a longer text")?;
    let width = DRAFT_BLOCKS.len() * WIDTH as usize;
    let mut session = engine.session()?;
    for &token in text {
        engine.step(&mut session, token)?;
    }
    let place = Session::place(tokens as u32 - 1);
    // SAFETY: the steps have ended.
    let stepped: Vec<f32> = unsafe { session.captures().read(place * width, width) };
    let ahead = Options {
        ahead_from: 0,
        guess: Guess::NONE,
        ..Options::default()
    };
    let held = ahead.window.min(tokens);
    let mut first: Option<Vec<f32>> = None;
    println!("arm\tvisit\tms\trows that changed");
    for visit in 0..visits {
        for (arm, options) in [
            ahead,
            Options {
                ahead_from: usize::MAX,
                ..ahead
            },
        ]
        .into_iter()
        .enumerate()
        {
            let mut session = engine.session()?;
            let read = engine.prompt(&mut session, text, &options)?;
            let window = read.window.ok_or("The engine captures no rows")?;
            // SAFETY: the prompt has ended.
            let rows: Vec<f32> = unsafe { window.read(0, held * width) };
            let first = first.get_or_insert_with(|| {
                println!(
                    "# last row against plain steps: {:.2e}",
                    difference(&stepped, &rows[(tokens - 1) % held * width..][..width]).mean
                );
                rows.clone()
            });
            let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            let changed = rows
                .chunks(width)
                .zip(first.chunks(width))
                .filter(|(row, first)| bits(row) != bits(first))
                .count();
            println!(
                "{}\t{visit}\t{:.1}\t{changed}",
                ["ahead", "by-routes"][arm],
                read.total.as_secs_f64() * 1e3
            );
        }
    }
    Ok(())
}

/// Goes back to copies of the state inside a prompt, reads the rest of it anew and
/// compares what is left with what a pass without copies leaves. The passes after a
/// copy end their chunks in other places, which may change no bit. The program fails if
/// one does. The last token takes a plain step, as in a conversation.
pub fn resume(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let tokens = number(arguments, "--tokens", 9000)?;
    let text = texts
        .iter()
        .max_by_key(|text| text.len())
        .and_then(|text| text.get(..=tokens))
        .ok_or("Pass a longer text")?;
    let (last, before) = text.split_last().expect("a text with a token more");
    let cuts = list(
        arguments,
        "--cuts",
        "1024,2048,2112,2176,2560,4160,6208,8000,8960",
    )?;
    let cuts = cuts
        .iter()
        .map(|cut| cut.parse())
        .collect::<Result<Vec<usize>, _>>()?;
    // The comparison takes every score, where a reply leaves most of them as estimates.
    engine.form.scored = Scored::All;
    let options = Options::default();
    let left =
        |engine: &mut Engine, session: &mut Session| -> Result<[Vec<f32>; 3], Box<dyn Error>> {
            engine.step(session, *last)?;
            let scores = engine.scores();
            engine.settle(session)?;
            let state = (0..LAYERS - attention::BLOCKS)
                .flat_map(|index| session.state(index))
                .collect();
            let mut stored = Vec::new();
            for index in 0..attention::BLOCKS {
                let block = session.stored(index)?;
                [block.keys, block.values, block.block_keys]
                    .into_iter()
                    .for_each(|values| stored.extend(values));
            }
            Ok([stored, state, scores])
        };
    let mut session = engine.session()?;
    engine.prompt(&mut session, before, &options)?;
    let expected = left(engine, &mut session)?;
    let mut copies = engine.copies(&mut session, cuts.len(), text.len() as u64)?;
    if copies.len() < cuts.len() {
        return Err(format!("There is memory for {} copies only", copies.len()).into());
    }
    copies
        .iter_mut()
        .zip(&cuts)
        .for_each(|(copy, &cut)| copy.position = cut);
    engine.restart(&mut session, text.len() as u64);
    engine.prompt_with_copies(&mut session, before, &options, &copies)?;
    println!("from\tkeys and values with other bits\tstate\tscores");
    let mut changed = 0;
    let mut compare = |name: &str, found: [Vec<f32>; 3]| {
        let counts = [0, 1, 2].map(|part| {
            assert_eq!(expected[part].len(), found[part].len());
            expected[part]
                .iter()
                .zip(&found[part])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        });
        println!("{name}\t{}\t{}\t{}", counts[0], counts[1], counts[2]);
        changed += usize::from(counts != [0; 3]);
    };
    compare("whole with copies", left(engine, &mut session)?);
    // A copy goes back over what the one after it read.
    for copy in copies.iter().rev() {
        let rest = &before[copy.position..];
        engine.resume(
            &mut session,
            copy,
            &text[..copy.position],
            text.len() as u64,
        )?;
        engine.prompt(
            &mut session,
            rest,
            &options.as_whole(before.len(), rest.len()),
        )?;
        compare(&copy.position.to_string(), left(engine, &mut session)?);
    }
    if changed > 0 {
        return Err(format!("{changed} passes left other bits").into());
    }
    Ok(())
}

/// Reads the start of a text by the pass in each arm, and compares the recurrent state
/// and the last rows with those of the first arm. A plain step then reads the next
/// token, so that the line of an arm ends in the best tokens after it. With `--blocks`
/// a line follows for each arm with the distance of every block's state.
pub fn compare(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    let tokens = number(arguments, "--tokens", 4000)?;
    let text = texts
        .iter()
        .max_by_key(|text| text.len())
        .and_then(|text| text.get(..=tokens))
        .ok_or("Pass a longer text")?;
    let (next, text) = text.split_last().expect("a text with a token more");
    let blocks = arguments.iter().any(|argument| argument == "--blocks");
    let width = DRAFT_BLOCKS.len() * WIDTH as usize;
    let mut first: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
    println!("arm\tstate values with other bits\tmean distance of a block's state, 2^-24\tlargest\tlast row with other bits\tits distance, 2^-24\tbest tokens after the next one");
    for name in list(
        arguments,
        "--arms",
        "best-state_joined,best,+state_pairs,+state_blocks,+state_rounded,steps",
    )? {
        let mut session = engine.session()?;
        let row: Vec<f32> = if name == STEPS {
            for &token in text {
                engine.step(&mut session, token)?;
            }
            // SAFETY: the steps have ended.
            unsafe {
                session
                    .captures()
                    .read(Session::place(tokens as u32 - 1) * width, width)
            }
        } else {
            let options = arm(&name)?;
            let window = engine
                .prompt(&mut session, text, &options)?
                .window
                .ok_or("The engine captures no rows")?;
            // SAFETY: the prompt has ended.
            unsafe { window.read((tokens - 1) % options.window.min(tokens) * width, width) }
        };
        let states: Vec<_> = (0..LAYERS - attention::BLOCKS)
            .map(|index| session.state(index))
            .collect();
        let (expected, expected_row) = first.get_or_insert_with(|| (states.clone(), row.clone()));
        let changed = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        };
        let away = |expected: &[f32], found: &[f32]| {
            distance(
                &expected
                    .iter()
                    .map(|&value| f64::from(value))
                    .collect::<Vec<_>>(),
                found,
            )
        };
        let bits: usize = expected
            .iter()
            .zip(&states)
            .map(|(a, b)| changed(a, b))
            .sum();
        let distances: Vec<f64> = expected
            .iter()
            .zip(&states)
            .map(|(a, b)| away(a, b))
            .collect();
        let best = engine.step(&mut session, *next)?.best;
        let best: Vec<_> = best[..3]
            .iter()
            .map(|token| format!("{} {:.3}", token.id, token.score))
            .collect();
        println!(
            "{name}\t{bits}\t{:.1}\t{:.1}\t{}\t{:.1}\t{}",
            distances.iter().sum::<f64>() / distances.len() as f64,
            distances.iter().fold(0.0_f64, |most, &one| most.max(one)),
            changed(expected_row, &row),
            away(expected_row, &row),
            best.join(", "),
        );
        if blocks {
            println!(
                "# {name}\t{}",
                distances
                    .iter()
                    .map(|one| format!("{one:.0}"))
                    .collect::<Vec<_>>()
                    .join("\t")
            );
        }
    }
    Ok(())
}

/// Finds the block where the rows of an arm leave those of the first one. `main` has the
/// engine capture the row after every block but the last. A line has a block, the mean
/// distance of the last 512 rows of the prompt and the largest one, the distances of the
/// last four, and that of the row of a plain step that then reads the next token.
pub fn trace(
    engine: &mut Engine,
    texts: &[Vec<u32>],
    arguments: &[String],
) -> Result<(), Box<dyn Error>> {
    const ROWS: usize = 512;
    let tokens = number(arguments, "--tokens", 3999)?;
    if tokens < ROWS {
        return Err(format!("A trace needs {ROWS} tokens").into());
    }
    let text = texts
        .iter()
        .max_by_key(|text| text.len())
        .and_then(|text| text.get(..=tokens))
        .ok_or("Pass a longer text")?;
    let (blocks, row) = (LAYERS - 1, WIDTH as usize);
    let width = blocks * row;
    let mut first: Option<(Vec<f32>, Vec<f32>)> = None;
    println!("arm\tafter block\tmean distance of {ROWS} rows\tlargest\tthe last four rows\tthe step after them");
    for name in list(arguments, "--arms", "best-attention_tiles-pair_lists,best")? {
        let mut session = engine.session()?;
        let window = engine
            .prompt(
                &mut session,
                &text[..tokens],
                &Options {
                    window: ROWS,
                    ..arm(&name)?
                },
            )?
            .window
            .ok_or("The engine captures no rows")?;
        // SAFETY: the prompt has ended.
        let rows: Vec<f32> = unsafe { window.read(0, ROWS * width) };
        drop(window);
        let best = engine.step(&mut session, text[tokens])?.best;
        // SAFETY: the step has ended.
        let step: Vec<f32> = unsafe {
            session
                .captures()
                .read(Session::place(tokens as u32) * width, width)
        };
        println!(
            "# {name}\t{}",
            best[..3]
                .iter()
                .map(|token| format!("{} {:.3}", token.id, token.score))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let Some((expected, expected_step)) = &first else {
            first = Some((rows, step));
            continue;
        };
        let away = |expected: &[f32], found: &[f32], at: usize| {
            difference(&expected[at..][..row], &found[at..][..row]).mean
        };
        for block in 0..blocks {
            // The places turn with the position.
            let at = |back: usize| {
                away(
                    expected,
                    &rows,
                    (tokens - 1 - back) % ROWS * width + block * row,
                )
            };
            let all: Vec<f64> = (0..ROWS).map(at).collect();
            println!(
                "{name}\t{block}\t{:.2e}\t{:.2e}\t{}\t{:.2e}",
                all.iter().sum::<f64>() / ROWS as f64,
                all.iter().fold(0.0_f64, |most, &one| most.max(one)),
                all[..4]
                    .iter()
                    .rev()
                    .map(|one| format!("{one:.2e}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                away(expected_step, &step, block * row),
            );
        }
    }
    Ok(())
}
