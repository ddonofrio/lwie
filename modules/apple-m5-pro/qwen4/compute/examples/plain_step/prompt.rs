use super::run::{number, option};
use lwie_qwen4_metal::attention;
use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::dense_product::Decode;
use lwie_qwen4_metal::engine::beside::Order;
use lwie_qwen4_metal::engine::{Engine, Prompt, Session};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::ngram::store::ROW_BYTES;
use lwie_qwen4_metal::prompt::product::{Form, Held, Staged};
use lwie_qwen4_metal::prompt::state::distance;
use lwie_qwen4_metal::prompt::{Forms, Mixes, Options, Tile};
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

/// The forms of the pass. Each differs from `best` in one thing.
fn arms() -> Vec<(String, Options)> {
    let best = Options::default();
    let named = [
        ("best", best),
        ("again", best),
        ("width-1024", Options { width: 1024, group: 8, ..best }),
        ("width-4096", Options { width: 4096, group: 2, ..best }),
        ("group-1", Options { group: 1, ..best }),
        ("group-2", Options { group: 2, ..best }),
        // Before the forms of issues 169 to 175 were the default.
        ("first", Options { products: Form::Sets(4), forms: Forms::NONE, ..best }),
        ("sets-4", Options { products: Form::Sets(4), ..best }),
        ("sets-2", Options { products: Form::Sets(2), ..best }),
        ("sets-8", Options { products: Form::Sets(8), ..best }),
        ("rooms-2", Options { rooms: 2, ..best }),
        ("rooms-4", Options { rooms: 4, ..best }),
        ("by-routes", Options { ahead_from: usize::MAX, ..best }),
        ("ahead", Options { ahead_from: 0, ..best }),
        // Its memory comes on top of the plan. Only for prompts of one short chunk.
        ("no-borrow", Options { borrow: false, ..best }),
        // Counts the rows whose experts are not those of sums in f64. No times.
        ("checks", Options { checks: true, group: 1, ..best }),
        // Prints the time of each stage of the pass too.
        ("stages", Options { apart: true, ..best }),
        (STEPS, best),
    ];
    let staged = Staged::new(48);
    let quick = Staged { decode: Decode::Subnormal, ..staged };
    // Each has the name that `Form::name` gives it.
    let forms = [
        staged,
        quick,
        Staged { step: 64, ..quick },
        Staged { step: 64, gather: true, ..quick },
        Staged { batch: 32, ..quick },
        Staged { batch: 32, gather: true, ..quick },
    ].map(Form::Staged);
    let held = Held { decode: Decode::Subnormal, ..Held::new(2) };
    let forms = forms.into_iter().chain([held, Held { once: true, ..held }, Held { sets: 3, ..held }, Held { inputs: 64, ..held }, Held { sets: 3, inputs: 64, ..held }].map(Form::Held));
    named.map(|(name, options)| (name.to_owned(), options)).into_iter()
        .chain(forms.flat_map(|products| {
            [("", false), ("stages-", true)].map(|(stages, apart)| (stages.to_owned() + &products.name(), Options { products, apart, ..best }))
        }))
        .chain(mixes().into_iter().flat_map(|(name, more, mixes)| {
            let forms = best.forms | Forms::MIXES | Forms::MIX_ONCE | more;
            [("", false), ("stages-", true)].map(|(stages, apart)| (stages.to_owned() + name, Options { mixes, apart, forms, ..best }))
        }))
        .collect()
}

/// `+mixes+mixonce` with other forms or sizes.
fn mixes() -> Vec<(&'static str, Forms, Mixes)> {
    let (usual, none) = (Mixes::DEFAULT, Forms::NONE);
    let up = |sets, simds| Mixes { up: Tile { sets, simds }, ..usual };
    let staged = |own: Staged| Mixes { staged: Some(own), ..usual };
    let first = Mixes::STAGED;
    vec![
        ("mixes-usual", none, usual),
        ("mixes-alone", Forms::MIX_ALONE, usual),
        ("mixes-normed", Forms::MIX_NORMED, usual),
        ("mixes-staged", none, staged(first)),
        ("mixes-down-1", none, staged(Staged { simds: 1, ..first })),
        ("mixes-down-64", none, staged(Staged { height: 64, simds: 1, ..first })),
        ("mixes-down-32", none, staged(Staged { batch: 32, step: 32, ..first })),
        ("mixes-slice-512", Forms::MIX_SLICES, Mixes { slice: 512, ..usual }),
        ("mixes-slice-1024", Forms::MIX_SLICES, usual),
        ("mixes-copied", none, Mixes { hold: false, ..usual }),
        ("mixes-up-1", none, up(1, 1)),
        ("mixes-up-4", none, up(4, 1)),
        ("mixes-up-wide", none, up(2, 4)),
    ]
}

/// An arm of `arms`, or `best`, `stages` or another one with forms: `+sort` is the
/// best one with that form too, `stages-sort` is `stages` without it, `+all` has every
/// form and `-all` none.
/// `@pair-4` at the end runs the routed experts in that form (`ExpertForm`).
pub fn arm(name: &str) -> Result<Options, String> {
    if let Some((name, form)) = name.split_once('@') {
        let options = arm(name)?;
        // The switch would put its own form in the place of `copied`.
        return Ok(Options { experts: form.parse()?, forms: options.forms - Forms::EXPERTS, ..options });
    }
    let known = arms();
    // The longest name, because `sets-8` is an arm of its own.
    let base = known.iter().filter(|(known, _)| name.strip_prefix(known.as_str()).is_some_and(|rest| rest.is_empty() || rest.starts_with(['+', '-'])))
        .max_by_key(|(known, _)| known.len());
    let (mut options, mut rest) = match base {
        Some((known, options)) => (*options, &name[known.len()..]),
        None if name.starts_with(['+', '-']) => (Options::default(), name),
        None => {
            let names: Vec<_> = known.iter().map(|(name, _)| name.as_str()).collect();
            return Err(format!("Unknown arm {name}. There are {}", names.join(", ")));
        }
    };
    while let Some(sign) = rest.chars().next() {
        let end = rest[1..].find(['+', '-']).map_or(rest.len(), |end| end + 1);
        let form = match &rest[1..end] {
            "all" => Forms::all(),
            form => Forms::named(form).ok_or_else(|| {
                format!("Unknown form {form}. There are {}", Forms::NAMES.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", "))
            })?,
        };
        options.forms = if sign == '+' { options.forms | form } else { options.forms - form };
        rest = &rest[end..];
    }
    Ok(options)
}

fn list(arguments: &[String], name: &str, default: &str) -> Result<Vec<String>, String> {
    Ok(option(arguments, name)?.unwrap_or(default).split(',').map(str::to_owned).collect())
}

/// Times prompts cut from the longest text, and the first token after each. The
/// arms take turns, in an order that turns around each visit.
pub fn run(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let text = texts.iter().max_by_key(|text| text.len()).ok_or("Pass a text")?;
    let lengths = list(arguments, "--tokens", "1000")?.iter().map(|length| length.parse()).collect::<Result<Vec<usize>, _>>()?;
    if lengths.iter().any(|&length| !(2..=text.len()).contains(&length)) {
        return Err(format!("A prompt takes 2 to {} tokens of this text", text.len()).into());
    }
    let names = list(arguments, "--arms", "best,again")?;
    let arms = names.iter().map(|name| Ok((name.as_str(), arm(name)?))).collect::<Result<Vec<_>, String>>()?;
    let visits = number(arguments, "--visits", 2)?;
    println!(
        "tokens\tvisit\tarm\tfirst token ms\tprompt ms\ttokens/s\tspan ms\tbusy ms\twaiting ms\texperts read\treading ms\tn-gram groups\t\
         fetching ms\tGB read\twork MB\tfootprint GB\tblocks a list\ttoken"
    );
    for length in lengths {
        for visit in 0..=visits {
            let mut order = arms.clone();
            if visit % 2 == 1 {
                order.reverse();
            }
            for &(name, options) in &order {
                engine.prepare_prompt(&options)?;
                let before = engine.counters().bytes;
                let mut session = engine.session()?;
                let start = Instant::now();
                let read = if name == STEPS {
                    for &token in &text[..length - 1] {
                        engine.step(&mut session, token)?;
                    }
                    Prompt { total: start.elapsed(), ..Prompt::default() }
                } else {
                    engine.prompt(&mut session, &text[..length - 1], &options)?
                };
                let token = engine.step(&mut session, text[length - 1])?.best[0].id;
                let first = start.elapsed().as_secs_f64();
                // The first round leaves the store as every later one finds it.
                if visit == 0 {
                    continue;
                }
                let ms = |time: std::time::Duration| time.as_secs_f64() * 1e3;
                let bytes = engine.counters().bytes - before + read.reads as u64 * EXPERT_BYTES
                    + (read.ngram_reads * GROUP_ROWS * ROW_READ.max(ROW_BYTES)) as u64;
                println!(
                    "{length}\t{visit}\t{name}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\t{:.1}\t{}\t{:.1}\t{:.2}\t{:.0}\t{:.3}\t{:.0}\t{token}",
                    first * 1e3, ms(read.total), length as f64 / first, ms(read.span), ms(read.busy), ms(read.waiting), read.reads,
                    ms(read.reading), read.ngram_reads, ms(read.fetching), bytes as f64 / 1e9, read.memory as f64 / 1e6,
                    footprint()? as f64 / 1e9, read.joined[1] as f64 / read.joined[0].max(1) as f64,
                );
                if options.checks {
                    println!("# {} of {} rows have other experts than sums in f64", read.strays, read.checked);
                }
                println!("# before {:.1} ms, after {:.1} ms", ms(read.before), ms(read.after));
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
/// one, as in a new conversation.
pub fn prime(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (from, steps, visits) = (number(arguments, "--from", 800)?, number(arguments, "--steps", 256)?, number(arguments, "--visits", 2)?);
    if texts.len() < 2 || from < 2 || steps < 2 || texts.iter().any(|text| text.len() < from + steps) {
        return Err(format!("Pass two texts of at least {} tokens", from + steps).into());
    }
    // `64-apart` reads the experts of 64 tokens after the prompt, and `64` takes them from the pass.
    let arms = list(arguments, "--prime", "0,16,64,64-apart,256")?.iter().map(|arm| {
        let count = arm.strip_suffix("-apart");
        Ok(Options { prime: count.unwrap_or(arm).parse()?, hand_over: count.is_none(), ..Options::default() })
    }).collect::<Result<Vec<_>, std::num::ParseIntError>>()?;
    println!("text\tvisit\tprimed tokens\thanded over\tfirst token ms\tpriming ms\texperts primed\tread apart\tms a step\treads a step\tfirst 64: ms a step\treads a step");
    for visit in 0..=visits {
        let mut order = arms.clone();
        if visit % 2 == 1 {
            order.reverse();
        }
        for options in order {
            for (index, text) in texts.iter().enumerate() {
                let mut session = engine.session()?;
                let start = Instant::now();
                let read = engine.prompt(&mut session, &text[..from - 1], &options)?;
                engine.step(&mut session, text[from - 1])?;
                let first = start.elapsed().as_secs_f64() * 1e3;
                let stepped = text[from..from + steps].iter().map(|&token| {
                    let stepped = engine.step(&mut session, token)?;
                    Ok((stepped.total.as_secs_f64() * 1e3, stepped.reads as f64))
                }).collect::<std::io::Result<Vec<_>>>()?;
                if visit == 0 {
                    continue;
                }
                let mean = |part: &[(f64, f64)]| {
                    let sum = part.iter().fold((0.0, 0.0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
                    (sum.0 / part.len() as f64, sum.1 / part.len() as f64)
                };
                let (all, early) = (mean(&stepped), mean(&stepped[..steps.min(EARLY)]));
                println!(
                    "{index}\t{visit}\t{}\t{}\t{first:.1}\t{:.1}\t{}\t{}\t{:.3}\t{:.2}\t{:.3}\t{:.2}",
                    options.prime, options.hand_over, read.priming.as_secs_f64() * 1e3, read.primed, read.primed_apart, all.0, all.1, early.0, early.1,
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
pub fn repeat(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (tokens, visits) = (number(arguments, "--tokens", 8192)?, number(arguments, "--visits", 20)?);
    let text = texts.iter().max_by_key(|text| text.len()).and_then(|text| text.get(..tokens)).ok_or("Pass a longer text")?;
    let width = DRAFT_BLOCKS.len() * WIDTH as usize;
    let mut session = engine.session()?;
    for &token in text {
        engine.step(&mut session, token)?;
    }
    let place = Session::place(tokens as u32 - 1);
    // SAFETY: the steps have ended.
    let stepped: Vec<f32> = unsafe { session.captures().read(place * width, width) };
    let ahead = Options { ahead_from: 0, ..Options::default() };
    let held = ahead.window.min(tokens);
    let mut first: Option<Vec<f32>> = None;
    println!("arm\tvisit\tms\trows that changed");
    for visit in 0..visits {
        for (arm, options) in [ahead, Options { ahead_from: usize::MAX, ..ahead }].into_iter().enumerate() {
            let mut session = engine.session()?;
            let read = engine.prompt(&mut session, text, &options)?;
            let window = read.window.ok_or("The engine captures no rows")?;
            // SAFETY: the prompt has ended.
            let rows: Vec<f32> = unsafe { window.read(0, held * width) };
            let first = first.get_or_insert_with(|| {
                println!("# last row against plain steps: {:.2e}", difference(&stepped, &rows[(tokens - 1) % held * width..][..width]).mean);
                rows.clone()
            });
            let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            let changed = rows.chunks(width).zip(first.chunks(width)).filter(|(row, first)| bits(row) != bits(first)).count();
            println!("{}\t{visit}\t{:.1}\t{changed}", ["ahead", "by-routes"][arm], read.total.as_secs_f64() * 1e3);
        }
    }
    Ok(())
}

/// Reads the start of a text by the pass in each arm, and compares the recurrent state
/// and the last rows with those of the first arm.
pub fn compare(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let tokens = number(arguments, "--tokens", 4000)?;
    let text = texts.iter().max_by_key(|text| text.len()).and_then(|text| text.get(..tokens)).ok_or("Pass a longer text")?;
    let width = DRAFT_BLOCKS.len() * WIDTH as usize;
    let mut first: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
    println!("arm\tstate values with other bits\tmean distance of a block's state, 2^-24\tlargest\tlast row with other bits\tits distance, 2^-24");
    for name in list(arguments, "--arms", "best-state_sums,best,+state_pairs,+state_blocks,+state_rounded,steps")? {
        let mut session = engine.session()?;
        let row: Vec<f32> = if name == STEPS {
            for &token in text {
                engine.step(&mut session, token)?;
            }
            // SAFETY: the steps have ended.
            unsafe { session.captures().read(Session::place(tokens as u32 - 1) * width, width) }
        } else {
            let options = arm(&name)?;
            let window = engine.prompt(&mut session, text, &options)?.window.ok_or("The engine captures no rows")?;
            // SAFETY: the prompt has ended.
            unsafe { window.read((tokens - 1) % options.window.min(tokens) * width, width) }
        };
        let states: Vec<_> = (0..LAYERS - attention::BLOCKS).map(|index| session.state(index)).collect();
        let (expected, expected_row) = first.get_or_insert_with(|| (states.clone(), row.clone()));
        let changed = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let away = |expected: &[f32], found: &[f32]| distance(&expected.iter().map(|&value| f64::from(value)).collect::<Vec<_>>(), found);
        let bits: usize = expected.iter().zip(&states).map(|(a, b)| changed(a, b)).sum();
        let distances: Vec<f64> = expected.iter().zip(&states).map(|(a, b)| away(a, b)).collect();
        println!(
            "{name}\t{bits}\t{:.1}\t{:.1}\t{}\t{:.1}", distances.iter().sum::<f64>() / distances.len() as f64,
            distances.iter().fold(0.0_f64, |most, &one| most.max(one)), changed(expected_row, &row), away(expected_row, &row),
        );
    }
    Ok(())
}

/// Times the kernels outside the matrix units with a product of another chunk, one
/// after the other and beside it, on the first 4,096 tokens of the longest text.
pub fn beside(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let text = texts.iter().max_by_key(|text| text.len()).and_then(|text| text.get(..4096)).ok_or("Pass a text of 4,096 tokens")?;
    let (repeats, rounds) = (number(arguments, "--repeats", 4)?, number(arguments, "--rounds", 12)?);
    if repeats == 0 || rounds == 0 {
        return Err("Pass at least one repeat and one round".into());
    }
    let mut session = engine.session()?;
    let found = engine.time_beside(&mut session, text, repeats, rounds, true)?;
    println!("kernel\tproduct\torder\tround\tms");
    for one in &found {
        println!("{}\t{}\t{:?}\t{}\t{:.3}", one.kernel, one.product, one.order, one.round, one.time.as_secs_f64() * 1e3);
    }
    println!("# kernel, product: median ms of each order, and the part that the best order without a barrier saves");
    let mut pairs: Vec<_> = found.iter().map(|one| (one.kernel, one.product)).collect();
    pairs.sort_unstable();
    pairs.dedup();
    for (kernel, product) in pairs {
        let median = |order| {
            let mut times: Vec<_> = found.iter().filter(|one| (one.kernel, one.product, one.order) == (kernel, product, order))
                .map(|one| one.time.as_secs_f64() * 1e3).collect();
            times.sort_by(f64::total_cmp);
            (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.0
        };
        if product == "none" {
            println!("# {kernel}: {:.3}", median(Order::Kernel));
            continue;
        }
        let medians = Order::ALL.map(median);
        let best = medians[3..].iter().copied().fold(f64::INFINITY, f64::min);
        let shown: Vec<_> = Order::ALL.iter().zip(medians).map(|(order, time)| format!("{order:?} {time:.3}")).collect();
        println!("# {kernel}, {product}: {}, saves {:.1}%", shown.join(", "), 100.0 * (1.0 - best / medians[2]));
    }
    Ok(())
}
