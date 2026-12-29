//! Reports how concentrated the recorded expert routes are and what a store
//! with fewer slots than experts would read. It prints Markdown tables.
//!
//!     cargo run --release --example routing -- <record folder>... [options]
//!
//! The folders come from the `reference` example. Every line of their
//! `sequences.txt` is one session, replayed in the order given. Options:
//!
//! - `--prompts 812,1033`: prompt tokens of each session (0)
//! - `--earlier N`: the first N sessions fill the store, choose the fixed set
//!   and are not counted (0)
//! - `--slots 6614,7244,7874`: sizes of the store
//! - `--rows 1,2,4,8`: tokens of a pass, all accepted
//! - `--half-lives 128,256,1024`: tokens in which a use loses half its value
//! - `--chunk 2048`: prompt tokens of a pass
//! - `--branches FOLDER`: sequences that leave a session with rejected tokens

use lwie_qwen4_metal::routing::store::{run, Outcome, Policy, Replay, DEPTHS, LEADS, PARTS};
use lwie_qwen4_metal::routing::{
    covered, covering, distinct, ranked, read, recalled, repeated, uses, Session,
};
use lwie_qwen4_metal::routing::{BLOCKS, EXPERTS, KEYS};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{error::Error, path::PathBuf};

struct Options {
    prompts: Vec<usize>,
    earlier: usize,
    slots: Vec<usize>,
    rows: Vec<usize>,
    half_lives: Vec<f64>,
    chunk: usize,
    branches: Option<PathBuf>,
}

fn list<T: std::str::FromStr>(value: &str) -> Result<Vec<T>, T::Err> {
    value.split(',').map(str::parse).collect()
}

fn percent(share: f64) -> String {
    format!("{:.2}%", share * 100.0)
}

fn row(cells: impl IntoIterator<Item = String>) {
    println!("| {} |", cells.into_iter().collect::<Vec<_>>().join(" | "));
}

/// A table whose first column holds names and the others numbers.
fn header(names: &[&str]) {
    row(names.iter().map(|name| name.to_string()));
    println!("| ---{} |", " | ---:".repeat(names.len() - 1));
}

fn concentration(sessions: &[Session]) {
    println!("\n## Experts that cover the generated uses\n");
    println!("The fewest experts of each block that hold a share of its uses, as median (lowest to highest block).\n");
    header(&["Session", "Tokens", "90%", "99%", "99.9%", "All"]);
    let mut total = vec![0; KEYS];
    let line = |name: &str, tokens: usize, counts: &[u64]| {
        let shares = [900, 990, 999, 1000].map(|share| {
            let mut sizes: Vec<_> = counts
                .chunks(EXPERTS)
                .map(|block| covering(block, share).len())
                .collect();
            sizes.sort_unstable();
            format!(
                "{} ({} to {})",
                sizes[BLOCKS / 2],
                sizes[0],
                sizes[BLOCKS - 1]
            )
        });
        row([name.to_string(), tokens.to_string()]
            .into_iter()
            .chain(shares));
    };
    for session in sessions {
        let counts = uses(session, session.generated());
        total
            .iter_mut()
            .zip(&counts)
            .for_each(|(all, one)| *all += one);
        line(&session.name, session.generated().len(), &counts);
    }
    line(
        "Together",
        sessions
            .iter()
            .map(|session| session.generated().len())
            .sum(),
        &total,
    );

    println!("\nPer block, all sessions together.\n");
    header(&["Block", "90%", "99%", "99.9%", "All"]);
    for (block, counts) in total.chunks(EXPERTS).enumerate() {
        row([block.to_string()]
            .into_iter()
            .chain([900, 990, 999, 1000].map(|share| covering(counts, share).len().to_string())));
    }
}

fn movement(sessions: &[Session], slots: usize) {
    // One count for each quarter of each session.
    let mut parts = Vec::new();
    for session in sessions {
        let reply = session.generated();
        let at = |part| reply.start + reply.len() * part / PARTS;
        parts.push((
            session,
            (0..PARTS)
                .map(|part| uses(session, at(part)..at(part + 1)))
                .collect::<Vec<_>>(),
        ));
    }
    let whole = |parts: &[Vec<u64>]| {
        (0..KEYS)
            .map(|key| parts.iter().map(|part| part[key]).sum())
            .collect::<Vec<u64>>()
    };
    let best = |counts: &[u64]| {
        let mut set = ranked(counts);
        set.truncate(slots);
        set
    };

    println!("\n## How much the set moves\n");
    println!(
        "Share of the uses of each column that fall on the {slots} most used experts of the row.\n"
    );
    header(
        &["Chosen from"]
            .into_iter()
            .chain(parts.iter().map(|(session, _)| session.name.as_str()))
            .collect::<Vec<_>>(),
    );
    for (session, counts) in &parts {
        let set = best(&whole(counts));
        row([session.name.clone()].into_iter().chain(
            parts
                .iter()
                .map(|(_, other)| percent(covered(&whole(other), &set))),
        ));
    }
    println!("\nThe same with the set of the first quarter of each session.\n");
    header(&[
        "Session",
        "Quarter 1",
        "Quarter 2",
        "Quarter 3",
        "Quarter 4",
    ]);
    for (session, counts) in &parts {
        let set = best(&counts[0]);
        row([session.name.clone()]
            .into_iter()
            .chain(counts.iter().map(|part| percent(covered(part, &set)))));
    }
}

fn prediction(sessions: &[Session]) {
    println!("\n## What predicts the experts of a token\n");
    header(&["Predictor", "Uses it names"]);
    for depth in [8, 12, 16] {
        if let Some(share) = recalled(sessions, depth) {
            row([
                format!("Best {depth} of the next block's router, blocks 1 to 39"),
                percent(share),
            ]);
        }
    }
    for window in [1, 2, 4, 8, 16, 32, 64] {
        let name = if window == 1 {
            "Same block, previous token".into()
        } else {
            format!("Same block, previous {window} tokens")
        };
        row([name, percent(repeated(sessions, window))]);
    }
}

fn verify_rows(sessions: &[Session], branches: Option<&[Session]>) {
    println!("\n## Different experts of a block in one pass\n");
    println!("Mean over the blocks and the passes.\n");
    header(&["Rows", "Text"]);
    let all: Vec<_> = sessions.iter().collect();
    for rows in [1, 2, 4, 8, 16] {
        let groups = sessions.iter().enumerate().flat_map(|(index, session)| {
            session
                .generated()
                .step_by(rows)
                .filter(move |start| start + rows <= session.tokens.len())
                .map(move |start| (start..start + rows).map(|token| (index, token)).collect())
        });
        row([
            rows.to_string(),
            distinct(groups, &all).map_or("no pass".into(), |mean| format!("{mean:.1}")),
        ]);
    }
    let Some(branches) = branches else { return };

    // The rows of a pass start with the last shared token, which is always accepted.
    let forks: Vec<_> = branches
        .iter()
        .filter_map(|branch| {
            let shared = |session: &Session| {
                branch
                    .tokens
                    .iter()
                    .zip(&session.tokens)
                    .take_while(|(a, b)| a == b)
                    .count()
            };
            let (session, shared) = sessions
                .iter()
                .enumerate()
                .map(|(index, session)| (index, shared(session)))
                .max_by_key(|&(index, shared)| (shared, std::cmp::Reverse(index)))?;
            (shared > 0 && shared < branch.tokens.len()).then_some((session, branch, shared))
        })
        .collect();
    println!("\nAfter the same tokens, {} branches of rejected rows. The first row of a pass is always accepted.\n", forks.len());
    header(&["Rows", "Branches", "Accepted rows", "Rejected rows"]);
    for rows in [2, 4, 8, 16] {
        let mut means = Vec::new();
        for rejected in [false, true] {
            let sources: Vec<_> = forks
                .iter()
                .map(|&(session, branch, _)| if rejected { branch } else { &sessions[session] })
                .collect();
            let groups: Vec<Vec<_>> = forks
                .iter()
                .enumerate()
                .filter(|(_, (session, branch, shared))| {
                    shared - 1 + rows <= branch.tokens.len().min(sessions[*session].tokens.len())
                })
                .map(|(index, (_, _, shared))| {
                    (shared - 1..shared - 1 + rows)
                        .map(|token| (index, token))
                        .collect()
                })
                .collect();
            if means.is_empty() {
                means.push(groups.len().to_string());
            }
            means.push(
                distinct(groups, &sources).map_or("no pass".into(), |mean| format!("{mean:.1}")),
            );
        }
        row([rows.to_string()].into_iter().chain(means));
    }
}

/// Runs the cases on every core and keeps their order.
fn parallel<T: Sync, R: Send>(cases: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let take = || {
        std::iter::from_fn(|| {
            let at = next.fetch_add(1, Ordering::Relaxed);
            cases.get(at).map(|case| (at, work(case)))
        })
        .collect::<Vec<_>>()
    };
    let mut results: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..std::thread::available_parallelism().map_or(1, usize::from))
            .map(|_| scope.spawn(take))
            .collect();
        threads
            .into_iter()
            .flat_map(|thread| thread.join().expect("a replay failed"))
            .collect()
    });
    results.sort_by_key(|(at, _)| *at);
    results.into_iter().map(|(_, result)| result).collect()
}

fn store(sessions: &[Session], options: &Options) {
    let mut policies = vec![
        ("Optimum".to_string(), Policy::Optimum),
        ("Adaptive, as Splash".into(), Policy::Adaptive),
        ("Least recently used".into(), Policy::Recent),
    ];
    for &half_life in &options.half_lives {
        policies.push((
            format!("Frequency, half-life {half_life}"),
            Policy::Frequent(half_life),
        ));
        policies.push((
            format!("Switching, half-life {half_life}"),
            Policy::Switching(half_life),
        ));
    }
    if options.earlier > 0 {
        let mut counts = vec![0; KEYS];
        for session in &sessions[..options.earlier] {
            counts
                .iter_mut()
                .zip(uses(session, 0..session.tokens.len()))
                .for_each(|(all, one)| *all += one);
        }
        policies.push((
            "Fixed from earlier sessions".into(),
            Policy::Fixed(ranked(&counts)),
        ));
    }

    println!("\n## Experts read\n");
    println!("{} earlier sessions fill the store. The range covers the quarters of the counted sessions.", options.earlier);
    println!("A waiting block misses at least one expert. Other reads belong to prompts and earlier sessions.");
    let mut read_ahead = Vec::new();
    for &rows in &options.rows {
        println!(
            "\nPasses of {rows} accepted {}.\n",
            if rows == 1 { "token" } else { "tokens" }
        );
        header(&[
            "Policy",
            "Slots",
            "Uses resident",
            "Misses per token",
            "Range",
            "Quarters below Splash",
            "Waiting blocks per token",
            "Other reads",
        ]);
        let replay = Replay::new(sessions, options.earlier, rows, options.chunk);
        let cases: Vec<_> = options
            .slots
            .iter()
            .flat_map(|&slots| policies.iter().map(move |policy| (slots, policy)))
            .collect();
        let outcomes = parallel(&cases, |(slots, (_, policy))| {
            run(&replay, sessions, policy, *slots)
        });
        let splash: Vec<_> = cases
            .iter()
            .zip(&outcomes)
            .filter(|((_, (_, policy)), _)| *policy == Policy::Adaptive)
            .map(|((slots, _), outcome)| (*slots, outcome.parts.clone()))
            .collect();
        for ((slots, (name, policy)), outcome) in cases.into_iter().zip(outcomes) {
            let (_, splash) = splash
                .iter()
                .find(|(size, _)| *size == slots)
                .expect("every size runs Splash's policy");
            let below = outcome
                .parts
                .iter()
                .zip(splash)
                .filter(|(part, splash)| part.1 < splash.1)
                .count();
            let quarters = outcome.parts.iter().filter(|part| part.0 > 0).count();
            let parts = outcome
                .parts
                .iter()
                .filter(|part| part.0 > 0)
                .map(|part| part.1 as f64 / part.0 as f64);
            let (low, high) = parts.fold((f64::MAX, 0.0f64), |(low, high), part| {
                (low.min(part), high.max(part))
            });
            row([
                name.clone(),
                slots.to_string(),
                percent(1.0 - outcome.misses as f64 / outcome.uses as f64),
                format!("{:.3}", outcome.per_token(outcome.misses)),
                format!("{low:.3} to {high:.3}"),
                format!("{below} of {quarters}"),
                format!("{:.3}", outcome.per_token(outcome.waits)),
                outcome.other_reads.to_string(),
            ]);
            if *policy != Policy::Optimum {
                read_ahead.push((rows, slots, name.clone(), outcome));
            }
        }
    }
    if read_ahead
        .iter()
        .any(|(.., outcome)| outcome.ahead.is_some())
    {
        ahead(&read_ahead);
    }
}

fn ahead(outcomes: &[(usize, usize, String, Outcome)]) {
    println!("\n## Reading ahead for the next block\n");
    println!("Each block reads the likeliest absent experts of the next one. A right read arrives in time in this count.\n");
    header(&[
        "Policy",
        "Rows",
        "Slots",
        "Reads at most",
        "Misses avoided",
        "Wrong reads per token",
        "Waiting blocks per token",
    ]);
    for (rows, slots, name, outcome) in outcomes {
        for (ahead, depth) in outcome.ahead.iter().flatten().zip(DEPTHS) {
            row([
                name.clone(),
                rows.to_string(),
                slots.to_string(),
                depth.to_string(),
                percent(ahead.right as f64 / outcome.misses.max(1) as f64),
                format!("{:.3}", outcome.per_token(ahead.reads - ahead.right)),
                format!("{:.3}", outcome.per_token(ahead.waits)),
            ]);
        }
    }

    println!("\nReading only the likeliest one, and only if its score leads the ninth of its row by enough.\n");
    header(&[
        "Policy",
        "Rows",
        "Slots",
        "Lead at least",
        "Misses avoided",
        "Wrong reads per token",
        "Waiting blocks per token",
    ]);
    for (rows, slots, name, outcome) in outcomes {
        for (ahead, least) in outcome.sure.iter().flatten().zip(LEADS) {
            row([
                name.clone(),
                rows.to_string(),
                slots.to_string(),
                format!("{least:.2}"),
                percent(ahead.right as f64 / outcome.misses.max(1) as f64),
                format!("{:.3}", outcome.per_token(ahead.reads - ahead.right)),
                format!("{:.3}", outcome.per_token(ahead.waits)),
            ]);
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut options = Options {
        prompts: Vec::new(),
        earlier: 0,
        slots: vec![6614, 7244, 7874],
        rows: vec![1, 2, 4, 8],
        half_lives: vec![128.0, 256.0, 1024.0],
        chunk: 2048,
        branches: None,
    };
    let mut sessions = Vec::new();
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        if !argument.starts_with("--") {
            sessions.extend(read(argument.as_ref())?);
            continue;
        }
        let value = arguments
            .next()
            .ok_or_else(|| format!("{argument} needs a value"))?;
        match argument.as_str() {
            "--prompts" => options.prompts = list(&value)?,
            "--earlier" => options.earlier = value.parse()?,
            "--slots" => options.slots = list(&value)?,
            "--rows" => options.rows = list(&value)?,
            "--half-lives" => options.half_lives = list(&value)?,
            "--chunk" => options.chunk = value.parse()?,
            "--branches" => options.branches = Some(value.into()),
            _ => return Err(format!("Unknown option {argument}").into()),
        }
    }
    if options.prompts.len() > sessions.len() || options.earlier >= sessions.len() {
        return Err(format!(
            "{} sessions: pass folders, and fewer earlier sessions and prompts than that",
            sessions.len()
        )
        .into());
    }
    for (session, &prompt) in sessions.iter_mut().zip(&options.prompts) {
        session.prompt = prompt;
    }
    if let Some(session) = sessions
        .iter()
        .find(|session| session.generated().len() < PARTS)
    {
        return Err(format!("{} generates fewer than {PARTS} tokens", session.name).into());
    }
    if options.chunk == 0
        || options.rows.contains(&0)
        || options
            .half_lives
            .iter()
            .any(|&tokens| tokens <= 0.0 || tokens.is_nan())
    {
        return Err("Rows, chunks and half-lives must be positive".into());
    }
    if options.slots.iter().any(|&slots| slots < EXPERTS) {
        return Err(
            format!("A store needs {EXPERTS} slots, one for each expert of a block").into(),
        );
    }

    println!("# Expert routes of {} sessions", sessions.len());
    concentration(&sessions);
    movement(&sessions, options.slots[0]);
    prediction(&sessions);
    let branches = options.branches.as_deref().map(read).transpose()?;
    verify_rows(&sessions, branches.as_deref());
    store(&sessions, &options);
    Ok(())
}
