//! Replays the speculation loop over recorded texts, without a device.
//!
//!     cargo run --release --example replay -- RECORD COSTS ARMS [REPEATS]
//!
//! RECORD is a folder of `benchmarks/replay_record.py`. COSTS is a JSON file with
//! the milliseconds of a cycle's parts, and ARMS a JSON list of the ways to guess.
//! `benchmarks/qwen4-replay.md` explains both. Every arm and text gives a line of
//! JSON, for `benchmarks/replay_report.py`.

use lwie_qwen4_metal::speculation::replay::{replay, Arm, Rows, Run, Saving, Table, Tally, Text};
use lwie_qwen4_metal::speculation::{Copies, Costs, Shape, CANDIDATES, LEVELS, ROWS, SIZES};
use serde_json::{json, Value};
use std::error::Error;
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Entries of a recorded row of the target or of the model's own block.
const BEST: usize = 20;
/// Tokens of a block of the report.
const BLOCK: usize = 128;
const EDGES: usize = CANDIDATES * CANDIDATES;

struct Recorded {
    text: Text,
    drafts: Vec<(String, Vec<Run>)>,
    /// The first guesses of the model's own block, with their odds over the head.
    block: Vec<Vec<(u32, f64)>>,
}

fn words(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| u32::from_le_bytes(word))
        .collect())
}

fn floats(path: &Path) -> Result<Vec<f32>> {
    Ok(words(path)?.into_iter().map(f32::from_bits).collect())
}

fn runs(folder: &Path, name: &str) -> Result<Vec<Run>> {
    let ids = words(&folder.join(format!("{name}.ids.u32")))?;
    let codes = std::fs::read(folder.join(format!("{name}.scores.u16")))?;
    let codes: Vec<_> = codes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&code| u16::from_le_bytes(code))
        .collect();
    let runs = ids
        .chunks(LEVELS * CANDIDATES)
        .zip(codes.chunks(LEVELS * EDGES))
        .map(|(ids, codes)| Run {
            ids: std::array::from_fn(|level| {
                std::array::from_fn(|place| ids[level * CANDIDATES + place])
            }),
            scores: codes
                .iter()
                .map(|&code| -f32::from(code) / 1024.0)
                .collect(),
            levels: LEVELS,
        });
    Ok(runs.collect())
}

fn read(folder: &Path, index: &Value) -> Result<Vec<Recorded>> {
    let list = |value: &Value| value.as_array().cloned().unwrap_or_default();
    list(&index["texts"])
        .iter()
        .map(|entry| {
            let name = entry["name"].as_str().ok_or("a text has no name")?;
            let number = |key: &str| {
                entry[key]
                    .as_u64()
                    .map(|value| value as usize)
                    .ok_or(format!("{name} has no {key}"))
            };
            let (first, starts) = (number("first")?, number("starts")?);
            let path = |kind: &str| folder.join(format!("{name}.{kind}"));
            let (ids, shares) = (
                words(&path("target.ids.u32"))?,
                floats(&path("target.odds.f32"))?,
            );
            let rows = ids
                .chunks(BEST)
                .zip(shares.chunks(BEST))
                .map(|(ids, shares)| {
                    ids.iter()
                        .copied()
                        .zip(shares.iter().map(|&share| f64::from(share)))
                        .filter(|share| share.1 > 0.0)
                        .collect()
                });
            let block = if index["block"] == true {
                let (ids, scores) = (
                    words(&path("block.ids.u32"))?,
                    floats(&path("block.scores.f32"))?,
                );
                ids.chunks(BEST)
                    .zip(scores.chunks(BEST))
                    .map(|(ids, scores)| {
                        ids.iter()
                            .copied()
                            .zip(scores.iter().map(|&score| f64::from(score)))
                            .collect()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Ok(Recorded {
                text: Text {
                    name: name.into(),
                    tokens: words(&path("tokens.u32"))?,
                    starts: first..=first + starts - 1,
                    odds: vec![Vec::new(); first].into_iter().chain(rows).collect(),
                },
                drafts: list(&index["drafts"])
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|draft| Ok((draft.to_string(), runs(folder, &format!("{name}.{draft}"))?)))
                    .collect::<Result<_>>()?,
                block,
            })
        })
        .collect()
}

/// A figure for each row after the first. Rows without one have 0.
fn places(value: &Value) -> [f64; ROWS] {
    std::array::from_fn(|row| {
        row.checked_sub(1)
            .and_then(|row| value[row].as_f64())
            .unwrap_or(0.0)
    })
}

/// Milliseconds for every number of rows, on lines between those that were measured.
fn table(costs: &Value) -> Result<Table> {
    let pass = costs["pass"].as_object().ok_or("COSTS has no pass")?;
    let mut known: Vec<(usize, f64)> = pass
        .iter()
        .map(|(rows, time)| Ok((rows.parse()?, time.as_f64().ok_or("a pass has no time")?)))
        .collect::<Result<_>>()?;
    known.sort_by_key(|entry| entry.0);
    if known.first().map(|entry| entry.0) != Some(1)
        || known.last().map(|entry| entry.0) != Some(ROWS)
    {
        return Err("COSTS needs the time of a pass of 1 and of 16 rows".into());
    }
    let mut times = [0.0; ROWS + 1];
    for pair in known.windows(2) {
        let [(low, start), (high, end)] = [pair[0], pair[1]];
        for (rows, time) in times.iter_mut().enumerate().take(high + 1).skip(low) {
            *time = start + (end - start) * (rows - low) as f64 / (high - low) as f64;
        }
    }
    let number = |key: &str| costs[key].as_f64().ok_or(format!("COSTS has no {key}"));
    Ok(Table {
        pass: times,
        alone: places(&costs["alone"]),
        beside: places(&costs["beside"]),
        draft: number("draft")?,
        rest: number("rest")?,
    })
}

/// What an arm asks for beside the loop's own settings.
struct Plan {
    arm: Arm,
    drafts: Vec<String>,
    /// Weights of the block's odds and of the draft's own ones in the first guess.
    block: Option<f64>,
    /// The same with the target's own odds, which no draft can know: a bound.
    ideal: Option<f64>,
    /// Exponents of the draft's and the block's odds in the first guess, and the score
    /// of a candidate that the block does not list.
    product: Option<[f64; 3]>,
    /// The product is used only where the draft's best first guess has less than these odds.
    unsure: f64,
    /// Cycles between two trials of the draft that is not in use.
    trial: u64,
    /// Milliseconds more of a run of the draft.
    more: f64,
    /// Goes on from the copied guesses of the texts before in the record.
    carry: bool,
}

fn plan(arm: &Value, temperature: f64, table: &Table, whole: bool) -> Result<Plan> {
    let number = |key: &str| arm[key].as_f64();
    let count = |key: &str, other: usize| arm[key].as_u64().map_or(other, |value| value as usize);
    let rows = match &arm["rows"] {
        Value::Null => Rows::Sized,
        Value::String(kind) if kind == "sized" => Rows::Sized,
        Value::String(kind) if kind == "free" => Rows::Free,
        Value::Number(floor) => {
            Rows::Floors([floor.as_f64().ok_or("a floor is not a number")?; ROWS])
        }
        Value::Array(floors) => {
            let floors: Vec<_> = floors.iter().filter_map(Value::as_f64).collect();
            let last = *floors.last().ok_or("an arm has no floors")?;
            // The first row holds a known token and has no floor.
            Rows::Floors(std::array::from_fn(|row| {
                *floors.get(row.saturating_sub(1)).unwrap_or(&last)
            }))
        }
        other => return Err(format!("{other} does not say which rows to check").into()),
    };
    let steps = if whole {
        size_costs(table)
    } else {
        [0.0; SIZES.len()]
    };
    let rate = number("rate").unwrap_or(2.7 / (table.pass[4] + table.draft + table.rest));
    // The loop's own table, unless the arm gives one cost for every row.
    let costs = match number("row") {
        None if !whole => Costs {
            pass: std::array::from_fn(|row| table.pass[row + 1]),
            alone: table.alone,
            beside: table.beside,
            rate,
            sizes: steps,
        },
        row => Costs {
            sizes: steps,
            ..Costs::line(row.unwrap_or(0.0), rate)
        },
    };
    Ok(Plan {
        arm: Arm {
            shape: Shape {
                temperature,
                cut: number("cut").unwrap_or(1.0),
                flat: number("flat").unwrap_or(1.0),
                children: count("children", 4),
                levels: count("levels", LEVELS),
                rows: count("most", ROWS),
                lookup: arm["lookup"].as_u64().map(|value| value as usize),
                trust: number("trust").unwrap_or(Shape::new(temperature).trust),
                by_place: true,
                beside: places(&arm["beside"]),
            },
            rows,
            whole,
            costs,
            saving: Saving {
                leftover: number("leftover"),
                poor: number("poor"),
            },
        },
        drafts: match &arm["draft"] {
            Value::String(name) => vec![name.clone()],
            Value::Array(names) => names
                .iter()
                .filter_map(|name| name.as_str().map(String::from))
                .collect(),
            _ => return Err("an arm has no draft".into()),
        },
        block: number("block"),
        ideal: number("ideal"),
        product: arm["product"].as_array().map(|terms| {
            std::array::from_fn(|term| terms.get(term).and_then(Value::as_f64).unwrap_or(0.0))
        }),
        unsure: number("unsure").unwrap_or(f64::INFINITY),
        trial: count("trial", 32) as u64,
        more: number("more").unwrap_or(0.0),
        carry: arm["carry"] == true,
    })
}

/// What a pass of each size takes more than one of a single row.
fn size_costs(table: &Table) -> [f64; SIZES.len()] {
    SIZES.map(|size| table.pass[size] - table.pass[1])
}

/// The first guess chosen by the block among the draft's candidates. `share` is the
/// weight of the block's odds, and the rest that of the draft's.
fn first_by_block(run: &mut Run, block: &[(u32, f64)], share: f64) {
    let best = |scores: &mut dyn Iterator<Item = f64>| scores.fold(f64::NEG_INFINITY, f64::max);
    let theirs: [f64; CANDIDATES] = std::array::from_fn(|place| {
        block
            .iter()
            .find(|entry| entry.0 == run.ids[0][place])
            .map_or(f64::NEG_INFINITY, |entry| entry.1)
    });
    if theirs.iter().all(|score| score.is_infinite()) {
        return;
    }
    let odds = |scores: &[f64]| {
        let top = best(&mut scores.iter().copied());
        let own: Vec<_> = scores.iter().map(|score| (score - top).exp()).collect();
        let sum: f64 = own.iter().sum();
        own.into_iter().map(|own| own / sum).collect::<Vec<_>>()
    };
    let own: Vec<_> = run.scores[..CANDIDATES]
        .iter()
        .map(|&score| f64::from(score))
        .collect();
    for (place, (own, theirs)) in odds(&own).into_iter().zip(odds(&theirs)).enumerate() {
        run.scores[place] = ((1.0 - share) * own + share * theirs).ln() as f32;
    }
}

/// The odds of the draft's best first guess.
fn best_odds(run: &Run) -> f64 {
    let scores = &run.scores[..CANDIDATES];
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    1.0 / scores
        .iter()
        .map(|score| f64::from(score - best).exp())
        .sum::<f64>()
}

/// The first guess from the product of the draft's odds and the block's.
fn multiply(run: &mut Run, block: &[(u32, f64)], [own, theirs, missing]: [f64; 3]) {
    let best = block
        .iter()
        .map(|entry| entry.1)
        .fold(f64::NEG_INFINITY, f64::max);
    for (id, score) in run.ids[0].iter().zip(&mut run.scores) {
        let found = block.iter().find(|entry| entry.0 == *id);
        *score = (own * f64::from(*score)
            + found.map_or(missing, |entry| theirs * (entry.1 - best))) as f32;
    }
}

fn run(
    recorded: &Recorded,
    plan: &Plan,
    table: &Table,
    copies: &mut Copies,
    seed: u64,
) -> Result<Tally> {
    let first = *recorded.text.starts.start();
    let sets = plan
        .drafts
        .iter()
        .map(|name| {
            recorded
                .drafts
                .iter()
                .find(|entry| entry.0 == *name)
                .map(|entry| &entry.1)
                .ok_or(format!("no draft is named {name}"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    // With two drafts: the recent tokens of a cycle of each.
    let mut recent = [3.0, 3.0];
    let (mut used, mut runs) = (0, 0_u64);
    let table = Table {
        draft: table.draft + plan.more,
        ..table.clone()
    };
    let draft = |start: usize, tally: &Tally| {
        if sets.len() == 2 {
            if let Some(&(_, tokens, _)) = tally.trace.last() {
                recent[used] += (f64::from(tokens) - recent[used]) / 16.0;
            }
            runs += 1;
            let better = usize::from(recent[1] > recent[0]);
            used = if runs % plan.trial == 0 {
                1 - better
            } else {
                better
            };
        }
        let mut run = sets[used][start - first].clone();
        if let Some(share) = plan.block {
            first_by_block(&mut run, &recorded.block[start - first], share);
        }
        if let Some(terms) = plan.product.filter(|_| best_odds(&run) < plan.unsure) {
            multiply(&mut run, &recorded.block[start - first], terms);
        }
        if let Some(share) = plan.ideal {
            let target: Vec<_> = recorded.text.odds[start]
                .iter()
                .map(|&(token, odds)| (token, odds.ln()))
                .collect();
            first_by_block(&mut run, &target, share);
        }
        run
    };
    Ok(replay(
        &recorded.text,
        draft,
        &table,
        &plan.arm,
        copies,
        seed,
    )?)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (record, costs, arms, repeats) = match args.as_slice() {
        [record, costs, arms] => (record, costs, arms, 32),
        [record, costs, arms, repeats] => (record, costs, arms, repeats.parse()?),
        _ => return Err("usage: replay RECORD COSTS ARMS [REPEATS]".into()),
    };
    let json = |path: &Path| -> Result<Value> {
        Ok(serde_json::from_slice(&std::fs::read(path).map_err(
            |error| format!("{}: {error}", path.display()),
        )?)?)
    };
    let (folder, costs, arms) = (
        Path::new(record),
        json(Path::new(costs))?,
        json(Path::new(arms))?,
    );
    let index = json(&folder.join("record.json"))?;
    let texts = read(folder, &index)?;
    let table = table(&costs)?;
    let temperature = index["temperature"]
        .as_f64()
        .ok_or("the record has no temperature")?;
    // As built, a pass takes the time of its rows. With `whole`, of the size chosen for it.
    let whole = costs["whole"] == true;
    let arms = arms.as_array().ok_or("ARMS is not a list")?;
    let plans = arms
        .iter()
        .map(|arm| plan(arm, temperature, &table, whole))
        .collect::<Result<Vec<_>>>()?;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let jobs: Vec<_> = (0..plans.len())
        .flat_map(|arm| (0..texts.len()).map(move |text| (arm, text)))
        .collect();
    let done = std::sync::Mutex::new(vec![Value::Null; jobs.len()]);
    let work = || -> std::result::Result<(), String> {
        loop {
            let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(&(arm, text)) = jobs.get(job) else {
                return Ok(());
            };
            let line = line(&arms[arm], &plans[arm], &texts[..=text], &table, repeats)
                .map_err(|error| error.to_string())?;
            done.lock().expect("no thread panics")[job] = line;
        }
    };
    std::thread::scope(|scope| {
        let count = std::thread::available_parallelism().map_or(1, usize::from);
        let threads: Vec<_> = (0..count).map(|_| scope.spawn(work)).collect();
        threads
            .into_iter()
            .try_for_each(|thread| thread.join().expect("no thread panics"))
    })?;
    done.into_inner()?
        .iter()
        .for_each(|line| println!("{line}"));
    Ok(())
}

fn line(
    arm: &Value,
    plan: &Plan,
    texts: &[Recorded],
    table: &Table,
    repeats: u64,
) -> Result<Value> {
    let (recorded, before) = texts.split_last().ok_or("the record has no text")?;
    let first = *recorded.text.starts.start();
    let mut blocks = vec![[0.0; 3]; recorded.text.starts.clone().count().div_ceil(BLOCK)];
    let (mut rows, mut beside, mut drafts, mut sizes) = (0, 0, 0, [0; ROWS + 1]);
    let (mut matches, mut copied) = (0, 0);
    // By kind, drawn and copied, and level: guesses, taken, expected, and bits of surprise.
    let mut fit = [[[0.0; 4]; ROWS]; 2];
    for seed in 0..repeats {
        // Seeds far apart: the generator adds a constant for each number.
        let seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d);
        let mut copies = Copies::new(if plan.arm.shape.trust > 0.0 {
            0.0
        } else {
            plan.arm.shape.temperature
        });
        for earlier in before.iter().filter(|_| plan.carry) {
            run(earlier, plan, table, &mut copies, seed)?;
        }
        let tally = run(recorded, plan, table, &mut copies, seed)?;
        for guess in &tally.guesses {
            let odds = if guess.taken {
                guess.chance
            } else {
                1.0 - guess.chance
            };
            let own = [
                1.0,
                f64::from(u8::from(guess.taken)),
                guess.chance,
                -odds.max(1e-9).log2(),
            ];
            fit[usize::from(guess.copied)][guess.level]
                .iter_mut()
                .zip(own)
                .for_each(|(sum, value)| *sum += value);
        }
        (matches, copied) = (matches + tally.matches, copied + tally.copied);
        for (start, tokens, time) in tally.trace {
            let block = &mut blocks[(start - first) / BLOCK];
            *block = [
                block[0] + f64::from(tokens),
                block[1] + time,
                block[2] + 1.0,
            ];
        }
        (rows, beside, drafts) = (
            rows + tally.rows,
            beside + tally.beside,
            drafts + tally.drafts,
        );
        sizes
            .iter_mut()
            .zip(tally.sizes)
            .for_each(|(sum, count)| *sum += count);
    }
    Ok(
        json!({"arm": arm, "text": recorded.text.name, "repeats": repeats, "blocks": blocks, "rows": rows, "beside": beside, "drafts": drafts, "sizes": sizes,
             "matches": matches, "copied": copied, "fit": {"drawn": fit[0], "copied": fit[1]}}),
    )
}
