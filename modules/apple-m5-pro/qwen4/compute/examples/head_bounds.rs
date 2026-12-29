//! Measures how many rows of the output head each first pass leaves, on the
//! hidden rows that the reference recorded.
//!
//!     cargo run --release --locked --example head_bounds -- <first model file> <record folder> [options]
//!
//! The first `--calibrate N` sequences (half of them) only find the stored
//! directions, and the others are measured. `--last N` measures the last N tokens
//! of each sequence, and all by default. `../../head.md` explains the columns.

use lwie_qwen4_metal::head::{best, Directions, Head, Prepared, Scheme, Scores, BEST};
use lwie_qwen4_metal::{gguf, qwen4};
use std::collections::HashMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

type Outcome<T> = Result<T, Box<dyn Error>>;

const USAGE: &str = "Pass the first file of the model and the folder of a record";
const WIDTH: usize = qwen4::WIDTH as usize;
/// Rows that one pass over the head scores. A verify step of Splash has up to 16.
const PASSES: [usize; 4] = [1, 4, 8, 16];
const POSITIONS: usize = 16;
const SCHEMES: [Scheme; 12] = [
    Scheme::Scales,
    Scheme::Norms,
    Scheme::Planes {
        bits: 1,
        directions: 0,
    },
    Scheme::Planes {
        bits: 2,
        directions: 0,
    },
    Scheme::Planes {
        bits: 3,
        directions: 0,
    },
    Scheme::Planes {
        bits: 4,
        directions: 0,
    },
    Scheme::Planes {
        bits: 5,
        directions: 0,
    },
    Scheme::Planes {
        bits: 0,
        directions: 256,
    },
    Scheme::Planes {
        bits: 1,
        directions: 128,
    },
    Scheme::Planes {
        bits: 2,
        directions: 32,
    },
    Scheme::Planes {
        bits: 2,
        directions: 128,
    },
    Scheme::Planes {
        bits: 3,
        directions: 32,
    },
];
/// Schemes one after another, as positions in `SCHEMES`. Each one reads its bytes
/// only for the rows that the earlier ones leave.
const ROUTES: [&[usize]; 20] = [
    &[0],
    &[1],
    &[2],
    &[3],
    &[4],
    &[5],
    &[6],
    &[7],
    &[8],
    &[9],
    &[10],
    &[11],
    // Two to four and three to five high bits, by one or two bits.
    &[3, 5],
    &[3, 4, 5],
    &[4, 5],
    &[4, 5, 6],
    // Directions first, then more bits.
    &[7, 5],
    &[9, 5],
    &[10, 5],
    &[11, 5],
];
const SEEDS: [&str; 3] = ["first pass", "previous", "best"];

fn read_floats(file: &mut File, first: usize, count: usize) -> Outcome<Vec<f32>> {
    let mut bytes = vec![0; count * WIDTH * 4];
    file.seek(SeekFrom::Start((first * WIDTH * 4) as u64))?;
    file.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect())
}

/// The best tokens and their scores, for each sequence and prefix length.
type Recorded = HashMap<(usize, usize), Vec<(u32, f32)>>;

fn recorded(path: &Path) -> Outcome<Recorded> {
    fs::read_to_string(path)?
        .lines()
        .map(|line| {
            let mut fields = line.split('\t');
            let mut number = || {
                fields
                    .next()
                    .ok_or("A line of top20.tsv is short")?
                    .parse::<usize>()
                    .map_err(Box::<dyn Error>::from)
            };
            let key = (number()?, number()?);
            let tokens = fields
                .map(|field| {
                    let (token, score) = field
                        .split_once(':')
                        .ok_or("A field of top20.tsv has no score")?;
                    Ok((token.parse()?, score.parse()?))
                })
                .collect::<Outcome<_>>()?;
            Ok((key, tokens))
        })
        .collect()
}

/// The rows that are left after each scheme of a route. All of them must hold the
/// selection.
fn follow(
    scores: &Scores,
    route: &[usize],
    at: usize,
    seeds: &[u32],
    chosen: &[u32],
) -> Outcome<Vec<Vec<u32>>> {
    let mut stages: Vec<Vec<u32>> = Vec::with_capacity(route.len());
    for &scheme in route {
        let mut kept = scores.survivors(scheme, at, seeds);
        if let Some(before) = stages.last() {
            kept.retain(|row| before.binary_search(row).is_ok());
        }
        if chosen
            .iter()
            .any(|token| kept.binary_search(token).is_err())
        {
            return Err(format!("{:?} lost one of the best tokens", SCHEMES[scheme]).into());
        }
        stages.push(kept);
    }
    Ok(stages)
}

fn distinct<'a>(rows: impl Iterator<Item = &'a u32>, of: usize) -> usize {
    let mut seen = vec![false; of];
    rows.map(|&row| usize::from(!std::mem::replace(&mut seen[row as usize], true)))
        .sum()
}

/// Bytes of a pass over the head that leaves `kept` rows after each scheme.
fn pass_bytes(route: &[usize], rows: usize, kept: &[usize]) -> usize {
    let (mut bytes, mut left, mut known) = (0, rows, 0);
    for (&scheme, &kept) in route.iter().zip(kept) {
        let scheme = SCHEMES[scheme];
        bytes += left * (scheme.extra_bytes(WIDTH) + scheme.head_bytes(WIDTH) - known);
        (left, known) = (kept, scheme.head_bytes(WIDTH));
    }
    bytes + left * SCHEMES[route[route.len() - 1]].rest_bytes(WIDTH)
}

/// The rows left at the end and the bytes of each pass, for one route, source of
/// seeds and number of rows.
type Passes = HashMap<(usize, usize, usize), Vec<(usize, usize)>>;

fn main() -> Outcome<()> {
    let mut arguments = std::env::args().skip(1);
    let (Some(model), Some(folder)) = (arguments.next(), arguments.next()) else {
        return Err(USAGE.into());
    };
    let folder = Path::new(&folder);
    let lengths: Vec<_> = fs::read_to_string(folder.join("sequences.txt"))?
        .lines()
        .map(|line| line.split_whitespace().count())
        .collect();
    let (mut calibrate, mut last) = (lengths.len() / 2, usize::MAX);
    while let Some(option) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| format!("{option} needs a value"))?
            .parse()?;
        match option.as_str() {
            "--calibrate" => calibrate = value,
            "--last" => last = value,
            _ => return Err(format!("Unknown option {option}").into()),
        }
    }
    if calibrate == 0 || calibrate >= lengths.len() {
        return Err("The record needs one sequence to calibrate and another one to measure".into());
    }
    let mut hidden = File::open(folder.join("hidden.f32"))?;
    if hidden.metadata()?.len() != (lengths.iter().sum::<usize>() * WIDTH * 4) as u64 {
        return Err("hidden.f32 does not hold one row for each token of sequences.txt".into());
    }
    let recorded = recorded(&folder.join("top20.tsv"))?;

    let start = Instant::now();
    let directory = gguf::open(Path::new(&model))?;
    let tensor = qwen4::bind(&directory)?.trunk.output;
    let mut file = File::open(&directory.parts[tensor.part].path)?;
    file.seek(SeekFrom::Start(tensor.offset))?;
    let mut packed = vec![0; tensor.bytes as usize];
    file.read_exact(&mut packed)?;
    let head = Head::new(packed, WIDTH)?;
    let whole = head.rows() * head.row_bytes();

    let known = read_floats(&mut hidden, 0, lengths[..calibrate].iter().sum())?;
    let most = SCHEMES
        .iter()
        .map(|scheme| {
            if let Scheme::Planes { directions, .. } = scheme {
                *directions
            } else {
                0
            }
        })
        .max()
        .unwrap_or(0);
    let directions = Directions::fit(&known, WIDTH, most)?;
    let schemes = SCHEMES
        .iter()
        .map(|&scheme| Prepared::new(&head, scheme, &directions))
        .collect::<Result<Vec<_>, _>>()?;
    eprintln!(
        "Prepared {} schemes in {:.1} s",
        schemes.len(),
        start.elapsed().as_secs_f64()
    );

    let mut passes = Passes::new();
    let (mut measured, mut checked, mut pairs, mut shared) = (0, 0, 0, 0);
    let mut offset = known.len() / WIDTH;
    for (sequence, &length) in lengths.iter().enumerate().skip(calibrate) {
        let start = Instant::now();
        // The token before the first measured one gives its earlier selection.
        let first = length.saturating_sub(last);
        let mut previous: Option<Vec<u32>> = None;
        if first > 0 {
            let row = read_floats(&mut hidden, offset + first - 1, 1)?;
            previous = Some(best(&Scores::new(&head, &[], &row)?.exact[0]));
        }
        for from in (first..length).step_by(POSITIONS) {
            let count = POSITIONS.min(length - from);
            let scores = Scores::new(
                &head,
                &schemes,
                &read_floats(&mut hidden, offset + from, count)?,
            )?;
            let chosen: Vec<_> = scores.exact.iter().map(|scores| best(scores)).collect();
            for (at, chosen) in chosen.iter().enumerate() {
                if let Some(expected) = recorded.get(&(sequence, from + at + 1)) {
                    let found: Vec<_> = chosen
                        .iter()
                        .map(|&token| (token, scores.exact[at][token as usize]))
                        .collect();
                    if found != *expected {
                        return Err(format!(
                            "Sequence {sequence}, prefix {}: the selection differs from top20.tsv",
                            from + at + 1
                        )
                        .into());
                    }
                    checked += 1;
                }
            }
            for pair in previous
                .iter()
                .chain(&chosen)
                .collect::<Vec<_>>()
                .windows(2)
            {
                pairs += 1;
                shared += pair[0]
                    .iter()
                    .filter(|token| pair[1].contains(token))
                    .count();
            }
            for (index, route) in ROUTES.iter().enumerate() {
                let follow =
                    |at: usize, seeds: &[u32]| follow(&scores, route, at, seeds, &chosen[at]);
                let own = (0..count)
                    .map(|at| follow(at, &scores.first_pass_best(route[0], at)))
                    .collect::<Outcome<Vec<_>>>()?;
                let ideal = (0..count)
                    .map(|at| follow(at, &chosen[at]))
                    .collect::<Outcome<Vec<_>>>()?;
                for rows in PASSES {
                    for pass in (0..count).step_by(rows).filter(|pass| pass + rows <= count) {
                        // A pass knows the selection of the token before its first row only.
                        let before = if pass > 0 {
                            Some(&chosen[pass - 1])
                        } else {
                            previous.as_ref()
                        };
                        let earlier = before
                            .map(|seeds| {
                                (pass..pass + rows)
                                    .map(|at| follow(at, seeds))
                                    .collect::<Outcome<Vec<_>>>()
                            })
                            .transpose()?;
                        let sources = [
                            Some(&own[pass..pass + rows]),
                            earlier.as_deref(),
                            Some(&ideal[pass..pass + rows]),
                        ];
                        for (seeds, stages) in sources.into_iter().enumerate() {
                            let Some(stages) = stages else { continue };
                            // One read of a head row serves all the hidden rows of the pass.
                            let kept: Vec<_> = (0..route.len())
                                .map(|stage| {
                                    distinct(
                                        stages.iter().flat_map(|stages| &stages[stage]),
                                        head.rows(),
                                    )
                                })
                                .collect();
                            let bytes = pass_bytes(route, head.rows(), &kept);
                            passes
                                .entry((index, seeds, rows))
                                .or_default()
                                .push((kept[route.len() - 1], bytes));
                        }
                    }
                }
            }
            measured += count;
            previous = chosen.last().cloned();
        }
        offset += length;
        eprintln!(
            "Sequence {sequence}: {} tokens in {:.1} s",
            length - first,
            start.elapsed().as_secs_f64()
        );
    }
    println!("{measured} tokens measured, {checked} selections equal to top20.tsv");
    println!(
        "{:.2} of the {BEST} best tokens were among the best of the token before",
        shared as f64 / pairs.max(1) as f64
    );
    println!("The head has {} rows and {whole} bytes", head.rows());
    println!("route\tseeds\trows\tpasses\textra memory\tmedian kept\tp90 kept\tmost kept\tmean bytes\tshare of head");
    for (index, route) in ROUTES.iter().enumerate() {
        let name = route
            .iter()
            .map(|&scheme| match SCHEMES[scheme] {
                Scheme::Planes { bits, directions } => {
                    format!("bits {bits} directions {directions}")
                }
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>()
            .join(", then ");
        let memory = route
            .iter()
            .map(|&scheme| SCHEMES[scheme].extra_bytes(WIDTH))
            .sum::<usize>()
            * head.rows();
        for (source, seeds) in SEEDS.iter().enumerate() {
            for rows in PASSES {
                let Some(passes) = passes.get_mut(&(index, source, rows)) else {
                    continue;
                };
                passes.sort_unstable();
                let at = |part: usize| passes[(passes.len() - 1) * part / 100].0;
                let bytes = passes.iter().map(|&(_, bytes)| bytes as f64).sum::<f64>()
                    / passes.len() as f64;
                println!(
                    "{name}\t{seeds}\t{rows}\t{}\t{memory}\t{}\t{}\t{}\t{bytes:.0}\t{:.1}%",
                    passes.len(),
                    at(50),
                    at(90),
                    at(100),
                    100.0 * bytes / whole as f64,
                );
            }
        }
    }
    Ok(())
}
