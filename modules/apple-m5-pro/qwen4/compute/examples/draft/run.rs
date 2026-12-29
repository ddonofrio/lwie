use lwie_qwen4_metal::draft::list::{Span, LISTED};
use lwie_qwen4_metal::draft::{
    Dispatch, Draft, Folder, Guesses, Request, Sizes, Tuning, Vocabulary, Window, BLOCK,
    CANDIDATES, LEVELS, MOST_ROWS, TILE, WINDOW,
};
use lwie_qwen4_metal::embedding::Table;
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::{self, Directory};
use lwie_qwen4_metal::metal::{footprint, Device, Times, View, HARDWARE};
use lwie_qwen4_metal::output::parts::split;
use lwie_qwen4_metal::qwen4::WIDTH;
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

type Outcome<T> = Result<T, Box<dyn Error>>;

/// Runs of each choice, and of each dispatch alone. The figures are medians.
const REPEATS: usize = 101;
/// Starts whose guesses each choice repeats.
const COMPARED: usize = 200;
/// Rows that join the window in a timed run: those of a pass that keeps three guesses.
const JOINED: usize = 4;
/// The odds of `record`: the launch's temperature and the best cut of `benchmarks/qwen4-drafts.md`.
const TEMPERATURE: f32 = 1.0;
const CUT: f32 = 0.9;

/// A range of the head, the listed tokens beside it, and those whose rows are new.
const SPANS: [(Vocabulary, usize, usize); 8] = [
    (Vocabulary::Narrow, 0, 0),
    (Vocabulary::Middle, 0, 0),
    (Vocabulary::Whole, 0, 0),
    (Vocabulary::Listed, 0, 0),
    (Vocabulary::Listed, LISTED / 4, 0),
    (Vocabulary::Listed, LISTED, 0),
    (Vocabulary::Listed, LISTED, 64),
    (Vocabulary::Narrow, LISTED, 0),
];

struct Text {
    name: String,
    prompt: usize,
    tokens: Vec<u32>,
    captures: View,
    /// Rows of `captures`.
    rows: usize,
}

struct Target {
    device: Device,
    embedding: Table,
    head: View,
}

pub fn main() -> Outcome<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let arguments: Vec<_> = arguments.iter().map(String::as_str).collect();
    let (model, folder, texts, captures, output) = match arguments[..] {
        ["record", model, folder, texts, captures, output] => (model, folder, texts, captures, Some((output, Tuning::default()))),
        ["record", model, folder, texts, captures, output, arm] => {
            let (_, tuning) = choices().into_iter().find(|(name, _)| *name == arm).ok_or("No arm has this name")?;
            (model, folder, texts, captures, Some((output, tuning)))
        }
        ["time", model, folder, texts, captures] => (model, folder, texts, captures, None),
        _ => return Err("Pass record or time, the model, the draft, the texts and the captures, and for record the output and perhaps an arm".into()),
    };
    let device = Device::open()?;
    if device.name() != HARDWARE {
        return Err(format!("The draft needs {HARDWARE}, and this is {}", device.name()).into());
    }
    let directory = gguf::open(Path::new(model))?;
    let target = Target {
        embedding: Table::Resident(tensor(&device, &directory, "token_embd.weight")?),
        head: tensor(&device, &directory, "output.weight")?,
        device,
    };
    // SAFETY: no command uses the head yet.
    split(unsafe { target.head.bytes_mut() }, WIDTH as usize, 8)?;
    let folder = Folder::open(Path::new(folder))?;
    let texts = read_texts(
        &target.device,
        &folder,
        Path::new(texts),
        Path::new(captures),
        if output.is_some() { usize::MAX } else { 1 },
    )?;
    match output {
        Some((output, tuning)) => record(&target, &folder, &texts, Path::new(output), tuning),
        None => time(&target, &folder, &texts[0]),
    }
}

fn tensor(device: &Device, directory: &Directory, name: &str) -> Outcome<View> {
    let tensor = directory
        .tensors
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or("The model lacks a tensor")?;
    let view = device.buffer(tensor.bytes as usize)?.whole();
    // SAFETY: no command uses the new buffer yet.
    ModelFiles::open(directory)?.read(tensor, 0, unsafe { view.bytes_mut() })?;
    Ok(view)
}

fn read_texts(
    device: &Device,
    folder: &Folder,
    texts: &Path,
    captures: &Path,
    most: usize,
) -> Outcome<Vec<Text>> {
    let index: serde_json::Value = serde_json::from_slice(&fs::read(texts.join("texts.json"))?)?;
    let row = folder.targets.len() * WIDTH as usize * size_of::<f32>();
    index
        .as_array()
        .ok_or("texts.json is not a list")?
        .iter()
        .take(most)
        .map(|text| {
            let name = text["name"].as_str().ok_or("A text has no name")?;
            let prompt = text["prompt"]
                .as_u64()
                .ok_or("A text has no prompt length")? as usize;
            let tokens = fs::read(texts.join(format!("{name}.u32")))?;
            let tokens = tokens
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&token| u32::from_le_bytes(token))
                .collect();
            let mut file = File::open(captures.join(name).join("captures.f32"))?;
            let bytes = file.metadata()?.len() as usize;
            if bytes == 0 || !bytes.is_multiple_of(row) {
                return Err(format!("{name}: the captures are not whole rows").into());
            }
            let view = device.buffer(bytes)?.whole();
            // SAFETY: no command uses the new buffer yet.
            file.read_exact(unsafe { view.bytes_mut() })?;
            Ok(Text {
                name: name.into(),
                prompt,
                tokens,
                captures: view,
                rows: bytes / row,
            })
        })
        .collect()
}

/// Feeds the rows of the target up to `known`, as a prompt does.
fn fill(target: &Target, draft: &mut Draft, text: &Text, known: usize) -> io::Result<()> {
    let rows: Vec<_> = (known.saturating_sub(WINDOW) as u32..known as u32).collect();
    for rows in rows.chunks(MOST_ROWS) {
        let known = *rows.last().expect("a chunk has rows") as usize + 1;
        // SAFETY: each command ends before the next request.
        unsafe {
            draft.prepare(&Request {
                token: 0,
                known,
                rows,
                temperature: 1.0,
                cut: 1.0,
            })?
        };
        let mut command = target.device.command()?;
        draft.encode_window(&mut command, &text.captures, rows.len());
        command.commit().wait()?;
    }
    Ok(())
}

fn guess(
    target: &Target,
    draft: &mut Draft,
    text: &Text,
    start: usize,
    joined: usize,
) -> io::Result<(Guesses, Times)> {
    let known = start - 1;
    let rows: Vec<_> = ((known - joined) as u32..known as u32).collect();
    let request = Request {
        token: text.tokens[known],
        known,
        rows: &rows,
        temperature: TEMPERATURE,
        cut: CUT,
    };
    // SAFETY: every earlier command has ended.
    unsafe { draft.prepare(&request)? };
    let mut command = target.device.command()?;
    draft.encode(
        &mut command,
        &text.captures,
        joined,
        Vocabulary::of(&text.tokens[..start]),
    );
    let times = command.commit().wait()?;
    // SAFETY: the command has ended.
    Ok((unsafe { draft.guesses()? }, times))
}

fn record(
    target: &Target,
    folder: &Folder,
    texts: &[Text],
    output: &Path,
    tuning: Tuning,
) -> Outcome<()> {
    fs::create_dir(output)?;
    let mut names = BufWriter::new(File::create(output.join("sequences.txt"))?);
    let mut lines = BufWriter::new(File::create(output.join("draft-top20.tsv"))?);
    let mut draft = Draft::load(
        &target.device,
        folder,
        &target.embedding,
        &target.head,
        tuning,
    )?;
    let (mut table_error, mut odds_error) = (0.0_f32, 0.0_f32);
    for (index, text) in texts.iter().enumerate() {
        let tokens = &text.tokens;
        writeln!(
            names,
            "{}",
            tokens
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        )?;
        // Every guess has a token of the text to be compared with.
        let last = (text.rows + 1).min((tokens.len() + 1).saturating_sub(BLOCK));
        fill(target, &mut draft, text, text.prompt)?;
        for start in text.prompt + 1..=last {
            let (guesses, _) = guess(
                target,
                &mut draft,
                text,
                start,
                usize::from(start > text.prompt + 1),
            )?;
            for level in 0..LEVELS {
                let token = tokens[start - 1 + level];
                // SAFETY: no command runs.
                let scores = unsafe { draft.scores_after(&guesses, level, token)? };
                let place = if level == 0 {
                    Some(0)
                } else {
                    guesses.ids[level - 1].iter().position(|&id| id == token)
                };
                if let Some(place) = place {
                    let at = (level * CANDIDATES + place) * CANDIDATES;
                    table_error = largest(table_error, &scores, &guesses.table[at..][..CANDIDATES]);
                    odds_error = largest(
                        odds_error,
                        &odds(&scores),
                        &guesses.odds[at..][..CANDIDATES],
                    );
                }
                let mut order: [usize; CANDIDATES] = std::array::from_fn(|place| place);
                order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                write!(lines, "{index}\t{start}\t{}", level + 1)?;
                for place in order {
                    write!(lines, "\t{}:{}", guesses.ids[level][place], scores[place])?;
                }
                writeln!(lines)?;
            }
        }
        println!(
            "{}: {} starts",
            text.name,
            (last + 1).saturating_sub(text.prompt + 1)
        );
    }
    println!("largest difference between the device and the host: scores {table_error}, odds {odds_error}");
    Ok(())
}

fn largest(so_far: f32, a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .fold(so_far, |most, (a, b)| most.max((a - b).abs()))
}

/// `benchmarks/drafts.py`, `odds`, in the order of the scores.
fn odds(scores: &[f32; CANDIDATES]) -> [f32; CANDIDATES] {
    let best = scores.iter().copied().fold(f32::MIN, f32::max);
    let weights = scores.map(|score| ((score - best) / TEMPERATURE).exp());
    let total: f32 = weights.iter().sum();
    let kept: [f32; CANDIDATES] = std::array::from_fn(|place| {
        let ahead: f32 = (0..CANDIDATES)
            .filter(|&other| {
                scores[other] > scores[place] || (scores[other] == scores[place] && other < place)
            })
            .map(|other| weights[other])
            .sum();
        if ahead <= CUT * total {
            weights[place]
        } else {
            0.0
        }
    });
    let total: f32 = kept.iter().sum();
    kept.map(|weight| weight / total)
}

/// The choices of the kernels that `time` compares with the default.
fn choices() -> Vec<(&'static str, Tuning)> {
    let plain = Tuning::default();
    let exact = Tuning {
        window: Window::Fp32,
        ..plain
    };
    vec![
        ("again", plain),
        // The exact window, and with it the first default of issue #89.
        ("exact", exact),
        (
            "exact-larger-groups",
            Tuning {
                pieces: 4,
                row_tiles: 2,
                ..exact
            },
        ),
        (
            "exact-fp16",
            Tuning {
                window: Window::Fp16,
                ..exact
            },
        ),
        ("parts-2", Tuning { parts: 2, ..plain }),
        ("parts-4", Tuning { parts: 4, ..plain }),
        (
            "int8",
            Tuning {
                window: Window::Int8,
                ..plain
            },
        ),
        ("pieces-4", Tuning { pieces: 4, ..plain }),
        (
            "two-tiles",
            Tuning {
                row_tiles: 2,
                ..plain
            },
        ),
        (
            "one-number",
            Tuning {
                remainder: false,
                ..plain
            },
        ),
        (
            "head-high-bits",
            Tuning {
                low_bits: false,
                ..plain
            },
        ),
        (
            "head-8",
            Tuning {
                head_pieces: 8,
                ..plain
            },
        ),
        (
            "step-64",
            Tuning {
                step_columns: 64,
                ..plain
            },
        ),
        (
            "gate-pieces-2",
            Tuning {
                gate_pieces: 2,
                ..plain
            },
        ),
    ]
}

fn time(target: &Target, folder: &Folder, text: &Text) -> Outcome<()> {
    let plain = Tuning::default();
    let sizes = Sizes::new(folder, plain.window);
    println!("# {sizes:?}, {} bytes in all", sizes.total());
    let (allocated, held) = (target.device.allocated(), footprint()?);
    let clock = Instant::now();
    let mut first = Draft::load(
        &target.device,
        folder,
        &target.embedding,
        &target.head,
        plain,
    )?;
    println!(
        "# load {:.2} s, device {} bytes, footprint {} bytes",
        clock.elapsed().as_secs_f64(),
        target.device.allocated() - allocated,
        footprint()? as i64 - held as i64
    );

    let start = text.rows + 1;
    fill(target, &mut first, text, start - 1)?;
    guess(target, &mut first, text, start, JOINED)?;
    println!(
        "# footprint after the first run {} bytes",
        footprint()? as i64 - held as i64
    );
    let mut arms = vec![("default", first)];
    for (name, tuning) in choices() {
        let mut draft = Draft::load(
            &target.device,
            folder,
            &target.embedding,
            &target.head,
            tuning,
        )?;
        fill(target, &mut draft, text, start - 1)?;
        arms.push((name, draft));
    }
    println!("arm\tgpu_ms\tleast\twall_ms\tsame_candidates");
    let mut found = vec![Vec::new(); arms.len()];
    // Each round turns the order, so no arm always follows the same one.
    for round in 0..REPEATS {
        for place in 0..arms.len() {
            let arm = (place + round) % arms.len();
            let clock = Instant::now();
            let (_, times) = guess(target, &mut arms[arm].1, text, start, JOINED)?;
            found[arm].push((gpu(times), clock.elapsed().as_secs_f64() * 1000.0));
        }
    }
    // The rows of guesses with the candidates of the default, over the last starts.
    let first_start = start.saturating_sub(COMPARED).max(text.prompt + 1);
    let mut guessed = Vec::new();
    for (_, draft) in &mut arms {
        fill(target, draft, text, first_start - 1)?;
        let rows = (first_start..=start)
            .map(|start| {
                let (guesses, _) =
                    guess(target, draft, text, start, usize::from(start > first_start))?;
                Ok(guesses.ids.map(|mut ids| {
                    ids.sort_unstable();
                    ids
                }))
            })
            .collect::<io::Result<Vec<_>>>()?;
        guessed.push(rows.concat());
    }
    for (((name, _), found), own) in arms.iter().zip(&found).zip(&guessed) {
        let same = own
            .iter()
            .zip(&guessed[0])
            .filter(|(own, default)| own == default)
            .count();
        let (gpu, wall): (Vec<_>, Vec<_>) = found.iter().copied().unzip();
        println!(
            "{name}\t{:.3}\t{:.3}\t{:.3}\t{same} of {}",
            median(&gpu),
            gpu.iter().copied().fold(f64::MAX, f64::min),
            median(&wall),
            own.len()
        );
    }
    let draft = &mut arms[0].1;

    println!("\nvocabulary\tlisted\tnew\tjoined\tgpu_ms\tdispatches\tsteps");
    for (range, listed, new) in SPANS {
        fill_list(draft, listed, new);
        let span = Span {
            range,
            tiles: listed / TILE,
        };
        for joined in [1, JOINED, BLOCK, 2 * BLOCK] {
            guess(target, draft, text, start, joined)?;
            let plan = draft.dispatches(&text.captures, joined, span);
            let time = repeat(&target.device, |command| {
                draft.encode(command, &text.captures, joined, span)
            })?;
            println!(
                "{range:?}\t{listed}\t{new}\t{joined}\t{time:.3}\t{}\t{}",
                plan.iter().map(Vec::len).sum::<usize>(),
                plan.len()
            );
        }
    }
    fill_list(draft, 0, 0);

    println!("\narm\tdispatch\tcount\tgpu_ms_alone");
    for (name, draft) in &mut arms {
        alone(target, name, draft, text, start)?;
    }
    Ok(())
}

/// The time of each dispatch of a run in a command of its own.
fn alone(target: &Target, arm: &str, draft: &mut Draft, text: &Text, start: usize) -> Outcome<()> {
    guess(target, draft, text, start, JOINED)?;
    let plan = draft.dispatches(&text.captures, JOINED, Vocabulary::Narrow);
    // A dispatch alone reads what the last whole run left, so a kernel whose work
    // depends on its rows does the same work.
    let mut alone: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    for dispatch in plan.iter().flatten() {
        let time = repeat(&target.device, |command| {
            Dispatch::encode(dispatch, command)
        })?;
        let entry = alone.entry(dispatch.name).or_default();
        *entry = (entry.0 + 1, entry.1 + time);
    }
    for (name, (count, time)) in &alone {
        println!("{arm}\t{name}\t{count}\t{time:.3}");
    }
    println!(
        "{arm}\tall\t{}\t{:.3}",
        alone.values().map(|own| own.0).sum::<usize>(),
        alone.values().map(|own| own.1).sum::<f64>()
    );
    Ok(())
}

/// Lists `listed` tokens, of which every later run copies the rows of `new`.
fn fill_list(draft: &mut Draft, listed: usize, new: usize) {
    let ids =
        |rows: std::ops::Range<usize>| rows.map(|row| Vocabulary::Listed.limit() + 50 * row as u32);
    draft.list().start(&[]);
    draft.list().offer(ids(0..listed - new));
    // SAFETY: every earlier command has ended.
    unsafe { draft.prepare_list() };
    draft.list().offer(ids(listed - new..listed));
    // SAFETY: as above. The rows before keep what an earlier choice left, which
    // takes the same time.
    unsafe { draft.prepare_list() };
}

fn repeat(
    device: &Device,
    encode: impl Fn(&mut lwie_qwen4_metal::metal::Command),
) -> io::Result<f64> {
    let times = (0..REPEATS)
        .map(|_| {
            let mut command = device.command()?;
            encode(&mut command);
            command.commit().wait().map(gpu)
        })
        .collect::<io::Result<Vec<_>>>()?;
    Ok(median(&times))
}

fn gpu(times: Times) -> f64 {
    (times.end - times.start) * 1000.0
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
