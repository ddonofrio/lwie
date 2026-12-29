//! Scores the draft's first candidates with cheaper forms of the model's own block.
//!
//!     cargo run --release --example second_opinion -- MODEL TEXTS CANDIDATES FORMS OUT
//!
//! MODEL is the first model file. TEXTS holds `texts.json` and a `NAME.u32` of token
//! IDs for each text, and CANDIDATES what `benchmarks/draft_lattices.py` wrote for
//! them. FORMS is a JSON list. A form has a `name` and any of these fields:
//!
//! - `experts`: routed experts of a row, 8 by default.
//! - `present`: only this many experts are in memory, the most used ones on the
//!   texts of other prompts. `absent` says what a row does without one: `drop` it,
//!   `hold` its share empty, or `next`, which takes the next best ones.
//! - `coarse`: true reads the routed experts as Q4_K.
//! - `window`: a row sees the last positions, this many with its own.
//! - `thin`: a row sees only rows that ended a cycle of the loop. `prompt` adds the
//!   rows of the prompt.
//!
//! OUT keeps `NAME.streams.f32` of the trunk, so a second run with other forms does
//! not run the trunk again. `FORM/NAME.scores.f32` has the 16 scores of each start,
//! and `FORM/NAME.experts.u32` the experts of each row of the text,
//! with 4294967295 where it runs none.

use lwie_qwen4_metal::reference::{Config, Form, KeyValues, Reference};
use lwie_qwen4_metal::speculation::{CANDIDATES, LEVELS};
use lwie_qwen4_metal::{gguf, qwen4};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::{error::Error, fs, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The share of cycles that give at least 1, 2, ... tokens. They average 2.8, as
/// the cycles of the loop do in the paired run of issue #90.
const CYCLES: [f64; 7] = [1.0, 0.74, 0.46, 0.29, 0.17, 0.09, 0.05];
const EXPERTS: usize = 256;

struct Text {
    name: String,
    prompt: usize,
    tokens: Vec<u32>,
    /// The tokens known at the first start.
    first: usize,
    candidates: Vec<u32>,
    streams: Vec<f32>,
}

fn words(path: &Path) -> Result<Vec<u32>> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| u32::from_le_bytes(word))
        .collect())
}

fn write(path: &Path, words: impl Iterator<Item = u32>) -> Result<()> {
    Ok(fs::write(
        path,
        words.flat_map(u32::to_le_bytes).collect::<Vec<_>>(),
    )?)
}

fn json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path).map_err(
        |error| format!("{}: {error}", path.display()),
    )?)?)
}

/// The prompt that a text answers. The sampled and the greedy text of a prompt
/// differ in the first letter.
fn asked(name: &str) -> &str {
    name.split_once('-').map_or(name, |(_, prompt)| prompt)
}

/// A number in 0..1 that depends only on its inputs.
fn drawn(seed: u64, step: u64) -> f64 {
    let mut mixed = (seed << 32 | step).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed = (mixed ^ mixed >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ mixed >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    (mixed ^ mixed >> 31) as f64 / 2f64.powi(64)
}

/// The rows that ended a cycle, for a loop whose last cycle ended at `row`.
fn cycle_ends(row: usize, prompt: usize) -> Vec<usize> {
    let (mut ends, mut at) = (vec![row], row);
    for step in 0.. {
        let draw = drawn(row as u64, step);
        let tokens = CYCLES.iter().filter(|&&share| draw < share).count();
        match at.checked_sub(tokens).filter(|&at| at >= prompt) {
            Some(end) => at = end,
            None => break,
        }
        ends.push(at);
    }
    ends.reverse();
    ends
}

/// The positions that a row sees under a form.
fn seen(form: &Value, row: usize, prompt: usize) -> Vec<usize> {
    let mut seen: Vec<_> = if form["thin"] == true && row >= prompt {
        let before = if form["prompt"] == true { prompt } else { 0 };
        (0..before).chain(cycle_ends(row, prompt)).collect()
    } else {
        (0..=row).collect()
    };
    if let Some(window) = form["window"].as_u64() {
        seen.retain(|position| position + window as usize > row);
    }
    seen
}

/// The `count` experts that rows of other prompts use most.
fn most_used(texts: &[Text], routes: &[Vec<u32>], text: &Text, count: usize) -> Vec<bool> {
    let mut uses = vec![0usize; EXPERTS];
    for (_, routes) in texts
        .iter()
        .zip(routes)
        .filter(|(other, _)| asked(&other.name) != asked(&text.name))
    {
        routes.iter().for_each(|&expert| uses[expert as usize] += 1);
    }
    let mut order: Vec<_> = (0..EXPERTS).collect();
    order.sort_by_key(|&expert| std::cmp::Reverse(uses[expert]));
    let mut present = vec![false; EXPERTS];
    order[..count.min(EXPERTS)]
        .iter()
        .for_each(|&expert| present[expert] = true);
    present
}

fn load(reference: &Reference, texts: &Path, candidates: &Path, out: &Path) -> Result<Vec<Text>> {
    let starts = json(&candidates.join("lattices.json"))?;
    json(&texts.join("texts.json"))?
        .as_array()
        .ok_or("texts.json holds no list")?
        .iter()
        .map(|entry| {
            let name = entry["name"]
                .as_str()
                .ok_or("a text has no name")?
                .to_owned();
            let known = starts["texts"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|text| text["name"] == entry["name"]);
            let first = known
                .and_then(|text| text["starts"][0].as_u64())
                .ok_or_else(|| format!("{name} has no candidates"))?;
            let tokens = words(&texts.join(format!("{name}.u32")))?;
            let path = out.join(format!("{name}.streams.f32"));
            let begin = Instant::now();
            let streams = if path.exists() {
                words(&path)?.into_iter().map(f32::from_bits).collect()
            } else {
                let streams = reference.run(&tokens, KeyValues::Int8, &[])?.residual;
                write(&path, streams.iter().map(|value| value.to_bits()))?;
                streams
            };
            eprintln!(
                "{name}: {} tokens, {:.0} s",
                tokens.len(),
                begin.elapsed().as_secs_f64()
            );
            let runs = words(&candidates.join(format!("{name}.ids.u32")))?;
            Ok(Text {
                prompt: entry["prompt"].as_u64().ok_or("a text has no prompt")? as usize,
                first: first as usize,
                candidates: runs
                    .as_chunks::<{ LEVELS * CANDIDATES }>()
                    .0
                    .iter()
                    .flat_map(|run| &run[..CANDIDATES])
                    .copied()
                    .collect(),
                name,
                tokens,
                streams,
            })
        })
        .collect()
}

fn main() -> Result<()> {
    let arguments: Vec<_> = std::env::args().skip(1).map(PathBuf::from).collect();
    let [model, texts, candidates, forms, out] = &arguments[..] else {
        return Err("Pass MODEL TEXTS CANDIDATES FORMS OUT".into());
    };
    let forms = json(forms)?;
    let forms = forms.as_array().ok_or("FORMS holds no list")?;
    fs::create_dir_all(out)?;
    let directory = gguf::open(model)?;
    let layout = qwen4::bind(&directory)?;
    let files: Vec<_> = directory.parts.iter().map(|part| &part.path).collect();
    let reference = Reference::new(
        Config::supported(&directory)?,
        layout.trunk,
        layout.prediction,
        &files,
    )?;
    let width = reference.config().width;

    let texts = load(&reference, texts, candidates, out)?;
    let whole: Vec<_> = texts
        .iter()
        .map(|text| {
            Ok(reference
                .opinion(
                    &text.tokens,
                    &text.streams,
                    KeyValues::Int8,
                    &Form::default(),
                    |row| (0..=row).collect(),
                )?
                .experts)
        })
        .collect::<Result<_>>()?;
    for form in forms {
        let name = form["name"].as_str().ok_or("a form has no name")?;
        let folder = out.join(name);
        fs::create_dir(&folder).map_err(|error| format!("{}: {error}", folder.display()))?;
        let begin = Instant::now();
        for text in &texts {
            let runs = Form {
                experts: form["experts"].as_u64().map(|count| count as usize),
                present: form["present"]
                    .as_u64()
                    .map(|count| most_used(&texts, &whole, text, count as usize)),
                refill: form["absent"] == "next",
                hold: form["absent"] == "hold",
                coarse: form["coarse"] == true,
            };
            let rows =
                reference.opinion(&text.tokens, &text.streams, KeyValues::Int8, &runs, |row| {
                    seen(form, row, text.prompt)
                })?;
            let mut scores = Vec::with_capacity(text.candidates.len());
            for (start, tokens) in text
                .candidates
                .as_chunks::<CANDIDATES>()
                .0
                .iter()
                .enumerate()
            {
                let row = text.first + start - 1;
                scores
                    .extend(reference.token_scores(&rows.hidden[row * width..][..width], tokens)?);
            }
            write(
                &folder.join(format!("{}.scores.f32", text.name)),
                scores.into_iter().map(f32::to_bits),
            )?;
            write(
                &folder.join(format!("{}.experts.u32", text.name)),
                rows.experts.iter().copied(),
            )?;
        }
        eprintln!("{name}: {:.1} s", begin.elapsed().as_secs_f64());
    }
    Ok(())
}
