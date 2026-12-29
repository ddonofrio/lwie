//! Runs the scalar reference on the CPU over token sequences and records the result.
//!
//!     cargo run --release --example reference -- <first model file> <sequences.txt> <new folder> [options]
//!
//! `sequences.txt` holds one sequence of token IDs for each line. Options:
//! `--key-values f32|int8|int8-bf16` (f32); `--shortest N`, the shortest prefix
//! whose logits are recorded and from which a draft begins (1); `--draft DEPTH`,
//! the steps of the prediction block from each prefix (0); `--record all|compact`
//! (all), where `compact` leaves out the largest files; `--leave-out RULE`, which runs
//! only some of the eight experts of a row: `under:0.05` leaves out those of a smaller
//! weight, `best:6` keeps that many and `share:0.95` the fewest that hold the share,
//! `--scaled yes`, which scales the weights that stay to one, and `--blocks 3,17`, the
//! blocks that leave experts out (all).

use lwie_qwen4_metal::reference::{
    record::{Options, Recorder},
    Config, KeyValues, Reference, Rule, Weakest, DRAFT_BLOCKS,
};
use lwie_qwen4_metal::{gguf, qwen4};
use std::{error::Error, fs, path::Path, time::Instant};

const USAGE: &str = "Pass the first file of the model, a file of sequences and a new folder";

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let (Some(model), Some(sequences), Some(folder)) =
        (arguments.next(), arguments.next(), arguments.next())
    else {
        return Err(USAGE.into());
    };
    let mut options = Options {
        key_values: KeyValues::F32,
        shortest: 1,
        captures: DRAFT_BLOCKS.to_vec(),
        draft: 0,
        compact: false,
    };
    let mut weakest: Option<Weakest> = None;
    while let Some(option) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| format!("{option} needs a value"))?;
        match (option.as_str(), value.as_str()) {
            ("--key-values", "f32") => options.key_values = KeyValues::F32,
            ("--key-values", "int8") => options.key_values = KeyValues::Int8,
            ("--key-values", "int8-bf16") => options.key_values = KeyValues::Int8Bf16,
            ("--shortest", value) => options.shortest = value.parse()?,
            ("--draft", value) => options.draft = value.parse()?,
            ("--record", "all") => options.compact = false,
            ("--record", "compact") => options.compact = true,
            ("--leave-out", value) => {
                let rule = match value.split_once(':') {
                    Some(("under", limit)) => Rule::Under(limit.parse()?),
                    Some(("best", count)) => Rule::Best(count.parse()?),
                    Some(("share", share)) => Rule::Share(share.parse()?),
                    _ => return Err(format!("Unknown rule {value}").into()),
                };
                weakest = Some(Weakest {
                    rule,
                    scaled: false,
                    blocks: None,
                });
            }
            ("--scaled", "yes") => {
                weakest
                    .as_mut()
                    .ok_or("--scaled goes after --leave-out")?
                    .scaled = true
            }
            ("--blocks", value) => {
                let blocks = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
                weakest
                    .as_mut()
                    .ok_or("--blocks goes after --leave-out")?
                    .blocks = Some(blocks);
            }
            _ => return Err(format!("Unknown option {option} {value}").into()),
        }
    }
    let sequences = fs::read_to_string(sequences)?
        .lines()
        .map(|line| line.split_whitespace().map(str::parse).collect())
        .collect::<Result<Vec<Vec<u32>>, _>>()?;

    let directory = gguf::open(Path::new(&model))?;
    let layout = qwen4::bind(&directory)?;
    let files: Vec<_> = directory.parts.iter().map(|part| &part.path).collect();
    let mut reference = Reference::new(
        Config::supported(&directory)?,
        layout.trunk,
        layout.prediction,
        &files,
    )?;
    reference.leave_out(weakest);
    let mut recorder = Recorder::create(Path::new(&folder), &reference, options)?;
    for (index, tokens) in sequences.iter().enumerate() {
        let start = Instant::now();
        recorder.add(tokens)?;
        eprintln!(
            "Sequence {index}: {} tokens in {:.1} s",
            tokens.len(),
            start.elapsed().as_secs_f64()
        );
    }
    recorder.finish()?;
    Ok(())
}
