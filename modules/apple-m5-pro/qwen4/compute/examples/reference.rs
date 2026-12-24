//! Runs the scalar reference on the CPU over token sequences and records the result.
//!
//!     cargo run --release --example reference -- <first model file> <sequences.txt> <new folder> [options]
//!
//! `sequences.txt` holds one sequence of token IDs for each line. Options:
//! `--key-values f32|int8` (f32) and `--shortest N`, the shortest prefix whose
//! logits are recorded (1).

use lwie_qwen4_metal::reference::{record::Recorder, Config, KeyValues, Reference, DRAFT_BLOCKS};
use lwie_qwen4_metal::{gguf, qwen4};
use std::{error::Error, fs, path::Path, time::Instant};

const USAGE: &str = "Pass the first file of the model, a file of sequences and a new folder";

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    let (Some(model), Some(sequences), Some(folder)) = (arguments.next(), arguments.next(), arguments.next()) else {
        return Err(USAGE.into());
    };
    let (mut key_values, mut shortest) = (KeyValues::F32, 1);
    while let Some(option) = arguments.next() {
        let value = arguments.next().ok_or_else(|| format!("{option} needs a value"))?;
        match (option.as_str(), value.as_str()) {
            ("--key-values", "f32") => key_values = KeyValues::F32,
            ("--key-values", "int8") => key_values = KeyValues::Int8,
            ("--shortest", value) => shortest = value.parse()?,
            _ => return Err(format!("Unknown option {option} {value}").into()),
        }
    }
    let sequences = fs::read_to_string(sequences)?.lines()
        .map(|line| line.split_whitespace().map(str::parse).collect())
        .collect::<Result<Vec<Vec<u32>>, _>>()?;

    let directory = gguf::open(Path::new(&model))?;
    let layout = qwen4::bind(&directory)?;
    let files: Vec<_> = directory.parts.iter().map(|part| &part.path).collect();
    let reference = Reference::new(Config::supported(&directory)?, layout.trunk, &files)?;
    let mut recorder = Recorder::create(Path::new(&folder), &reference, key_values, shortest, &DRAFT_BLOCKS)?;
    for (index, tokens) in sequences.iter().enumerate() {
        let start = Instant::now();
        recorder.add(tokens)?;
        eprintln!("Sequence {index}: {} tokens in {:.1} s", tokens.len(), start.elapsed().as_secs_f64());
    }
    recorder.finish()?;
    Ok(())
}
