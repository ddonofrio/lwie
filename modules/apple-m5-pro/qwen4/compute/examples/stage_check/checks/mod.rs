mod attention;
mod dense_product;
mod embedding;
mod expert_step;
mod experts;
mod ngram;
mod output;
mod recurrent;
mod recurrent_rows;
mod stream_mix;

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::dense::{Layout, Weights};
use lwie_qwen4_metal::expert_step::{Guesses, Mechanism};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::{self, Directory};
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::qwen4::{self, ModelLayout};
use lwie_qwen4_metal::reference::{Config, KeyValues, Reference, Stage};
use std::{error::Error, fs, io, path::Path};

/// What a check can use. The reference gives scalar results that no stage shows.
pub struct Setup<'a> {
    pub device: &'a Device,
    pub directory: &'a Directory,
    pub model: &'a ModelLayout<'a>,
    pub weights: &'a Weights,
    pub files: &'a ModelFiles,
    pub reference: &'a Reference<'a>,
}

pub trait Check {
    /// Sees every stage of the pass, in order. Runs the kernel on the input of
    /// its own stages, and adds the comparison to the report.
    fn stage(&mut self, setup: &Setup<'_>, stage: Stage<'_>, report: &mut Report)
        -> io::Result<()>;
}

type Build = fn(&Setup<'_>) -> io::Result<Box<dyn Check>>;

/// A check whose name ends in `-zeros` runs a kernel that writes zeros, and has to fail.
const CHECKS: &[(&str, Build)] = &[
    ("attention", |setup| {
        attention::check(setup, attention::Kind::Registers)
    }),
    ("attention-units", |setup| {
        attention::check(setup, attention::Kind::Units)
    }),
    ("attention-zeros", |setup| {
        attention::check(setup, attention::Kind::Zeros)
    }),
    // Values from the place of another token. This check has to fail.
    ("attention-late", |setup| {
        attention::check(setup, attention::Kind::Late)
    }),
    ("embedding", |setup| embedding::check(setup, false)),
    ("embedding-zeros", |setup| embedding::check(setup, true)),
    ("recurrent", |setup| recurrent::check(setup, false)),
    // Reads the products of the row before. This check has to fail.
    ("recurrent-late", |setup| recurrent::check(setup, true)),
    ("expert-store", experts::check),
    ("expert-step", |setup| {
        expert_step::check(setup, Mechanism::Spin, Guesses::Off)
    }),
    ("expert-guesses", |setup| {
        expert_step::check(setup, Mechanism::Spin, Guesses::Both)
    }),
    ("expert-host-step", |setup| {
        expert_step::check(setup, Mechanism::HostStep, Guesses::Off)
    }),
    ("ngram", ngram::check),
    ("dense", |setup| {
        dense_product::check(setup, dense_product::Kind::Best)
    }),
    ("dense-registers", |setup| {
        dense_product::check(setup, dense_product::Kind::Registers)
    }),
    ("dense-bf16", |setup| {
        dense_product::check(setup, dense_product::Kind::Stored)
    }),
    ("dense-matrix", |setup| {
        dense_product::check(setup, dense_product::Kind::Matrix)
    }),
    // Matrices in the order of the file. This check has to fail.
    ("dense-unprepared", |setup| {
        dense_product::check(setup, dense_product::Kind::Unprepared)
    }),
    ("mixes", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Best)
    }),
    ("mixes-registers", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Registers)
    }),
    ("mixes-matrix", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Matrix)
    }),
    ("mixes-each", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Each)
    }),
    ("mixes-given", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Given)
    }),
    ("mixes-before", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Before)
    }),
    // Kernels that expect normed streams. This check has to fail.
    ("mixes-unnormed", |setup| {
        stream_mix::check(setup, stream_mix::Kind::Unnormed)
    }),
    ("output", |setup| output::check(setup, output::Kind::Best)),
    ("output-registers", |setup| {
        output::check(setup, output::Kind::Registers)
    }),
    // Tokens with the low bits of others. This check has to fail.
    ("output-mixed", |setup| {
        output::check(setup, output::Kind::Mixed)
    }),
];

/// "What is the capital of France?" in the chat format of ../../../fixtures/prompts.json.
const PROMPT: [u32; 29] = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198,
    3710, 369, 279, 6511, 314, 9338, 30, 248046, 198, 248045, 74455, 198, 248068,
];

pub fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let names: Vec<_> = CHECKS.iter().map(|(name, _)| *name).collect();
    let usage = || {
        format!("Pass the first file of the model, a check and optionally a file of sequences. Checks: {}", names.join(", "))
    };
    let (path, name, file) = match arguments.as_slice() {
        [path, name] => (path, name, None),
        [path, name, file] => (path, name, Some(file)),
        _ => return Err(usage().into()),
    };
    let (_, build) = CHECKS
        .iter()
        .find(|(known, _)| known == name)
        .ok_or_else(usage)?;
    let sequences = match file {
        None => vec![PROMPT.to_vec()],
        Some(file) => fs::read_to_string(file)?
            .lines()
            .map(|line| line.split_whitespace().map(str::parse).collect())
            .collect::<Result<Vec<Vec<u32>>, _>>()?,
    };

    let directory = gguf::open(Path::new(path))?;
    let (model, own) = (qwen4::bind(&directory)?, qwen4::bind(&directory)?);
    let paths: Vec<_> = directory.parts.iter().map(|part| &part.path).collect();
    let reference = Reference::new(
        Config::supported(&directory)?,
        own.trunk,
        own.prediction,
        &paths,
    )?;
    let (device, files) = (Device::open()?, ModelFiles::open(&directory)?);
    let weights = Weights::load(&device, &files, &Layout::new(&model.trunk))?;
    let setup = Setup {
        device: &device,
        directory: &directory,
        model: &model,
        weights: &weights,
        files: &files,
        reference: &reference,
    };

    let mut check = build(&setup)?;
    let mut report = Report::default();
    for tokens in &sequences {
        reference.walk(tokens, KeyValues::Int8, |stage| {
            check.stage(&setup, stage, &mut report)
        })?;
    }
    print!("{report}");
    if report.passed() {
        Ok(())
    } else {
        Err(format!("{name} is outside its limits").into())
    }
}
