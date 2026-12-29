//! Runs the engine by plain steps, one token after another.
//!
//!     cargo run --release --example plain_step -- MODEL score SEQUENCES FOLDER --prompts 49,38,42,43 [--rows 1] [--against FOLDER] [--unrounded]
//!         [--passes REPLIES --choices CHOICES] [--bf16 ROWS] [--registers STAGE,STAGE]
//!     cargo run --release --example plain_step -- MODEL generate SEQUENCES COUNT [--seed N]
//!     cargo run --release --example plain_step -- MODEL prompt SEQUENCES [--tokens 1000,8000] [--arms best,wide] [--visits 2] [--after 1024] [--cold-rows]
//!     cargo run --release --example plain_step -- MODEL compare SEQUENCES [--tokens 4000] [--arms best-state_joined,best,steps] [--blocks]
//!     cargo run --release --example plain_step -- MODEL trace SEQUENCES [--tokens 3999] [--arms best-attention_tiles-pair_lists,best]
//!     cargo run --release --example plain_step -- MODEL prime SEQUENCES [--from 1000] [--steps 256] [--visits 2] [--cold]
//!     cargo run --release --example plain_step -- MODEL repeat SEQUENCES [--tokens 8192] [--visits 20]
//!     cargo run --release --example plain_step -- MODEL resume SEQUENCES [--tokens 9000] [--cuts 2048,2112,8000]
//!     cargo run --release --example plain_step -- MODEL time SEQUENCES [--line 0] [--other 2] [--from 850] [--steps 200] [--rounds 4]
//!     cargo run --release --example plain_step -- MODEL waits SEQUENCES [--line 0] [--from 850] [--steps 200]
//!
//!     cargo run --release --example plain_step -- MODEL handoffs SEQUENCES [--line 0] [--from 850] [--steps 100] [--rounds 4] [--pause 60] [--squeeze 0]
//!
//! `--slots N` holds fewer experts than the plan has room for.
//!
//! MODEL is the first file of the model, and SEQUENCES has a line of token IDs for
//! each text. With `--unrounded` the outputs of the experts stay f32 and not BF16.
//! `score` writes a new folder that `benchmarks/fidelity.py` reads, and compares its
//! rows with the ones that the example `reference` wrote. With `--rows` it reads the
//! text in chains of that many tokens, and with `--passes` in the passes that a
//! generation recorded. `--bf16` sets the rows of a pass from which on the dense
//! products read BF16, and a number above 16 keeps f32. `generate` continues each line,
//! with the best token or with the launch's sampler and a seed. `score --chunks` reads
//! the texts by the prompt pass, with `--arm +sort` for one of its arms, and
//! `score --after-prompt` reads each prompt by it and the rest in passes of `--rows`.
//! `prompt` times that pass and the first token after it. With `--cold-rows` each visit
//! reads its n-gram rows from the SSD, as the first one of a text does. `prime` times
//! the steps after it for several numbers of tokens whose experts enter the store.
//! With `--cold` it reads the first text once, for one arm in the store of a new process.
//! `compare` shows how far the recurrent state of each arm is from that of the first,
//! and `trace` how far the rows after each block are. `repeat` checks that the pass
//! gives the same bits each time, and `resume` that a prompt read from a copy inside it
//! does. `time`, `waits` and `handoffs` print a table. `../../DEVELOPMENT.md` explains
//! its columns.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod handoffs;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod prompt;
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
mod replay;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod score;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod time;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    run::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The engine needs a Mac with Apple silicon".into())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod run {
    use super::{handoffs, prompt, score, time};
    use lwie_qwen4_metal::dense::Layout;
    use lwie_qwen4_metal::engine::{Engine, Rounded, Settings, Stage};
    use lwie_qwen4_metal::memory::{Limits, Parts, Plan};
    use lwie_qwen4_metal::metal::footprint;
    use lwie_qwen4_metal::model::Model;
    use lwie_qwen4_metal::output::sampler::{draw, Settings as Sampler, Uniforms};
    use lwie_qwen4_metal::qwen4::LAYERS;
    use lwie_qwen4_metal::{gguf, qwen4};
    use std::{error::Error, fs, path::Path, time::Instant};

    /// Tokens that the first store leaves room for without `--context`. It shrinks
    /// for a longer text.
    const CONTEXT: usize = 4096;

    /// What follows an option, if it is there.
    pub fn option<'a>(arguments: &'a [String], name: &str) -> Result<Option<&'a str>, String> {
        let Some(at) = arguments.iter().position(|argument| argument == name) else {
            return Ok(None);
        };
        arguments
            .get(at + 1)
            .map(|value| Some(value.as_str()))
            .ok_or_else(|| format!("{name} needs a value"))
    }

    pub fn number(
        arguments: &[String],
        name: &str,
        default: usize,
    ) -> Result<usize, Box<dyn Error>> {
        Ok(option(arguments, name)?.map_or(Ok(default), str::parse)?)
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let arguments: Vec<_> = std::env::args().skip(1).collect();
        let [path, mode, sequences, rest @ ..] = arguments.as_slice() else {
            return Err("Pass the first file of the model, `score`, `generate`, `prompt`, `compare`, `trace`, `prime`, `repeat`, `resume`, `time`, `waits` or `handoffs`, and a file of sequences".into());
        };
        let texts = fs::read_to_string(sequences)?
            .lines()
            .map(|line| line.split_whitespace().map(str::parse).collect())
            .collect::<Result<Vec<Vec<u32>>, _>>()?;
        if texts.is_empty() || texts.iter().any(Vec::is_empty) {
            return Err("Every sequence needs a token".into());
        }

        let start = Instant::now();
        let directory = gguf::open(Path::new(path))?;
        let dense = Layout::new(&qwen4::bind(&directory)?.trunk).total();
        let most_slots =
            option(rest, "--slots")?.map_or(Ok(Limits::default().most_slots), str::parse)?;
        let plan = Plan::new(
            Limits {
                most_slots,
                ..Limits::default()
            },
            Parts::planned(dense),
        )?;
        let context = number(rest, "--context", CONTEXT)? as u64;
        let rounded_from = option(rest, "--bf16")?
            .map(str::parse::<usize>)
            .transpose()?;
        let register_stages = option(rest, "--registers")?.map_or(Ok(Vec::new()), Stage::list)?;
        let mut settings = Settings {
            register_stages,
            ..Settings::default()
        };
        settings.experts.form.rounded = !rest.iter().any(|argument| argument == "--unrounded");
        if mode == "trace" {
            settings.captures = (0..LAYERS - 1).collect();
        }
        if mode == "waits" {
            settings.experts.scratches = 2 * LAYERS;
        }
        let mut engine = Engine::load(Model::load(directory, plan)?, context, settings)?;
        engine.form.rounded = rounded_from.map_or(Rounded::FASTEST, Rounded::from);
        eprintln!(
            "Loaded in {:.1} s: {} expert slots, {:?}{}",
            start.elapsed().as_secs_f64(),
            engine.slots(),
            engine.experts().mechanism(),
            engine
                .experts()
                .reason()
                .map_or(String::new(), |reason| format!(" ({reason})")),
        );
        match mode.as_str() {
            "score" => score::run(&mut engine, &texts, rest)?,
            "generate" => generate(&mut engine, &texts, rest)?,
            "prompt" => prompt::run(&mut engine, &texts, rest)?,
            "compare" => prompt::compare(&mut engine, &texts, rest)?,
            "trace" => prompt::trace(&mut engine, &texts, rest)?,
            "prime" => prompt::prime(&mut engine, &texts, rest)?,
            "repeat" => prompt::repeat(&mut engine, &texts, rest)?,
            "resume" => prompt::resume(&mut engine, &texts, rest)?,
            "time" => time::run(&mut engine, &texts, rest)?,
            "handoffs" => handoffs::run(&mut engine, &texts, rest)?,
            "waits" => time::waits(&mut engine, &texts, rest)?,
            _ => return Err(format!("Unknown mode {mode}").into()),
        }
        eprintln!("Footprint {} bytes. {:?}", footprint()?, engine.counters());
        Ok(())
    }

    fn generate(
        engine: &mut Engine,
        texts: &[Vec<u32>],
        arguments: &[String],
    ) -> Result<(), Box<dyn Error>> {
        let count: usize = arguments
            .first()
            .ok_or("Pass how many tokens to generate")?
            .parse()?;
        let seed = option(arguments, "--seed")?
            .map(str::parse::<u64>)
            .transpose()?;
        let uniforms = seed.map(Uniforms::new);
        for text in texts {
            let mut session = engine.session()?;
            let mut best = Vec::new();
            for &token in text {
                best = engine.step(&mut session, token)?.best;
            }
            let (start, mut generated) = (Instant::now(), Vec::new());
            while generated.len() < count {
                let token = match &uniforms {
                    None => best[0].id,
                    Some(uniforms) => draw(
                        &Sampler::LAUNCH.odds(&best)?,
                        uniforms.at(session.tokens(), 0),
                    ),
                };
                generated.push(token);
                if generated.len() < count {
                    best = engine.step(&mut session, token)?.best;
                }
            }
            let steps = generated.len().saturating_sub(1);
            eprintln!(
                "{steps} steps, {:.1} tokens/s",
                steps as f64 / start.elapsed().as_secs_f64()
            );
            println!(
                "{}",
                generated
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        Ok(())
    }
}
