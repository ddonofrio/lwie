//! Checks the expert store on recorded routes, and times it on the real model.
//!
//!     cargo run --release --example expert_store -- replay <record folder>... [options]
//!     cargo run --release --example expert_store -- uses <new file> <first model file> <record folder>... [options]
//!     cargo run --release --example expert_store -- time <first model file> [options]
//!     cargo run --release --example expert_store -- reads <first model file> [options]
//!     cargo run --release --example expert_store -- spans <first model file> [options]
//!
//! `replay` runs on any machine. It gives the account of the store the loads of
//! the offline replay and fails when it reads another number of experts.
//! Options, as in the `routing` example: `--prompts 125,90`, `--earlier 0`,
//! `--slots 6614,8866`, `--rows 1,4`, `--chunk 2048`.
//!
//! `uses` writes the file of uses that a store is filled by, as if an engine had
//! written each recorded reply. Option: `--prompts 125,90`, tokens that are left out.
//!
//! `time` needs the Mac mini. It fills the store and times loads of one block
//! that miss 1, 2, 4 and 8 experts. Options: `--slots 8866`, `--rounds 24`,
//! `--seed 83`.
//!
//! `reads` compares ways to divide a request, without a store: every arm reads
//! the same experts. Options: `--rounds 1000`, `--seed 83`, `--pause 3000`, the
//! microseconds without a read before each request, and the arms: every
//! combination of `--threads 4,8,16` and `--pieces 304,512,1024` in KiB. The first one is the control and runs twice.
//!
//! `spans` times one read at a time of several sizes. Options: `--sizes 16,1024` in
//! KiB, `--rounds`, `--seed`, `--pause 0,3000` and `--keep 0,100`: a second thread
//! then reads one page every so many microseconds, also during the pause.

use lwie_qwen4_metal::expert_store::{model_mark, Recent, ReplyUses, Residency, SavedUses};
use lwie_qwen4_metal::routing::read;
use lwie_qwen4_metal::routing::store::{run, Policy, Replay};
use lwie_qwen4_metal::{gguf, qwen4};
use std::error::Error;
use std::path::Path;
use std::time::Instant;

mod reads;
mod spans;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod time;

/// splitmix64.
struct Draws(u64);

impl Draws {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % limit as u64) as usize
    }
}

/// The arguments of a mode: paths, and options with their values.
struct Arguments {
    paths: Vec<String>,
    options: Vec<(String, Vec<usize>)>,
}

impl Arguments {
    fn parse(
        arguments: impl Iterator<Item = String>,
        known: &[&str],
    ) -> Result<Self, Box<dyn Error>> {
        let (mut parsed, mut arguments) = (
            Self {
                paths: Vec::new(),
                options: Vec::new(),
            },
            arguments,
        );
        while let Some(argument) = arguments.next() {
            if !argument.starts_with("--") {
                parsed.paths.push(argument);
                continue;
            }
            if !known.contains(&argument.as_str()) {
                return Err(
                    format!("Unknown option {argument}. Options: {}", known.join(", ")).into(),
                );
            }
            let value = arguments
                .next()
                .ok_or_else(|| format!("{argument} needs a value"))?;
            parsed.options.push((
                argument,
                value.split(',').map(str::parse).collect::<Result<_, _>>()?,
            ));
        }
        if parsed.paths.is_empty() {
            return Err("Pass a path".into());
        }
        Ok(parsed)
    }

    fn get(&self, name: &str, default: &[usize]) -> Vec<usize> {
        self.options
            .iter()
            .find(|(option, _)| option == name)
            .map_or(default.to_vec(), |(_, values)| values.clone())
    }
}

fn replay(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(
        arguments,
        &["--prompts", "--earlier", "--slots", "--rows", "--chunk"],
    )?;
    let mut sessions = Vec::new();
    for path in &arguments.paths {
        sessions.extend(read(path.as_ref())?);
    }
    for (session, prompt) in sessions.iter_mut().zip(arguments.get("--prompts", &[])) {
        session.prompt = prompt;
    }
    let earlier = arguments.get("--earlier", &[0])[0];
    println!("| Slots | Rows | Generated tokens | Read per token, store | Replay | Other reads, store | Replay |");
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let mut equal = true;
    for rows in arguments.get("--rows", &[1, 4]) {
        let replay = Replay::new(
            &sessions,
            earlier,
            rows,
            arguments.get("--chunk", &[2048])[0],
        );
        for slots in arguments.get("--slots", &[6614, 8866]) {
            let expected = run(&replay, &sessions, &Policy::Recent, slots);
            let mut store = Residency::new(slots, Box::new(Recent::new(slots)));
            let (mut counted, mut other) = (0, 0);
            for load in &replay.loads {
                let reads = store.admit(load, &replay.uses[load.uses.clone()]).reads;
                store.publish(&reads);
                *if load.counted {
                    &mut counted
                } else {
                    &mut other
                } += reads.len() as u64;
            }
            println!(
                "| {slots} | {rows} | {} | {:.4} | {:.4} | {other} | {} |",
                expected.tokens,
                expected.per_token(counted),
                expected.per_token(expected.misses),
                expected.other_reads
            );
            equal &= (counted, other) == (expected.misses, expected.other_reads);
        }
    }
    if equal {
        Ok(())
    } else {
        Err("The store and the replay read different numbers of experts".into())
    }
}

fn uses(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(arguments, &["--prompts"])?;
    let [file, model, folders @ ..] = &arguments.paths[..] else {
        return Err(
            "Pass the new file, the first file of the model and folders of recorded routes".into(),
        );
    };
    let mut sessions = Vec::new();
    for path in folders {
        sessions.extend(read(path.as_ref())?);
    }
    if sessions.is_empty() {
        return Err("Pass a folder of recorded routes".into());
    }
    for (session, prompt) in sessions.iter_mut().zip(arguments.get("--prompts", &[])) {
        session.prompt = prompt;
    }
    let replay = Replay::new(&sessions, 0, 1, 2048);
    let directory = gguf::open(Path::new(model))?;
    let mut saved = SavedUses::new(model_mark(&directory, &qwen4::bind(&directory)?.trunk)?);
    for (index, session) in sessions.iter().enumerate() {
        let mut reply = ReplyUses::default();
        for load in replay
            .loads
            .iter()
            .filter(|load| load.counted && load.session == index)
        {
            reply.add(load, &replay.uses[load.uses.clone()]);
        }
        println!("{}: {} tokens", session.name, reply.tokens());
        saved.add(&reply);
    }
    saved.write(file.as_ref())?;
    println!("{} experts in {file}", saved.best().len());
    let start = Instant::now();
    let read = SavedUses::read(
        file.as_ref(),
        model_mark(&directory, &qwen4::bind(&directory)?.trunk)?,
    )?
    .best();
    println!(
        "A load takes {:.3} ms to know the model, read the file and rank {} experts",
        start.elapsed().as_secs_f64() * 1e3,
        read.len()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    match arguments.next().as_deref() {
        Some("replay") => replay(arguments),
        Some("uses") => uses(arguments),
        Some("reads") => reads::main(arguments),
        Some("spans") => spans::main(arguments),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Some("time") => time::main(arguments),
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Some("time") => Err("This measurement needs a Mac with Apple silicon".into()),
        _ => Err("Pass replay, uses, time, reads or spans".into()),
    }
}
