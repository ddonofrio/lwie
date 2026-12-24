//! Checks the expert store on recorded routes, and times it on the real model.
//!
//!     cargo run --release --example expert_store -- replay <record folder>... [options]
//!     cargo run --release --example expert_store -- time <first model file> [options]
//!
//! `replay` runs on any machine. It gives the account of the store the loads of
//! the offline replay and fails when it reads another number of experts.
//! Options, as in the `routing` example: `--prompts 125,90`, `--earlier 0`,
//! `--slots 6614,9026`, `--rows 1,4`, `--chunk 2048`.
//!
//! `time` needs the Mac mini. It fills the store and times loads of one block
//! that miss 1, 2, 4 and 8 experts. Options: `--slots 9026`, `--rounds 24`, and
//! the arms, `--threads 4,8,16` with `--pieces 128,256,512,1024` in KiB.

use lwie_qwen4_metal::expert_store::{Recent, Residency};
use lwie_qwen4_metal::routing::read;
use lwie_qwen4_metal::routing::store::{run, Policy, Replay};
use std::error::Error;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod time;

/// The arguments of a mode: paths, and options with their values.
struct Arguments {
    paths: Vec<String>,
    options: Vec<(String, Vec<usize>)>,
}

impl Arguments {
    fn parse(arguments: impl Iterator<Item = String>, known: &[&str]) -> Result<Self, Box<dyn Error>> {
        let (mut parsed, mut arguments) = (Self { paths: Vec::new(), options: Vec::new() }, arguments);
        while let Some(argument) = arguments.next() {
            if !argument.starts_with("--") {
                parsed.paths.push(argument);
                continue;
            }
            if !known.contains(&argument.as_str()) {
                return Err(format!("Unknown option {argument}. Options: {}", known.join(", ")).into());
            }
            let value = arguments.next().ok_or_else(|| format!("{argument} needs a value"))?;
            parsed.options.push((argument, value.split(',').map(str::parse).collect::<Result<_, _>>()?));
        }
        if parsed.paths.is_empty() {
            return Err("Pass a path".into());
        }
        Ok(parsed)
    }

    fn get(&self, name: &str, default: &[usize]) -> Vec<usize> {
        self.options.iter().find(|(option, _)| option == name).map_or(default.to_vec(), |(_, values)| values.clone())
    }
}

fn replay(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(arguments, &["--prompts", "--earlier", "--slots", "--rows", "--chunk"])?;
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
        let replay = Replay::new(&sessions, earlier, rows, arguments.get("--chunk", &[2048])[0]);
        for slots in arguments.get("--slots", &[6614, 9026]) {
            let expected = run(&replay, &sessions, &Policy::Recent, slots);
            let mut store = Residency::new(slots, Box::new(Recent::new(slots)));
            let (mut counted, mut other) = (0, 0);
            for load in &replay.loads {
                let reads = store.admit(load, &replay.uses[load.uses.clone()]).reads;
                store.publish(&reads);
                *if load.counted { &mut counted } else { &mut other } += reads.len() as u64;
            }
            println!("| {slots} | {rows} | {} | {:.4} | {:.4} | {other} | {} |", expected.tokens,
                expected.per_token(counted), expected.per_token(expected.misses), expected.other_reads);
            equal &= (counted, other) == (expected.misses, expected.other_reads);
        }
    }
    if equal { Ok(()) } else { Err("The store and the replay read different numbers of experts".into()) }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args().skip(1);
    match arguments.next().as_deref() {
        Some("replay") => replay(arguments),
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        Some("time") => time::main(arguments),
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        Some("time") => Err("This measurement needs a Mac with Apple silicon".into()),
        _ => Err("Pass replay or time".into()),
    }
}
