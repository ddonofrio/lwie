//! Check that a request with a seed repeats its reply whatever the engine did before.
//! `repeat MODEL.gguf COUNT [SETTINGS.json]` asks for replies of COUNT tokens
//! 1. as the first request of a fresh process, one process for each case,
//! 2. after a hundred other requests,
//! 3. after long replies of another kind of text, which fill a store of weights,
//! 4. after a request that starts as the case does, for the kind with instructions.
//!
//! It prints a JSON line for each reply and fails if the token IDs of a case differ,
//! or if another seed gives the same sampled reply.
use lwie::{Engine, Result};
use serde_json::{json, Value};
use std::{env, fs, process::Command};

const SEED: u64 = 7;
const OTHERS: usize = 100;
/// Tokens of each of the replies that fill the store.
const LONG: usize = 1024;
/// By kind of text. The first prompt of a kind is the case, the others are its traffic.
const TEXTS: [(&str, [&str; 3]); 3] = [
    (
        "code",
        [
            "Write a Go function that merges overlapping time intervals, with a table-driven test.",
            "Write a Python function that parses an ISO 8601 date string without using any libraries, with type hints and unit tests.",
            "Implement an LRU cache in Rust with generics and explain each method in comments.",
        ],
    ),
    (
        "prose",
        [
            "Explain to a curious teenager why the sky is dark at night even though there are so many stars.",
            "Write a short story about a lighthouse keeper who finds a letter washed ashore after a storm.",
            "Describe a morning in a mountain village from the point of view of an old baker.",
        ],
    ),
    (
        "instructed",
        [
            "Write the note for a release that makes the search of a mail program faster.",
            "Write the note for a release that adds a dark theme to a calendar.",
            "Write the note for a release that fixes a crash when a photo has no date.",
        ],
    ),
];
/// The kind whose prompts all start with the same instructions.
const INSTRUCTED: usize = 2;

/// Long enough for an engine that keeps what it has read of a prompt.
fn instructions() -> String {
    let rules = (1..=30).map(|rule| {
        format!("Rule {rule}: a note of {} words or more needs a heading, and its paragraph {rule} names who is affected.", rule * 10)
    });
    rules.collect::<Vec<_>>().join("\n")
}

#[derive(Clone, Copy)]
struct Case {
    kind: usize,
    temperature: f64,
}

/// Sampled and greedy, for each kind of text.
fn cases() -> impl Iterator<Item = Case> {
    (0..TEXTS.len()).flat_map(|kind| [1.0, 0.0].map(|temperature| Case { kind, temperature }))
}

struct Host {
    engine: Engine,
}

impl Host {
    fn load(model: &str, settings: &Value) -> Result<Self> {
        let mut engine = Engine::discover()?;
        engine.load(model, settings)?;
        Ok(Self { engine })
    }

    /// The token IDs of a reply, and what the engine reports.
    fn ask(&mut self, kind: usize, text: &str, overrides: Value) -> Result<(Vec<u32>, Value)> {
        let mut messages = vec![json!({"role":"user","content":text})];
        if kind == INSTRUCTED {
            messages.insert(0, json!({"role":"system","content":instructions()}));
        }
        let request = json!({"messages":messages,"overrides":overrides});
        let mut ids = Vec::new();
        let stats = self.engine.run(&request, &[], &mut |id, _| {
            ids.push(id);
            true
        })?;
        Ok((ids, stats))
    }

    /// Asks for a reply and gives the experts that it had to read.
    fn traffic(&mut self, kind: usize, text: &str, tokens: usize) -> Result<u64> {
        let (_, stats) = self.ask(kind, text, json!({"max_tokens":tokens}))?;
        let read = stats["speculation"]["missing_experts"].as_u64();
        Ok(read.unwrap_or(0))
    }

    /// The reply of a case, and the tokens of its prompt that the engine had read before.
    fn case(&mut self, case: Case, count: usize, seed: u64) -> Result<(Vec<u32>, u64)> {
        let settings = json!({"seed":seed,"temperature":case.temperature,"max_tokens":count});
        let (reply, stats) = self.ask(case.kind, TEXTS[case.kind].1[0], settings)?;
        Ok((reply, stats["cached_tokens"].as_u64().unwrap_or(0)))
    }

    /// Short requests of every kind, without a seed.
    fn others(&mut self) -> Result<u64> {
        let kinds = TEXTS.iter().enumerate();
        let prompts: Vec<_> = kinds
            .flat_map(|(kind, (_, texts))| texts[1..].iter().map(move |text| (kind, text)))
            .collect();
        (0..OTHERS)
            .map(|index| {
                let (kind, text) = prompts[index % prompts.len()];
                self.traffic(kind, &format!("{text} (Version {index}.)"), 8 + index % 9)
            })
            .sum()
    }

    /// Long replies of a kind.
    fn fill(&mut self, kind: usize) -> Result<u64> {
        TEXTS[kind].1[1..]
            .iter()
            .map(|text| self.traffic(kind, text, LONG))
            .sum()
    }
}

fn line(case: Case, after: &str, read: u64, (reply, cached): (&[u32], u64), equal: bool) {
    println!(
        "{}",
        json!({"text":TEXTS[case.kind].0,"temperature":case.temperature,"after":after,
            "experts_read_before":read,"cached_tokens":cached,"tokens":reply.len(),"equal":equal,"reply":reply})
    );
}

fn main() -> Result<()> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    // How the program starts itself for a case.
    let fresh = match args.first().map(String::as_str) {
        Some("--fresh") => Some(args.drain(..2).nth(1).ok_or("Name the case")?),
        _ => None,
    };
    let [model, count, rest @ ..] = args.as_slice() else {
        return Err("Use repeat MODEL.gguf COUNT [SETTINGS.json]".into());
    };
    let count = count.parse().map_err(|e| format!("{count}: {e}"))?;
    let settings = match rest.first() {
        Some(path) => {
            let text = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            serde_json::from_slice(&text).map_err(|e| e.to_string())?
        }
        None => json!({}),
    };
    if let Some(index) = fresh {
        let index: usize = index.parse().map_err(|e| format!("{index}: {e}"))?;
        let case = cases().nth(index).ok_or("Unknown case")?;
        let reply = Host::load(model, &settings)?.case(case, count, SEED)?.0;
        println!("{}", json!(reply));
        return Ok(());
    }

    // One model at a time fits in memory, so these end before this process loads it.
    let program = env::current_exe().map_err(|e| e.to_string())?;
    let mut wanted = Vec::new();
    for (index, case) in cases().enumerate() {
        let output = Command::new(&program)
            .args(["--fresh", &index.to_string()])
            .args(&args)
            .output()
            .map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned());
        }
        let reply: Vec<u32> = serde_json::from_slice(&output.stdout).map_err(|e| e.to_string())?;
        if reply.is_empty() {
            return Err("A case gave no tokens".into());
        }
        line(case, "a fresh process", 0, (&reply, 0), true);
        wanted.push(reply);
    }

    let mut host = Host::load(model, &settings)?;
    let mut failed = Vec::new();
    let mut check = |host: &mut Host, index: usize, case: Case, after: &str, read| {
        let (reply, cached) = host.case(case, count, SEED)?;
        let equal = reply == wanted[index];
        line(case, after, read, (&reply, cached), equal);
        if !equal {
            let (text, temperature) = (TEXTS[case.kind].0, case.temperature);
            failed.push(format!("{text} at temperature {temperature} after {after}"));
        }
        Result::Ok(())
    };
    let read = host.others()?;
    for (index, case) in cases().enumerate() {
        check(&mut host, index, case, "a hundred requests", read)?;
    }
    for (index, case) in cases().enumerate() {
        let read = host.fill((case.kind + 1) % TEXTS.len())?;
        check(&mut host, index, case, "another kind of text", read)?;
    }
    for (index, case) in cases()
        .enumerate()
        .filter(|(_, case)| case.kind == INSTRUCTED)
    {
        let read = host.traffic(INSTRUCTED, TEXTS[INSTRUCTED].1[1], count)?;
        check(&mut host, index, case, "a prompt with the same start", read)?;
    }
    // Without this a reply that ignores the seed would pass.
    for (index, case) in cases()
        .enumerate()
        .filter(|(_, case)| case.temperature > 0.0)
    {
        let (reply, cached) = host.case(case, count, SEED + 1)?;
        let equal = reply == wanted[index];
        line(case, "another seed", 0, (&reply, cached), equal);
        if equal {
            failed.push(format!("{} ignores its seed", TEXTS[case.kind].0));
        }
    }
    if failed.is_empty() {
        Ok(())
    } else {
        Err(failed.join(", "))
    }
}
