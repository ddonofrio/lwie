//! Time what a conversation reuses of its earlier turns.
//! `turns MODEL.gguf PROMPTS.json CELLS ROUNDS turn [SETTINGS.json]` times the first
//! token of a second turn that goes on from the first one, of one whose first reply was
//! edited, and of the same turn read from its start.
//! `turns MODEL.gguf PROMPTS.json CELLS ROUNDS generate [SETTINGS.json]` compares the
//! rate of replies with 0 to 3 copies of the state, forth and back. Its prompts are long,
//! because one of fewer than 256 tokens makes no copy.
//!
//! PROMPTS.json is an object of texts by name. CELLS is a list of names with commas.
//! `NAME:COUNT` takes the first COUNT characters of a text. Both print JSON lines.
use lwie::{Engine, Result};
use serde_json::{json, Value};
use std::{env, fs, time::Instant};

/// Tokens of the first reply, and of a reply whose rate counts.
const REPLY: usize = 200;
const LONG: usize = 1024;
/// It shares nothing past its first words with the cells, so the next prompt is whole.
const OTHER: &str = "Name three rivers.";
const NEXT: &str = "Now say the same in one sentence.";

struct Reply {
    text: String,
    line: Value,
}

fn user(text: &str) -> Value {
    json!({"role":"user","content":text})
}

fn assistant(text: &str) -> Value {
    json!({"role":"assistant","content":text})
}

fn ask(engine: &mut Engine, messages: &[Value], count: usize) -> Result<Reply> {
    let request = json!({"messages":messages,"overrides":{"max_tokens":count}});
    let (mut bytes, mut times) = (Vec::new(), Vec::new());
    let start = Instant::now();
    let stats = engine.run(&request, &[], &mut |_, piece| {
        times.push(start.elapsed().as_secs_f64());
        bytes.extend_from_slice(piece);
        true
    })?;
    let first = times.first().copied().unwrap_or_default();
    let last = times.last().copied().unwrap_or_default();
    Ok(Reply {
        text: String::from_utf8_lossy(&bytes).into_owned(),
        line: json!({"prompt_tokens":stats["prompt_tokens"],"cached_tokens":stats["cached_tokens"],"tokens":times.len(),
            "first_seconds":first,"seconds":last - first,"session_ms":stats["session_ms"],"prompt_ms":stats["prompt_ms"],
            "slots":stats["experts"]["slots"],"speculation":stats["speculation"]}),
    })
}

fn print(mut line: Value, name: &str, round: usize, arm: Value) {
    line["cell"] = json!(name);
    line["round"] = json!(round);
    line["arm"] = arm;
    println!("{line}");
}

fn turns(engine: &mut Engine, cells: &[(String, String)], rounds: usize) -> Result<()> {
    for round in 0..rounds {
        for (name, text) in cells {
            let mut arms = ["goes on", "edited", "whole"];
            if round % 2 == 1 {
                arms.reverse();
            }
            for arm in arms {
                ask(engine, &[user(OTHER)], 8)?;
                let first = ask(engine, &[user(text)], REPLY)?;
                print(first.line, name, round, json!("first turn"));
                let reply = if arm == "edited" {
                    "It is fine."
                } else {
                    &first.text
                };
                if arm == "whole" {
                    ask(engine, &[user(OTHER)], 8)?;
                }
                let next = ask(engine, &[user(text), assistant(reply), user(NEXT)], 8)?;
                print(next.line, name, round, json!(arm));
            }
        }
    }
    Ok(())
}

/// The text as instructions, a query and the result of a call, so that a prompt has all
/// three places for a copy.
fn parts(text: &str) -> [Value; 4] {
    let characters: Vec<_> = text.chars().collect();
    let part = |range: std::ops::Range<usize>| characters[range].iter().collect::<String>();
    let third = characters.len() / 3;
    let call = json!({"id":"1","type":"function","function":{"name":"read","arguments":"{}"}});
    [
        json!({"role":"system","content":part(0..third)}),
        user(&part(third..2 * third)),
        json!({"role":"assistant","content":"","tool_calls":[call]}),
        json!({"role":"tool","tool_call_id":"1","content":part(2 * third..characters.len())}),
    ]
}

fn generate(
    engine: &mut Engine,
    cells: &[(String, String)],
    round: usize,
    copies: u64,
) -> Result<()> {
    for (name, text) in cells {
        // Every arm reads the whole prompt, so the store has the same past.
        ask(engine, &[user(OTHER)], 8)?;
        let reply = ask(engine, &parts(text), LONG)?;
        print(reply.line, name, round, json!(copies));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, prompts, cells, rounds, mode, rest @ ..] = args.as_slice() else {
        return Err(
            "Use turns MODEL.gguf PROMPTS.json CELLS ROUNDS turn|generate [SETTINGS.json]".into(),
        );
    };
    let read = |path: &str| -> Result<Value> {
        let text = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_slice(&text).map_err(|e| format!("{path}: {e}"))
    };
    let number = |text: &str| text.parse::<usize>().map_err(|e| format!("{text}: {e}"));
    let texts = read(prompts)?;
    let cells = cells
        .split(',')
        .map(|cell| {
            let (name, count) = match cell.split_once(':') {
                Some((name, count)) => (name, number(count)?),
                None => (cell, usize::MAX),
            };
            let text = texts[name]
                .as_str()
                .ok_or_else(|| format!("{prompts} has no text {name}"))?;
            Ok((cell.to_owned(), text.chars().take(count).collect()))
        })
        .collect::<Result<Vec<(String, String)>>>()?;
    let rounds = number(rounds)?;
    let mut settings = match rest.first() {
        Some(path) => read(path)?,
        None => json!({}),
    };
    if settings["expert_uses"].is_null() {
        // The file grows with each reply, so a later load would start with better experts.
        settings["expert_uses"] = json!("off");
    }
    let mut engine = Engine::discover()?;
    match mode.as_str() {
        "turn" => {
            eprintln!("{}", engine.load(model, &settings)?["device"]);
            turns(&mut engine, &cells, rounds)?;
        }
        "generate" => {
            for round in 0..rounds {
                for copies in [3, 2, 1, 0, 0, 1, 2, 3] {
                    // One model at a time fits in memory.
                    engine.eject();
                    settings["prefix_snapshots"] = json!(copies);
                    eprintln!("{}", engine.load(model, &settings)?["device"]);
                    generate(&mut engine, &cells, round, copies)?;
                }
            }
        }
        _ => return Err("Use turn or generate".into()),
    }
    engine.eject();
    Ok(())
}
