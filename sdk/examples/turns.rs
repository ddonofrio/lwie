//! Time what a conversation reuses of its earlier turns.
//! `turns MODEL.gguf PROMPTS.json CELLS ROUNDS turn [SETTINGS.json]` times the first
//! token of a second turn that goes on from the first one, of one whose first reply was
//! edited, and of the same turn read from its start.
//! `turns MODEL.gguf PROMPTS.json CELLS ROUNDS generate [SETTINGS.json]` times whole
//! prompts and the rate of their replies. Each round has a seed of its own, so processes
//! with another `prefix_snapshots` give the same replies and only their cost differs.
//! `turns MODEL.gguf SPLIT.json CELLS ROUNDS split [SETTINGS.json]` times a second turn whose
//! text the engine read in other tokens. Each cell of SPLIT.json has a `text` and `ids`, the
//! chat prompt of that text with one word near its end in other tokens. The second turn
//! sends text only, once without a seed and once with one. A third turn follows the first of
//! these, and the reply before it comes back without its last characters. The copy then lies
//! between that place and the word.
//! `turns MODEL.gguf PROMPTS.json CELLS ROUNDS cut [SETTINGS.json]` times a second turn whose
//! last reply was cut inside white space. A reply with a seed shows where that can happen,
//! and the same reply then gets this limit.
//! In `generate`, the first line, `first visit`, belongs to no comparison. The prompts are long, because
//! one of fewer than 256 tokens makes no copy.
//!
//! PROMPTS.json is an object of texts by name. CELLS is a list of names with commas.
//! `NAME:COUNT` takes the first COUNT characters of a text. Both print JSON lines.
use lwie::{Engine, Result};
use serde_json::{json, Value};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::{env, fs, time::Instant};

/// Tokens of the first reply, and of a reply whose rate counts.
const REPLY: usize = 200;
const LONG: usize = 1024;
/// Characters that the client loses at the end of a reply.
const MISSING: usize = 40;
/// Seeds that `cut` tries until a reply has the white space that it needs.
const SEEDS: usize = 8;
/// It shares nothing past its first words with the cells, so the next prompt is whole.
const OTHER: &str = "Name three rivers.";
const NEXT: &str = "Now say the same in one sentence.";

struct Reply {
    text: String,
    /// The bytes of the reply after each of its tokens.
    ends: Vec<usize>,
    line: Value,
}

fn user(text: &str) -> Value {
    json!({"role":"user","content":text})
}

fn assistant(text: &str) -> Value {
    json!({"role":"assistant","content":text})
}

fn ask(
    engine: &mut Engine,
    messages: &[Value],
    count: usize,
    seed: Option<usize>,
) -> Result<Reply> {
    let mut request = json!({"messages":messages,"overrides":{"max_tokens":count}});
    if let Some(seed) = seed {
        request["overrides"]["seed"] = json!(seed);
    }
    run(engine, &request, &[])
}

/// Runs `request`, or `ids` as its prompt when there are any.
fn run(engine: &mut Engine, request: &Value, ids: &[u32]) -> Result<Reply> {
    let mut digest = DefaultHasher::new();
    let (mut bytes, mut times, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    let start = Instant::now();
    let stats = engine.run(request, ids, &mut |id, piece| {
        id.hash(&mut digest);
        times.push(start.elapsed().as_secs_f64());
        bytes.extend_from_slice(piece);
        ends.push(bytes.len());
        true
    })?;
    let first = times.first().copied().unwrap_or_default();
    let last = times.last().copied().unwrap_or_default();
    Ok(Reply {
        text: String::from_utf8_lossy(&bytes).into_owned(),
        ends,
        line: json!({"prompt_tokens":stats["prompt_tokens"],"cached_tokens":stats["cached_tokens"],"tokens":times.len(),"reply":format!("{:016x}", digest.finish()),
            "first_seconds":first,"seconds":last - first,"prepare_ms":stats["prepare_ms"],"session_ms":stats["session_ms"],"prompt_ms":stats["prompt_ms"],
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
                ask(engine, &[user(OTHER)], 8, None)?;
                let first = ask(engine, &[user(text)], REPLY, None)?;
                print(first.line, name, round, json!("first turn"));
                let reply = if arm == "edited" {
                    "It is fine."
                } else {
                    &first.text
                };
                if arm == "whole" {
                    ask(engine, &[user(OTHER)], 8, None)?;
                }
                let next = ask(engine, &[user(text), assistant(reply), user(NEXT)], 8, None)?;
                print(next.line, name, round, json!(arm));
            }
        }
    }
    Ok(())
}

/// The reply as a client sends it back.
fn sent(reply: &str) -> Value {
    let reply = reply.strip_prefix("<think>").unwrap_or(reply);
    let (thought, answer) = reply.split_once("</think>").unwrap_or((reply, ""));
    json!({"role":"assistant","reasoning_content":thought,"content":answer})
}

fn split(engine: &mut Engine, texts: &Value, cells: &[&str], rounds: usize) -> Result<()> {
    for round in 0..rounds {
        for name in cells {
            let text = texts[name]["text"].as_str().ok_or("A cell needs a text")?;
            let ids: Vec<u32> =
                serde_json::from_value(texts[name]["ids"].clone()).map_err(|e| e.to_string())?;
            for (arm, seed) in [("text", None), ("text with a seed", Some(1))] {
                ask(engine, &[user(OTHER)], 8, None)?;
                let first = run(engine, &json!({"overrides":{"max_tokens":LONG}}), &ids)?;
                print(first.line, name, round, json!("first turn"));
                let messages = [user(text), sent(&first.text), user(NEXT)];
                let next = ask(engine, &messages, 8, seed)?;
                print(next.line, name, round, json!(arm));
                if seed.is_none() {
                    // The message is long, so that its prompt makes a copy of its own.
                    let long = user(&[NEXT; 16].join(" "));
                    let [text, first, _] = messages;
                    let mut messages = vec![text, first, long];
                    let reply = ask(engine, &messages, REPLY, None)?;
                    print(reply.line, name, round, json!("second turn"));
                    // The engine has not read the last token, so more than that has to go.
                    let left = reply.text.chars().count().saturating_sub(MISSING);
                    let reply: String = reply.text.chars().take(left).collect();
                    messages.extend([sent(&reply), user(NEXT)]);
                    let next = ask(engine, &messages, 8, None)?;
                    print(next.line, name, round, json!("another end"));
                }
            }
        }
    }
    Ok(())
}

/// The most tokens after which the reply has white space at its end that began before its
/// last token. The engine reads all but that one.
fn cut(reply: &Reply) -> Option<usize> {
    let text = reply.text.as_bytes();
    let white = |end: usize| end > 0 && text[end - 1].is_ascii_whitespace();
    let mut pairs = reply.ends.windows(2).enumerate().rev();
    pairs.find_map(|(at, pair)| (white(pair[0]) && white(pair[1])).then_some(at + 2))
}

fn cuts(engine: &mut Engine, cells: &[(String, String)], rounds: usize) -> Result<()> {
    for round in 0..rounds {
        for (name, text) in cells {
            let prompt = [user(text)];
            // A reply in prose can have no such place.
            let found = (0..SEEDS).find_map(|visit| {
                let seed = round + visit * rounds;
                let whole = ask(engine, &prompt, LONG, Some(seed)).map(|reply| cut(&reply));
                whole.map(|limit| Some((seed, limit?))).transpose()
            });
            let (seed, limit) = found.ok_or("No reply has such white space")??;
            ask(engine, &[user(OTHER)], 8, None)?;
            let first = ask(engine, &prompt, limit, Some(seed))?;
            print(first.line, name, round, json!("first turn"));
            let messages = [user(text), sent(&first.text), user(NEXT)];
            let next = ask(engine, &messages, 8, None)?;
            print(next.line, name, round, json!("cut in white space"));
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

/// `copies` is the number of the settings, which every line repeats.
fn generate(
    engine: &mut Engine,
    cells: &[(String, String)],
    rounds: usize,
    copies: &Value,
) -> Result<()> {
    if let Some((name, text)) = cells.first() {
        let first = ask(engine, &parts(text), LONG, Some(rounds))?;
        print(first.line, name, 0, json!("first visit"));
    }
    for round in 0..rounds {
        for (name, text) in cells {
            // Every visit reads the whole prompt.
            ask(engine, &[user(OTHER)], 8, Some(round))?;
            let reply = ask(engine, &parts(text), LONG, Some(round))?;
            print(reply.line, name, round, copies.clone());
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, prompts, cells, rounds, mode, rest @ ..] = args.as_slice() else {
        return Err(
            "Use turns MODEL.gguf PROMPTS.json CELLS ROUNDS turn|generate|split|cut [SETTINGS.json]"
                .into(),
        );
    };
    let read = |path: &str| -> Result<Value> {
        let text = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_slice(&text).map_err(|e| format!("{path}: {e}"))
    };
    let number = |text: &str| text.parse::<usize>().map_err(|e| format!("{text}: {e}"));
    let texts = read(prompts)?;
    let names: Vec<_> = cells.split(',').collect();
    let cells = if mode == "split" { "" } else { cells };
    let cells = cells
        .split(',')
        .filter(|cell| !cell.is_empty())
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
    eprintln!("{}", engine.load(model, &settings)?["device"]);
    match mode.as_str() {
        "turn" => turns(&mut engine, &cells, rounds)?,
        "generate" => generate(&mut engine, &cells, rounds, &settings["prefix_snapshots"])?,
        "split" => split(&mut engine, &texts, &names, rounds)?,
        "cut" => cuts(&mut engine, &cells, rounds)?,
        _ => return Err("Use turn, generate, split or cut".into()),
    }
    engine.eject();
    Ok(())
}
