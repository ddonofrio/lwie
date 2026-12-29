//! Check and time prefix reuse through the chat template. A conversation
//! whose system text, query and end lie in different blocks takes three
//! copies. A tool result, a new query and another conversation with the same
//! system text follow it. An embedding then drops the prefix, and the turn
//! after that shares it again. `prefix_chat MODEL.gguf PAIRS [control] [sampled]
//! [plain] [legacy]` fails when an arm changes an output, when a follow-up
//! reuses nothing, or when one reuses anything that it should not.
use lwie::Engine;
use serde_json::{json, Value};
use std::{collections::HashMap, env};
use visit::{rate, visit};

mod visit;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Several thousand tokens that differ by `topic` from the first line on.
fn text(topic: &str, lines: usize) -> String {
    (0..lines)
        .map(|n| format!("{topic} record {n} holds value {}.\n", n * 7919 % 1009))
        .collect()
}

fn step(messages: &Value, topic: &str, lines: usize) -> Value {
    let mut messages = messages.clone();
    messages.as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":"I will read the records.","reasoning_content":"The records are in a file.",
            "tool_calls":[{"name":"read","arguments":{"path":topic}}]}),
        json!({"role":"tool","content":text(topic, lines)}),
    ]);
    messages
}

fn conversation(system: &str, query: &str) -> Value {
    json!([{"role":"system","content":text(system, 300)},
        {"role":"user","content":text(query, 300) + "Summarize the records."}])
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [model, pairs, modes @ ..] = &args[..] else {
        return Err("Use prefix_chat MODEL.gguf PAIRS [control] [sampled] [plain] [legacy]".into());
    };
    let pairs: usize = pairs.parse().map_err(|_| "Invalid pair count")?;
    let known = ["control", "sampled", "plain", "legacy"];
    if let Some(mode) = modes.iter().find(|m| !known.contains(&m.as_str())) {
        return Err(format!("Unknown mode {mode}").into());
    }
    let [control, sampled, plain, legacy] = known.map(|k| modes.iter().any(|m| m == k));
    let mut load = json!({"seed":7});
    if !sampled {
        load["temperature"] = json!(0.0);
    }
    if plain {
        load["mtp_head"] = json!("off");
    }
    if legacy {
        load["attention"] = json!("legacy");
    }
    let first = step(&conversation("System", "Query"), "Tool", 300);
    let mut query = first.clone();
    query.as_array_mut().unwrap().extend([
        json!({"role":"assistant","content":"The records hold values."}),
        json!({"role":"user","content":"Which value does record 3 hold?"}),
    ]);
    let prompts = [
        ("cold", step(&conversation("Other", "Else"), "More", 300), 1),
        ("reset", json!([{"role":"user","content":"Hello"}]), 1),
        ("first", first.clone(), 32),
        ("tool_result", step(&first, "Next", 60), 32),
        ("new_query", query, 32),
        ("same_system", conversation("System", "Another"), 32),
        ("embedded", conversation("System", "Another"), 32),
        (
            "after_embedding",
            step(&conversation("System", "Another"), "Tool", 300),
            32,
        ),
    ];

    let mut engine = Engine::discover()?;
    let info = engine.load(model, &load)?;
    let kept = info["settings"]["prefix_snapshots"].clone();
    // The legacy reader serves a session with a head only from position zero.
    let head = info["device"]["speculation"]["enabled"] == true;
    let reuses = !(legacy && head);
    println!(
        "{}",
        json!({"ready":info["device"],"settings":info["settings"],"modes":modes,"reuses":reuses})
    );
    let mut expected: HashMap<&str, (Vec<u32>, Vec<u8>)> = HashMap::new();
    for (n, baseline) in (0..pairs).flat_map(|n| [(n, n % 2 == 0), (n, n % 2 != 0)]) {
        let (arm, limit) = match (baseline, control) {
            (true, _) => ("full", json!(0)),
            (false, true) => ("full_again", json!(0)),
            (false, false) => ("reuse", kept.clone()),
        };
        engine.set(&json!({"prefix_snapshots":0}))?;
        engine.set(&json!({ "prefix_snapshots": limit }))?;
        for (prompt, messages, count) in &prompts {
            if *prompt == "embedded" {
                engine.embed(&json!({"input":["An embedding."]}), &[], &mut |_, _| true)?;
            }
            let v = visit(&mut engine, &json!({ "messages": messages }), &[], *count)?;
            let cached = v.stats["cached_tokens"].as_u64().unwrap_or(0);
            println!(
                "{}",
                json!({"pair":n,"arm":arm,"prompt":prompt,"first_ms":v.token_ms.first(),"tokens_per_s":rate(&v.token_ms),
                    "prompt_tokens":v.stats["prompt_tokens"],"cached_tokens":cached,"device":v.stats["device"],
                    "token_ms":v.token_ms,"ids":v.ids,"bytes":v.bytes})
            );
            let shares = matches!(
                *prompt,
                "tool_result" | "new_query" | "same_system" | "after_embedding"
            );
            if (cached > 0) != (shares && arm == "reuse" && reuses) {
                return Err(
                    format!("Pair {n}: the {arm} arm reused {cached} tokens of {prompt}").into(),
                );
            }
            let output = (v.ids, v.bytes);
            if *expected.entry(prompt).or_insert_with(|| output.clone()) != output {
                return Err(format!("Pair {n}: the {arm} arm changed the {prompt} output").into());
            }
        }
    }
    assert!(engine.eject());
    Ok(())
}
