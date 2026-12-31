//! Check the scores of single tokens on a real model, and that asking for them
//! changes nothing else. `token_scores MODEL.gguf [plain]` compares
//! 1. a reply with scores against the same request before and after it, from
//!    prompts that take each route, greedy and sampled,
//! 2. each record against its token, and the records of one greedy reply under
//!    another temperature and seed,
//! 3. the scores of a reply that is read again against those it was written with,
//! 4. a chat, a declared format and a tool call, with and without scores.
//!
//! `plain` leaves the prediction head out, so that the request without scores
//! takes plain steps too. It prints a JSON line for each comparison and fails at
//! the end if one is not as it has to be.
use lwie::Engine;
use serde_json::{json, Value};
use std::env;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The tokens of a reply to a prompt of IDs.
const COUNT: usize = 96;
/// Alternatives of each generated token.
const TOP: usize = 5;
/// Lengths that take exact passes, FP16 blocks, and copies of a prefix.
const LENGTHS: [usize; 3] = [12, 600, 5000];
/// How far a token that was written after a prompt in blocks may be from the same
/// token read in plain steps, in nats: the median, and the farthest of a reply. The
/// blocks round differently from plain steps.
const NEAR: [f64; 2] = [0.02, 0.5];

struct Reply {
    ids: Vec<u32>,
    bytes: Vec<u8>,
    stats: Value,
}

fn ask(engine: &mut Engine, request: &Value, ids: &[u32]) -> Result<Reply> {
    let (mut reply, mut bytes) = (Vec::new(), Vec::new());
    let stats = engine.run(request, ids, &mut |id, token| {
        reply.push(id);
        bytes.extend_from_slice(token);
        true
    })?;
    Ok(Reply {
        ids: reply,
        bytes,
        stats,
    })
}

/// `request` with more fields.
fn with(request: &Value, fields: Value) -> Value {
    let mut request = request.clone();
    let fields = fields.as_object().unwrap().clone();
    request.as_object_mut().unwrap().extend(fields);
    request
}

fn scores() -> Value {
    json!({"logprobs":true,"top_logprobs":TOP})
}

/// The checks that failed.
#[derive(Default)]
struct Failures(Vec<String>);

impl Failures {
    fn check(&mut self, right: bool, what: impl FnOnce() -> String) -> bool {
        if !right {
            self.0.push(what());
        }
        right
    }

    /// The same tokens, bytes and end.
    fn same(&mut self, name: &str, a: &Reply, b: &Reply) -> bool {
        let at = a.ids.iter().zip(&b.ids).position(|(a, b)| a != b);
        let end = |r: &Reply| {
            ["finish_reason", "tool_calls", "unparsed_text"].map(|key| r.stats[key].clone())
        };
        let equal = a.ids == b.ids && a.bytes == b.bytes && end(a) == end(b);
        self.check(equal, || format!("{name}: first other token at {at:?}"))
    }

    /// An ordinary reply that follows a request with scores, against the one before it.
    /// `alike` says that the request between had the same prompt, so that it needs no more memory.
    fn ordinary(&mut self, name: &str, before: &Reply, after: &Reply, alike: bool) -> bool {
        let source = |r: &Reply, from: &str| r.stats["speculation"][from].clone();
        let quiet = ["logprobs", "prompt_logprobs", "sampling"]
            .iter()
            .all(|key| after.stats.get(key).is_none());
        let equal = self.same(&format!("{name}, the request after"), before, after);
        let work = ["head", "lookup"].map(|from| source(before, from) == source(after, from));
        let memory = |r: &Reply| r.stats["device"]["metal_bytes"].clone();
        self.check(quiet, || format!("{name}: scores that nobody asked for"))
            & self.check(work == [true; 2], || format!("{name}: other drafts after"))
            & self.check(!alike || memory(before) == memory(after), || {
                format!("{name}: other device memory after")
            })
            & equal
    }

    /// Each record against its token and against itself.
    fn records(&mut self, name: &str, reply: &Reply) -> bool {
        let none = Vec::new();
        let records = reply.stats["logprobs"].as_array().unwrap_or(&none);
        let prompt = reply.stats["prompt_tokens"].as_u64().unwrap_or(0);
        let settings = &reply.stats["sampling"];
        // A reply is drawn from this many of the best tokens, unless a rule or a penalty moves them.
        let within = if settings["rule"] == true {
            u64::MAX
        } else if settings["temperature"] == 0.0 {
            1
        } else {
            settings["top_k"].as_u64().unwrap_or(0)
        };
        let sound = |(at, record): (usize, &Value)| {
            let number = |key: &str| record[key].as_f64().unwrap_or(f64::NAN);
            let rank = record["rank"].as_u64().unwrap_or(0);
            let empty = Vec::new();
            let top = record["top"].as_array().unwrap_or(&empty);
            let listed = |entry: &Value| {
                entry["id"] == record["id"] && entry["logprob"] == record["logprob"]
            };
            let odds: Vec<f64> = top.iter().filter_map(|t| t["logprob"].as_f64()).collect();
            record["id"] == json!(reply.ids[at])
                && record["position"] == json!(prompt + at as u64)
                && number("logprob") <= 0.0
                && number("entropy") >= 0.0
                && (1..=within).contains(&rank)
                && odds.len() == TOP
                && odds.windows(2).all(|pair| pair[0] >= pair[1])
                && (odds[0] - odds[1] - number("margin")).abs() < 1e-9
                && (rank > TOP as u64 || listed(&top[rank as usize - 1]))
        };
        let stopped = reply.stats["finish_reason"] == "stop";
        let whole = records.len() == reply.ids.len()
            && reply.stats["completion_tokens"] == json!(records.len())
            && records
                .last()
                .is_some_and(|last| (last["phase"] == "end") == stopped);
        let wrong = records
            .iter()
            .take(reply.ids.len())
            .enumerate()
            .position(|record| !sound(record));
        self.check(whole && wrong.is_none(), || {
            format!(
                "{name}: {} records for {} tokens, first wrong one {wrong:?}",
                records.len(),
                reply.ids.len()
            )
        })
    }

    /// The columns of the read tokens.
    fn columns(&mut self, name: &str, reply: &Reply) -> bool {
        let columns = &reply.stats["prompt_logprobs"];
        let read = reply.stats["prompt_tokens"].as_u64().unwrap_or(0) as usize;
        let keys = ["ids", "bytes", "logprob", "rank", "entropy", "margin"];
        let whole = keys
            .iter()
            .all(|key| columns[key].as_array().map(Vec::len) == read.checked_sub(1));
        self.check(whole && columns["first_position"] == 1, || {
            format!("{name}: a column does not hold {read} tokens but the first")
        })
    }
}

/// The last `count` values of a column of the read tokens.
fn tail(reply: &Reply, key: &str, count: usize) -> Vec<Value> {
    let column = reply.stats["prompt_logprobs"][key].as_array();
    let column = column.map_or(&[][..], Vec::as_slice);
    column[column.len().saturating_sub(count)..].to_vec()
}

fn written(reply: &Reply, key: &str) -> Vec<Value> {
    let records = reply.stats["logprobs"].as_array();
    let records = records.map_or(&[][..], Vec::as_slice);
    records.iter().map(|record| record[key].clone()).collect()
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (model, plain) = match &args[..] {
        [model] => (model, false),
        [model, mode] if mode == "plain" => (model, true),
        _ => return Err("Use token_scores MODEL.gguf [plain]".into()),
    };
    let mut engine = Engine::discover()?;
    let mut load = json!({"seed":7});
    if plain {
        load["mtp_head"] = json!("off");
    }
    let info = engine.load(model, &load)?;
    println!(
        "{}",
        json!({"ready":info["device"],"settings":info["settings"],"module":info["module"],"version":info["version"]})
    );
    let mut failures = Failures::default();

    // The IDs of a real text, which only the records of the read tokens give.
    let text = &include_str!("token_scores.rs")[..3200];
    let read = json!({"prompt":text,"lwie_prompt_logprobs":true,"overrides":{"max_tokens":1}});
    let text = ask(&mut engine, &read, &[])?;
    failures.columns("the text", &text);
    let ids: Vec<u32> = serde_json::from_value(text.stats["prompt_logprobs"]["ids"].clone())?;
    if ids.len() < LENGTHS[1] {
        return Err(format!("The text has only {} tokens", ids.len()).into());
    }

    let greedy = json!({"temperature":0.0,"max_tokens":COUNT});
    let sampled = json!({"seed":7,"max_tokens":COUNT});
    for length in LENGTHS {
        let prompt: Vec<u32> = ids.iter().copied().cycle().take(length).collect();
        for (kind, overrides) in [("greedy", &greedy), ("sampled", &sampled)] {
            let name = format!("{length} tokens, {kind}");
            let request = json!({ "overrides": overrides });
            // The second one finds what the first one leaves for the next request.
            ask(&mut engine, &request, &prompt)?;
            let before = ask(&mut engine, &request, &prompt)?;
            let scored = ask(&mut engine, &with(&request, scores()), &prompt)?;
            let after = ask(&mut engine, &request, &prompt)?;
            let equal = failures.same(&name, &before, &scored);
            let sound = failures.records(&name, &scored);
            let reused = scored.stats["cached_tokens"] == before.stats["cached_tokens"];
            failures.check(reused, || {
                format!("{name}: another part of the prompt reused")
            });
            let ordinary = failures.ordinary(&name, &before, &after, true);
            println!(
                "{}",
                json!({"check":"asking","prompt":length,"kind":kind,"tokens":scored.ids.len(),
                    "cached_tokens":scored.stats["cached_tokens"],"drafted":!before.stats["speculation"].is_null(),
                    "same_reply":equal,"records":sound,"request_after":ordinary})
            );
            if length == LENGTHS[0] && kind == "greedy" {
                let other = json!({"temperature":1.3,"seed":99,"top_k":1,"max_tokens":COUNT});
                let other = with(&json!({ "overrides": other }), scores());
                let other = ask(&mut engine, &other, &prompt)?;
                let equal = other.stats["logprobs"] == scored.stats["logprobs"];
                failures.check(equal, || {
                    format!("{name}: other records at another temperature and seed")
                });
                println!(
                    "{}",
                    json!({"check":"generated, other temperature and seed","prompt":length,"same_records":equal})
                );
            }
            // Plain steps for each token of a long prompt take minutes and add nothing.
            if length == LENGTHS[2] {
                continue;
            }

            let whole: Vec<u32> = prompt.iter().chain(&scored.ids).copied().collect();
            let mut settings = overrides.clone();
            settings["max_tokens"] = json!(1);
            let read = json!({"lwie_prompt_logprobs":true,"overrides":settings});
            let again = ask(&mut engine, &read, &whole)?;
            failures.columns(&name, &again);
            let exact = ["ids", "logprob", "rank", "entropy", "margin"].map(|key| {
                let own = if key == "ids" { "id" } else { key };
                tail(&again, key, scored.ids.len()) == written(&scored, own)
            });
            let odds = tail(&again, "logprob", scored.ids.len());
            let mut apart: Vec<f64> = odds
                .iter()
                .zip(written(&scored, "logprob"))
                .map(|(a, b)| {
                    let number = |v: &Value| v.as_f64().unwrap_or(f64::NAN);
                    (number(a) - number(&b)).abs()
                })
                .collect();
            apart.sort_by(f64::total_cmp);
            let (median, most) = (apart[apart.len() / 2], apart[apart.len() - 1]);
            // Passes of up to 16 positions leave the bits of plain steps.
            let near = if length == LENGTHS[0] {
                exact == [true; 5]
            } else {
                exact[0] && median <= NEAR[0] && most <= NEAR[1]
            };
            failures.check(near, || {
                format!("{name}: read again {median} and at most {most} nats apart")
            });
            println!(
                "{}",
                json!({"check":"read again","prompt":length,"kind":kind,"tokens":apart.len(),"median_nats":median,
                    "most_nats":most,"equal":exact == [true; 5],"near":near})
            );
            if length == LENGTHS[0] {
                let other = json!({"temperature":1.3,"seed":99,"max_tokens":1});
                let other = json!({"lwie_prompt_logprobs":true,"overrides":other});
                let other = ask(&mut engine, &other, &whole)?;
                let equal = other.stats["prompt_logprobs"] == again.stats["prompt_logprobs"];
                failures.check(equal, || {
                    format!(
                        "{name}: other values of the read tokens at another temperature and seed"
                    )
                });
                println!(
                    "{}",
                    json!({"check":"read, other temperature and seed","prompt":length,"kind":kind,"same_values":equal})
                );
            }
            // Reading resets the session, so this one starts at its first token.
            let after = ask(&mut engine, &request, &prompt)?;
            let ordinary = failures.ordinary(&format!("{name}, read"), &before, &after, false);
            println!(
                "{}",
                json!({"check":"after reading","prompt":length,"kind":kind,"request_after":ordinary})
            );
        }
    }

    let tool = json!([{"type":"function","function":{"name":"weather","description":"The weather of a city now",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]);
    let question = |text: &str| json!([{"role":"user","content":text}]);
    let chats = [
        (
            "chat",
            json!({"messages":question("What is 17 times 23?"),"overrides":{"max_tokens":400}}),
        ),
        (
            "format",
            json!({"messages":question("Give the name and the population of three cities as JSON."),
                "response_format":{"type":"json_object"},"overrides":{"max_tokens":200,"enable_thinking":false}}),
        ),
        (
            "tool",
            json!({"messages":question("What is the weather in Madrid? Use the tool."),"tools":tool,
                "overrides":{"max_tokens":400}}),
        ),
    ];
    for (name, request) in chats {
        ask(&mut engine, &request, &[])?;
        let before = ask(&mut engine, &request, &[])?;
        let scored = ask(&mut engine, &with(&request, scores()), &[])?;
        let both = with(&scores(), json!({"lwie_prompt_logprobs":true}));
        let both = ask(&mut engine, &with(&request, both), &[])?;
        let after = ask(&mut engine, &request, &[])?;
        let equal = failures.same(name, &before, &scored);
        let sound = failures.records(name, &scored)
            & failures.records(&format!("{name}, read too"), &both)
            & failures.columns(name, &both);
        let ruled = json!(name == "format");
        let rule = [&scored, &both].map(|r| r.stats["sampling"]["rule"] == ruled);
        failures.check(rule == [true; 2], || format!("{name}: a wrong rule"));
        if ruled == true && both.stats["finish_reason"] == "stop" {
            let answer = serde_json::from_slice::<Value>(&both.bytes);
            failures.check(answer.is_ok_and(|v| v.is_object()), || {
                format!("{name}: the reply does not keep to the format")
            });
        }
        // Each phase once, in the order in which the reply goes through them.
        let mut phases = written(&scored, "phase");
        phases.dedup();
        let calls = scored.stats["tool_calls"].as_array().map_or(0, Vec::len);
        let called = phases.contains(&json!("tool_call"));
        let thinks = phases.first() == Some(&json!("thinking"));
        failures.check(thinks != (ruled == true) && (calls == 0 || called), || {
            format!("{name}: phases {phases:?} with {calls} calls")
        });
        let ordinary = failures.ordinary(name, &before, &after, true);
        // Reading the prompt in plain steps can turn a near tie, so this one is not required.
        let read = both.ids == before.ids;
        println!(
            "{}",
            json!({"check":name,"tokens":scored.ids.len(),"same_reply":equal,"records":sound,"phases":phases,
                "calls":calls,"request_after":ordinary,"same_reply_after_reading":read})
        );
    }
    engine.eject();
    println!("{}", json!({"failures":failures.0}));
    if failures.0.is_empty() {
        Ok(())
    } else {
        Err(failures.0.join("\n").into())
    }
}
