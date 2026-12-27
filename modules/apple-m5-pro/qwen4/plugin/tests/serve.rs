//! Requests against an engine that replays a script, as the host sees them.

use compute::output::penalties::Penalties;
use compute::tokenizer::{Tokenizer, IM_END, THINK_END, TOOL_CALL, TOOL_CALL_END};
use lwie_module_api::{Result, CONTEXT_EXCEEDED};
use lwie_module_qwen4::serve::{run, Engine, Sampling};
use serde_json::{json, Value};

mod vocabulary;

/// Gives the tokens of `script` in passes of `width`, as a speculation loop does, and
/// stops the pass at the token that is refused.
struct Script {
    script: Vec<u32>,
    width: usize,
    capacity: usize,
    /// The requests that reached the engine.
    seen: Vec<(Vec<u32>, Sampling, usize)>,
    /// What the last one said about the next prompts.
    stable: Vec<usize>,
}

impl Engine for Script {
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn generate(
        &mut self,
        prompt: &[u32],
        stable: &[usize],
        sampling: &Sampling,
        budget: usize,
        deliver: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Value> {
        self.stable = stable.to_vec();
        self.seen.push((prompt.to_vec(), *sampling, budget));
        let mut passes = 0;
        'reply: for pass in self.script.chunks(self.width) {
            passes += 1;
            for &id in pass {
                if !deliver(id) {
                    break 'reply;
                }
            }
        }
        Ok(json!({"speculation":{"passes":passes}}))
    }
}

struct Bench {
    tokenizer: Tokenizer,
    engine: Script,
}

type Reply = (Vec<(u32, String)>, Result<Value>);

impl Bench {
    /// The script is text, with the control tokens it names.
    fn new(script: &str) -> Self {
        let tokenizer = vocabulary::tokenizer(&vocabulary::reduced());
        let controls = [
            ("</think>", THINK_END),
            ("<tool_call>", TOOL_CALL),
            ("</tool_call>", TOOL_CALL_END),
            ("<|im_end|>", IM_END),
        ];
        let mut ids = Vec::new();
        let mut rest = script;
        while !rest.is_empty() {
            if let Some((text, id)) = controls.iter().find(|(text, _)| rest.starts_with(text)) {
                ids.push(*id);
                rest = &rest[text.len()..];
                continue;
            }
            let next = controls
                .iter()
                .filter_map(|(text, _)| rest.find(text))
                .min();
            let (text, after) = rest.split_at(next.unwrap_or(rest.len()));
            // One token for each byte: the reduced vocabulary has all of them.
            for byte in text.bytes() {
                let id = (0..256).find(|&id| tokenizer.bytes(id) == Some(&[byte][..]));
                ids.push(id.unwrap());
            }
            rest = after;
        }
        let engine = Script {
            script: ids,
            width: 1,
            capacity: 4096,
            seen: Vec::new(),
            stable: Vec::new(),
        };
        Self { tokenizer, engine }
    }

    fn run_until(&mut self, request: &Value, ids: &[u32], cancel: usize) -> Reply {
        let mut out = Vec::new();
        let result = run(
            &mut self.engine,
            &self.tokenizer,
            request,
            ids,
            &mut |id, bytes| {
                out.push((id, String::from_utf8_lossy(bytes).into_owned()));
                out.len() != cancel
            },
        );
        // A time, the one part of a result that no two equal requests share.
        let result = result.map(|mut result| {
            // Null answers a request that only checks settings.
            if let Some(fields) = result.as_object_mut() {
                let time = fields.remove("prepare_ms").unwrap();
                assert!(time.as_f64().unwrap() >= 0.0);
            }
            result
        });
        (out, result)
    }

    fn run(&mut self, request: &Value) -> (String, Value) {
        let (out, result) = self.run_until(request, &[], 0);
        (
            out.into_iter().map(|token| token.1).collect(),
            result.unwrap(),
        )
    }
}

/// The settings that the host resolves from the profile, with `changes` on top.
fn generation(changes: Value) -> Value {
    let profile: Value =
        serde_json::from_str(include_str!("../../../../../profiles/qwen4-35b-a3b.json")).unwrap();
    let mut settings = profile["settings"].clone();
    for (name, value) in changes.as_object().unwrap() {
        settings[name] = value.clone();
    }
    settings
}

fn chat(changes: Value) -> Value {
    json!({"generation":generation(changes),"messages":[{"role":"user","content":"Hi."}]})
}

fn with_tools(changes: Value) -> Value {
    let mut request = chat(changes);
    request["tools"] = json!([{"type":"function","function":{"name":"ping","parameters":{"properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]);
    request
}

const CALL: &str = "<tool_call>\n<function=ping>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>";

#[test]
fn a_host_that_asks_gets_a_mark_before_the_reasoning() {
    let marked = |changes: Value, ask: bool| {
        let mut request = chat(changes);
        request["mark_reasoning"] = json!(ask);
        Bench::new("Why.</think>Yes.<|im_end|>").run(&request).0
    };
    assert_eq!(marked(json!({}), true), "<think>Why.</think>Yes.");
    assert_eq!(marked(json!({}), false), "Why.</think>Yes.");
    // The prompt has closed the reasoning.
    let off = json!({"enable_thinking":false});
    assert_eq!(marked(off, true), "Why.</think>Yes.");
}

#[test]
fn a_chat_reaches_the_engine_with_the_launch_settings() {
    let mut bench = Bench::new("Why.</think>Yes.<|im_end|>never");
    let (text, result) = bench.run(&chat(json!({})));
    assert_eq!(text, "Why.</think>Yes.");
    assert_eq!(result["finish_reason"], "stop");
    assert_eq!(result["completion_tokens"], 10);
    assert_eq!(result["prompt_tokens"], 24);
    assert_eq!(result["cached_tokens"], 0);
    assert_eq!(result["speculation"]["passes"], 10);
    assert!(result.get("tool_calls").is_none());
    let (prompt, sampling, _) = &bench.engine.seen[0];
    assert_eq!(prompt.len(), 24);
    assert_eq!(result["seed"], sampling.seed);
    let launch = Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        penalties: Penalties::NONE,
        min_p: 0.0,
        seed: sampling.seed,
        repeatable: false,
    };
    assert_eq!(*sampling, launch);
    let budget = &bench.engine.seen[0].2;
    // Without a limit of its own a reply may use all the context, as in the launch.
    assert_eq!(*budget, 4096 - 24 + 1);
}

#[test]
fn a_request_without_a_seed_draws_one_and_reports_it() {
    let mut bench = Bench::new("a<|im_end|>");
    let mut seed = |request: &Value| {
        let reported = bench.run(request).1["seed"].clone();
        let sampling = bench.engine.seen.last().unwrap().1;
        assert_eq!(reported, sampling.seed);
        (sampling.seed, sampling.repeatable)
    };
    let (open, mut chosen) = (chat(json!({})), chat(json!({"seed":u64::MAX})));
    let (one, other) = (seed(&open), seed(&open));
    assert_ne!(one.0, other.0);
    assert!(!one.1 && !other.1);
    chosen["seeded"] = json!(true);
    assert_eq!(seed(&chosen), (u64::MAX, true));
    assert_eq!(seed(&chosen), (u64::MAX, true));
    // A profile's own seed starts the draws, and does not make the reply repeat.
    chosen["seeded"] = json!(false);
    assert_eq!(seed(&chosen), (u64::MAX, false));
}

#[test]
fn text_and_ids_are_prompts_too() {
    let mut bench = Bench::new("a<|im_end|>");
    let text = json!({"generation":generation(json!({"seed":3})),"prompt":"Hi."});
    let from_text = bench.run(&text).1;
    let ids = bench.engine.seen[0].0.clone();
    let settings = json!({"generation":generation(json!({"seed":3}))});
    let (_, from_ids) = bench.run_until(&settings, &ids, 0);
    assert_eq!(from_ids.unwrap(), from_text);
    assert_eq!(bench.engine.seen[1].0, ids);
    let (_, error) = bench.run_until(&settings, &[5, 248_320], 0);
    assert!(error.unwrap_err().contains("248320 is outside"));
}

#[test]
fn every_pass_width_gives_the_same_reply() {
    let script = format!("Why.</think>Go. {CALL}{CALL}<|im_end|>past the end");
    for request in [chat, with_tools] {
        for (most, cancel) in [
            (4000, 0),
            (12, 0),
            (40, 0),
            (1, 0),
            (4000, 1),
            (4000, 30),
            (12, 12),
        ] {
            let request = request(json!({"max_tokens":most,"seed":3}));
            let mut bench = Bench::new(&script);
            let (plain, result) = bench.run_until(&request, &[], cancel);
            let mut result = result.unwrap();
            result["speculation"] = Value::Null;
            for width in 2..=16 {
                bench.engine.width = width;
                let (tokens, found) = bench.run_until(&request, &[], cancel);
                let mut found = found.unwrap();
                found["speculation"] = Value::Null;
                assert_eq!((tokens, found), (plain.clone(), result.clone()));
            }
        }
    }
}

#[test]
fn a_reply_ends_for_one_reason() {
    let mut bench = Bench::new("abc<|im_end|>");
    for (most, cancel, reason, count) in [
        (9, 0, "stop", 4),
        (4, 0, "stop", 4),
        (3, 0, "length", 3),
        (9, 2, "cancelled", 2),
        (2, 2, "cancelled", 2),
        (9, 4, "cancelled", 4),
    ] {
        let (tokens, result) = bench.run_until(&chat(json!({"max_tokens":most})), &[], cancel);
        let result = result.unwrap();
        assert_eq!(result["finish_reason"], reason);
        assert_eq!(result["completion_tokens"], count);
        assert_eq!(tokens.len(), count);
    }
    let mut short = Bench::new("abc");
    let (_, result) = short.run_until(&chat(json!({})), &[], 0);
    assert!(result.unwrap_err().contains("before the reply ended"));
}

#[test]
fn calls_are_read_and_withheld() {
    let expected = json!([{"name":"ping","arguments":{"city":"Oslo","days":2}}]);
    let mut bench = Bench::new(&format!("Why.</think>Go. {CALL}<|im_end|>"));
    let (text, result) = bench.run(&with_tools(json!({})));
    assert_eq!(text, "Why.</think>Go. ");
    assert_eq!(result["tool_calls"], expected);
    assert_eq!(result["unparsed_text"], "");
    // Without tools in the request the same tokens are text.
    let (text, _) = bench.run(&chat(json!({})));
    assert_eq!(text, format!("Why.</think>Go. {CALL}"));

    // A call from inside the reasoning closes it for the client, once.
    for end in ["", "</think>", "</think>Done."] {
        let mut bench = Bench::new(&format!("Why.{CALL}{end}<|im_end|>"));
        let (text, result) = bench.run(&with_tools(json!({})));
        assert_eq!(text, format!("Why.</think>{}", end.replace("</think>", "")));
        assert_eq!(result["tool_calls"], expected);
    }
    // With reasoning off there is nothing to close.
    let mut bench = Bench::new(&format!("{CALL}<|im_end|>"));
    let (text, result) = bench.run(&with_tools(json!({"enable_thinking":false})));
    assert_eq!(text, "");
    assert_eq!(result["tool_calls"], expected);
}

#[test]
fn broken_calls_come_back_as_text() {
    let mut bench = Bench::new("</think><tool_call>\n{}</tool_call> ok<|im_end|>");
    let (text, result) = bench.run(&with_tools(json!({})));
    assert_eq!(text, "</think><tool_call>\n{}</tool_call> ok");
    assert_eq!(result["tool_calls"], json!([]));
    let mut bench = Bench::new("</think>a<tool_call>\n<function=ping>");
    let (text, result) = bench.run(&with_tools(json!({"max_tokens":10})));
    assert_eq!(text, "</think>a");
    assert_eq!(result["finish_reason"], "length");
    assert_eq!(result["unparsed_text"], "<tool_call>\n<funct");
    // A marker spelled with ordinary tokens is no call.
    let mut bench = Bench::new("x");
    let mut spelled = Bench::new("<").engine.script;
    spelled.extend(Bench::new("tool_call>").engine.script);
    spelled.push(IM_END);
    bench.engine.script = spelled;
    let (text, _) = bench.run(&with_tools(json!({})));
    assert_eq!(text, "<tool_call>");
}

#[test]
fn what_the_module_cannot_do_is_refused_before_the_engine() {
    let mut bench = Bench::new("a<|im_end|>");
    for (request, needle) in [
        (
            chat(json!({"presence_penalty":2.5})),
            "presence_penalty is 2.5",
        ),
        (
            chat(json!({"frequency_penalty":-3})),
            "frequency_penalty is -3",
        ),
        (chat(json!({"repeat_penalty":0})), "repetition_penalty is 0"),
        (chat(json!({"max_tokens":0})), "max_tokens"),
        (
            json!({"generation":generation(json!({}))}),
            "Supply messages",
        ),
        (
            json!({"generation":generation(json!({})),"messages":[{"role":"user","content":[{"type":"image_url"}]}]}),
            "text only",
        ),
    ] {
        let error = bench.run_until(&request, &[], 0).1.unwrap_err();
        assert!(error.contains(needle), "{error}");
    }
    bench.engine.capacity = 23;
    let error = bench.run_until(&chat(json!({})), &[], 0).1.unwrap_err();
    assert!(error.starts_with(CONTEXT_EXCEEDED), "{error}");
    assert!(bench.engine.seen.is_empty());

    // The host checks settings without a prompt.
    let check = |changes| json!({"validate":true,"generation":generation(changes)});
    assert_eq!(
        bench.run_until(&check(json!({})), &[], 0).1,
        Ok(Value::Null)
    );
    assert!(bench
        .run_until(&check(json!({"repeat_penalty":-1})), &[], 0)
        .1
        .is_err());
}
