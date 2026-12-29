//! Requests against an engine that replays a script, as the host sees them.

use compute::output::{penalties::Penalties, Rule};
use compute::tokenizer::{Tokenizer, IM_END, THINK_END, TOOL_CALL, TOOL_CALL_END};
use lwie_module_api::{Fault, FaultKind, Result, CONTEXT_EXCEEDED};
use lwie_module_qwen4::serve::{count, run, Engine, Grammars, Sampling};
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
    /// The prompt and the reply, but for its last token, which no pass has read, and for
    /// those that the next prompt cannot repeat.
    text: Vec<u32>,
}

impl Engine for Script {
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn text(&self) -> &[u32] {
        &self.text
    }
    fn generate(
        &mut self,
        prompt: &[u32],
        stable: &[usize],
        sampling: &Sampling,
        budget: usize,
        mut rule: Option<&mut dyn Rule>,
        deliver: &mut dyn FnMut(u32) -> bool,
        lasts: &dyn Fn(&[u32]) -> usize,
    ) -> Result<Value> {
        self.stable = stable.to_vec();
        self.seen.push((prompt.to_vec(), *sampling, budget));
        let mut passes = 0;
        self.text = prompt.to_vec();
        let mut last = None;
        'reply: for pass in self.script.chunks(self.width) {
            passes += 1;
            for &id in pass {
                if let Some(rule) = &mut rule {
                    let reply: Vec<_> = self.text[prompt.len()..]
                        .iter()
                        .copied()
                        .chain(last)
                        .collect();
                    let admitted = rule.admitted(&reply).unwrap();
                    if admitted.is_some_and(|words| words[id as usize / 32] >> (id % 32) & 1 == 0) {
                        return Err(Fault::internal(format!(
                            "The rule refuses token {}",
                            reply.len()
                        )));
                    }
                }
                self.text.extend(last.replace(id));
                if !deliver(id) {
                    break 'reply;
                }
            }
        }
        let whole: Vec<_> = self.text.iter().copied().chain(last).collect();
        self.text.truncate(lasts(&whole));
        Ok(json!({"speculation":{"passes":passes}}))
    }
}

struct Bench {
    tokenizer: Tokenizer,
    grammars: Grammars,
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
            text: Vec::new(),
        };
        Self {
            tokenizer,
            grammars: Grammars::default(),
            engine,
        }
    }

    fn run_until(&mut self, request: &Value, ids: &[u32], cancel: usize) -> Reply {
        let mut out = Vec::new();
        let result = run(
            &mut self.engine,
            &self.tokenizer,
            &self.grammars,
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
fn a_count_is_what_the_engine_would_read() {
    let mut bench = Bench::new("Why.</think>Yes.<|im_end|>");
    let off = json!({"enable_thinking":false});
    let text = json!({"generation":generation(json!({})),"prompt":"Hi."});
    for request in [chat(json!({})), chat(off), with_tools(json!({})), text] {
        let counted = count(&bench.tokenizer, &request).unwrap();
        assert_eq!(bench.run(&request).1["prompt_tokens"], counted);
    }
    assert!(count(&bench.tokenizer, &json!({"messages":[]})).is_err());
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

/// The second turn of a conversation whose first reply is `script`, one token for each byte.
/// Gives the text that the engine held before it, the prompt and the stable positions that
/// reached the engine, and those of an engine that held nothing.
fn second_turn(
    script: &str,
    changes: Value,
    reply: Value,
    capacity: usize,
) -> [(Vec<u32>, Vec<usize>); 3] {
    let mut bench = Bench::new(script);
    bench.engine.capacity = capacity;
    bench.run(&chat(json!({})));
    let held = std::mem::take(&mut bench.engine.text);
    let mut next = chat(changes);
    next["seeded"] = json!(next["generation"]["seed"].is_u64());
    let messages = next["messages"].as_array_mut().unwrap();
    messages.extend([reply, json!({"role":"user","content":"Hi."})]);
    let mut turn = |text: &[u32]| {
        bench.engine.text = text.to_vec();
        bench.run(&next);
        let prompt = bench.engine.seen.last().unwrap().0.clone();
        (prompt, bench.engine.stable.clone())
    };
    let own = turn(&[]);
    let sent = turn(&held);
    [(held, Vec::new()), sent, own]
}

fn said(thought: &str, content: &str) -> Value {
    json!({"role":"assistant","reasoning_content":thought,"content":content})
}

#[test]
fn a_reply_that_comes_back_as_text_keeps_the_tokens_that_the_model_wrote() {
    let script = "The user.</think>The user — é.<|im_end|>";
    let reply = said("The user.", "The user — é.");
    let [(held, _), (sent, stable), (own, places)] =
        second_turn(script, json!({}), reply.clone(), 4096);
    assert!(!own.starts_with(&held) && sent.starts_with(&held));
    let new = sent.len() - held.len();
    assert_eq!(sent[held.len()..], own[own.len() - new..]);
    // The end of the last query is behind the reply, and moves with it.
    assert_eq!(stable.len(), places.len());
    assert_eq!(sent.len() - stable[0], own.len() - places[0]);

    // With a seed, or without room for the longer prompt, the text gives its own tokens.
    let seeded = second_turn(script, json!({"seed":3}), reply.clone(), 4096);
    assert_eq!(seeded[1], seeded[2]);
    let full = second_turn(script, json!({}), reply.clone(), sent.len() - 1);
    assert_eq!(full[1], full[2]);
    let fits = second_turn(script, json!({}), reply, sent.len());
    assert_eq!(fits[1], (sent, stable));
}

#[test]
fn a_text_that_differs_in_a_byte_does_not_go_on_from_the_end() {
    let parts = |script: &str, thought: &str, content: &str| {
        let [(held, _), sent, own] = second_turn(script, json!({}), said(thought, content), 4096);
        // Whatever tokens the prompt takes, it spells the text of the client.
        let tokenizer = vocabulary::tokenizer(&vocabulary::reduced());
        let spelled = |tokens: &[u32]| -> Vec<u8> {
            let bytes = tokens.iter().map(|&id| tokenizer.bytes(id).unwrap());
            bytes.flatten().copied().collect()
        };
        assert_eq!(spelled(&sent.0), spelled(&own.0));
        let control = |tokens: &[u32]| -> Vec<u32> {
            let ids = tokens.iter().copied();
            ids.filter(|&id| tokenizer.text(id).is_none()).collect()
        };
        assert_eq!(control(&sent.0), control(&own.0));
        !sent.0.starts_with(&held)
    };
    let script = "Why.</think>The user.<|im_end|>";
    assert!(!parts(script, "Why.", "The user."));
    assert!(parts(script, "Why.", "The user!"));
    assert!(parts(script, "why.", "The user."));
    assert!(parts(script, "", "The user."));
    assert!(parts(script, "Why.", "The user"));
    // The template trims both parts, so the prompt lacks what the model wrote around them.
    assert!(parts(
        "Why.</think>\n\nThe user.<|im_end|>",
        "Why.",
        "\n\nThe user."
    ));
    // A control token is not the text that spells it.
    let quoted = "Why.</think>The <tool_call> user.<|im_end|>";
    assert!(parts(quoted, "Why.", "The <tool_call> user."));
}

/// The next prompt has the reply without the white space at its end, where a limit can cut it.
#[test]
fn a_reply_that_ends_in_white_space_is_repeated_up_to_it() {
    for (script, thought, content, left) in [
        ("Go on;\n    ", "Go on;", "", "Go on;"),
        ("Go on; \t\n", "Go on;", "", "Go on;"),
        ("Why.</think>Go on;\n  ", "Why.", "Go on;", "Go on;"),
        ("Why.</think>\n\n", "Why.", "", "</think>"),
        // The walk stops at the prompt.
        ("\n  ", "", "", "<think>"),
        // A turn that ends by itself can end so too.
        ("Why.</think>Go on.\n<|im_end|>", "Why.", "Go on.", "Go on."),
        // Only the last token is white, and no pass has read it.
        ("Go on; ", "Go on;", "", "Go on;"),
        // White space inside the reply stays.
        ("Go on;\nx", "Go on;\nx", "", ";\n"),
    ] {
        let mut bench = Bench::new(script);
        let tokens = bench.engine.script.len();
        bench.run(&chat(json!({"max_tokens":tokens})));
        let held = bench.engine.text.clone();
        let mut spelled = Vec::new();
        for &id in &held {
            spelled.extend(bench.tokenizer.bytes(id).unwrap());
        }
        assert!(spelled.ends_with(left.as_bytes()), "{script:?}");
        let mut next = chat(json!({}));
        let messages = next["messages"].as_array_mut().unwrap();
        messages.extend([
            said(thought, content),
            json!({"role":"user","content":"Hi."}),
        ]);
        bench.run_until(&next, &[], 1).1.ok();
        let sent = &bench.engine.seen.last().unwrap().0;
        assert!(sent.starts_with(&held), "{script:?}");
    }
    // A text that is no chat goes on as it is.
    let mut bench = Bench::new("a \n  ");
    let tokens = bench.engine.script.len();
    let text = json!({"generation":generation(json!({"max_tokens":tokens})),"prompt":"Hi."});
    bench.run(&text);
    let prompt = bench.engine.seen[0].0.len();
    assert_eq!(bench.engine.text.len(), prompt + tokens - 1);
}

/// A limit can end a reply between the two bytes of a character. The client then has a
/// replacement character, or nothing, where the engine has the first byte.
#[test]
fn a_reply_that_ends_inside_a_character_is_not_the_text_that_comes_back() {
    let script = "Why.</think>The user é";
    let mut bench = Bench::new(script);
    let whole = bench.engine.script.clone();
    // The last token is never read, so the engine holds the first byte of the last character.
    let request = |reply: Value| {
        let mut next = chat(json!({}));
        next["messages"]
            .as_array_mut()
            .unwrap()
            .extend([reply, json!({"role":"user","content":"Hi."})]);
        next
    };
    bench.run(&chat(json!({"max_tokens":whole.len()})));
    let held = bench.engine.text.clone();
    assert_eq!(held.last(), Some(&whole[whole.len() - 2]));
    let mut sent = |content: &str| {
        bench.engine.text = held.clone();
        let _ = bench.run_until(&request(said("Why.", content)), &[], 1);
        bench.engine.seen.last().unwrap().0.starts_with(&held)
    };
    assert!(!sent("The user \u{fffd}"));
    assert!(!sent("The user "));
    // The whole character is one token of the prompt, and the engine is inside it.
    assert!(!sent("The user é"));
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
    assert!(error.unwrap_err().message.contains("248320 is outside"));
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
    assert!(result
        .unwrap_err()
        .message
        .contains("before the reply ended"));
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
        assert!(error.message.contains(needle), "{error}");
        assert_eq!(error.kind, FaultKind::Invalid, "{error}");
    }
    bench.engine.capacity = 23;
    let error = bench.run_until(&chat(json!({})), &[], 0).1.unwrap_err();
    assert!(error.message.starts_with(CONTEXT_EXCEEDED), "{error}");
    assert_eq!(error.kind, FaultKind::Context);
    assert!(bench.engine.seen.is_empty());

    // The host checks the same settings without a request.
    assert!(Sampling::check(&generation(json!({}))).is_ok());
    assert!(Sampling::check(&generation(json!({"repeat_penalty":-1}))).is_err());
}

#[test]
fn a_reply_keeps_to_the_declared_format() {
    let format = json!({"type":"json_schema","json_schema":{"strict":true,"schema":{
        "type":"object","additionalProperties":false,"required":["a"],"properties":{"a":{"type":"integer"}}}}});
    let mut request = chat(json!({}));
    request["response_format"] = format;
    let mut good = Bench::new("Why {x}.</think>\n\n{\"a\": 7}<|im_end|>");
    assert!(good.run(&request).0.ends_with("{\"a\": 7}"));
    for script in [
        "Why.</think>\n\n{\"a\": \"",
        "Why.<|im_end|>",
        "Why.</think>\n\n{\"a\": 7}x",
    ] {
        let (_, result) = Bench::new(script).run_until(&request, &[], 0);
        assert!(result.unwrap_err().message.contains("refuses"), "{script}");
    }
    request["generation"]["enable_thinking"] = json!(false);
    assert_eq!(
        Bench::new("{\"a\": 7}<|im_end|>").run(&request).0,
        "{\"a\": 7}"
    );
}

#[test]
fn a_required_call_keeps_the_text_of_its_arguments() {
    let mut request = with_tools(json!({"enable_thinking":false}));
    request["tools"][0]["function"]["parameters"] =
        json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]});
    let name = request["tools"][0]["function"]["name"]
        .as_str()
        .unwrap()
        .to_owned();
    // Only a grammar makes the text inside a line certain not to end the value.
    let call = format!("<tool_call>\n<function={name}>\n<parameter=path>\na</parameter>b\n</parameter>\n</function>\n</tool_call><|im_end|>");
    let mut bench = Bench::new(&call);
    assert_eq!(bench.run(&request).1["tool_calls"], json!([]));
    request["tool_choice"] = json!("required");
    let calls = bench.run(&request).1["tool_calls"].clone();
    assert_eq!(
        calls,
        json!([{"name":name,"arguments":{"path":"a</parameter>b"}}])
    );
    assert!(Bench::new("Hello").run_until(&request, &[], 0).1.is_err());
}
