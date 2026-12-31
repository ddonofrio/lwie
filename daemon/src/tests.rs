use super::*;
use lwie::service::{Access, Auth};
use serde_json::json;
use std::sync::atomic::{AtomicU64, Ordering};
#[test]
fn check_key_only_for_protected_routes() {
    let policy = Auth {
        enabled: true,
        models: false,
        ..Default::default()
    };
    assert!(authorized(&policy, Access::Models, Some("demo"), None));
    assert!(!authorized(&policy, Access::Management, Some("demo"), None));
    assert!(!authorized(
        &policy,
        Access::Inference,
        Some("demo"),
        Some("other")
    ));
    assert!(authorized(
        &policy,
        Access::Inference,
        Some("demo"),
        Some("demo")
    ));
}
#[test]
fn a_model_announces_the_context_that_it_holds() {
    let mut config = json!({"profile":"a","settings":{"context":131072}});
    assert_eq!(crate::http::describe(&config)["context_length"], 131072);
    config["device"] = json!({"context":131056});
    let model = crate::http::describe(&config);
    assert_eq!(
        [&model["context_length"], &model["max_model_len"]],
        [131056, 131056]
    );
}
#[test]
fn decoding_accepts_partial_utf8() {
    let mut buf = Vec::new();
    assert_eq!(worker::decode(&mut buf, &[0xe2]), "");
    assert_eq!(worker::decode(&mut buf, &[0x82, 0xac, b'!']), "€!");
    assert_eq!(worker::decode(&mut buf, &[0xff]), "�");
}
#[test]
fn translate_chat_options_and_text_parts() {
    let mut body = json!({"model":"sample","messages":[{"role":"user","content":[{"type":"text","text":"Hola"}]}],
 "max_completion_tokens":33,"temperature":0.2,"chat_template_kwargs":{"enable_thinking":false}});
    let (request, ids) = http::translate(&mut body, true).unwrap();
    assert!(ids.is_empty());
    assert_eq!(request["messages"][0]["content"], "Hola");
    assert_eq!(
        request["overrides"],
        json!({"max_tokens":33,"temperature":0.2,"enable_thinking":false})
    );
}
#[test]
fn raw_completion_preserves_ids_and_rejects_bad_options() {
    let mut body = json!({"prompt":[1,2,3],"top_k":8});
    let (request, ids) = http::translate(&mut body, false).unwrap();
    assert_eq!(ids, vec![1, 2, 3]);
    assert_eq!(request["overrides"]["top_k"], 8);
    for mut invalid in [
        json!({"prompt":[-1]}),
        json!({"prompt":"text","n":2}),
        json!({"prompt":"text","stream":"yes"}),
        json!({"prompt":"text","max_tokens":0}),
    ] {
        assert!(http::translate(&mut invalid, false).is_err());
    }
}
#[test]
fn translate_tools_and_tool_history() {
    let tool = json!({"type":"function","function":{"name":"read","parameters":{"type":"object"}}});
    let mut body = json!({"messages":[
        {"role":"user","content":"Read a"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"read","arguments":"{\"path\":\"a\"}"}}]},
        {"role":"tool","tool_call_id":"c","content":[{"type":"text","text":"body"}]}],
        "tools":[tool.clone()],"tool_choice":"auto"});
    let (request, _) = http::translate(&mut body, true).unwrap();
    assert_eq!(request["tools"], json!([tool]));
    assert_eq!(
        request["messages"][1]["tool_calls"][0]["function"]["arguments"],
        json!({"path":"a"})
    );
    assert_eq!(request["messages"][2]["content"], "body");
    let mut none = json!({"messages":[{"role":"user","content":"x"}],"tools":[tool.clone()],"tool_choice":"none"});
    assert!(http::translate(&mut none, true)
        .unwrap()
        .0
        .get("tools")
        .is_none());
    for mut invalid in [
        json!({"messages":[{"role":"user","content":"x"}],"tools":[tool.clone()],"tool_choice":"some"}),
        json!({"messages":[{"role":"user","content":"x"}],"tools":[tool.clone()],"tool_choice":{"type":"function","function":{"name":"write"}}}),
        json!({"messages":[{"role":"user","content":"x"}],"tool_choice":"required"}),
        json!({"messages":[{"role":"user","content":"x"}],"tools":[],"tool_choice":"required"}),
        json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"web_search"}]}),
        json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{}}]}),
        json!({"messages":["x"]}),
        json!({"messages":[{"role":"user","content":7}]}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url"}]}]}),
        json!({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"grammar"}}),
        json!({"messages":[{"role":"user","content":"x"}],"response_format":"text"}),
        json!({"messages":[{"role":"user","content":"x"}],"logit_bias":{"5":1}}),
        json!({"messages":[{"role":"user","content":"x"}],"best_of":2}),
        json!({"messages":[{"role":"user","content":"x"}],"stop":[""]}),
        json!({"messages":[{"role":"user","content":"x"}],"functions":[{"name":"f"}]}),
    ] {
        assert!(http::translate(&mut invalid, true).is_err(), "{invalid}");
    }
}
/// The three formats of a client reach the module in one form.
#[test]
fn a_declared_output_reaches_the_module() {
    let messages = json!([{"role":"user","content":"x"}]);
    let schema = json!({"type":"object","properties":{"a":{"type":"integer"}}});
    let format =
        json!({"type":"json_schema","json_schema":{"name":"n","strict":true,"schema":schema}});
    let named = json!({"type":"function","function":{"name":"read"}});
    let tool =
        json!({"type":"function","function":{"name":"read","parameters":schema,"strict":true}});
    let chat = json!({"messages":messages,"response_format":format,"tools":[tool],"tool_choice":named,"parallel_tool_calls":false});
    let mut typed = json!({"input":"x","text":{"format":{"type":"json_schema","name":"n","strict":true,"schema":schema}},
        "tools":[{"type":"function","name":"read","parameters":schema,"strict":true}],
        "tool_choice":{"type":"function","name":"read"},"parallel_tool_calls":false});
    responses::translate(&mut typed).unwrap();
    let anthropic = json!({"messages":messages,"output_config":{"format":{"type":"json_schema","schema":schema}},
        "tools":[{"name":"read","input_schema":schema,"strict":true}],
        "tool_choice":{"type":"tool","name":"read","disable_parallel_tool_use":true}});
    let mut names = vec!["n", "n", "output"].into_iter();
    for mut body in [chat, typed, messages::translate(&anthropic).unwrap()] {
        let (request, _) = http::translate(&mut body, true).unwrap();
        let own = &request["response_format"]["json_schema"];
        assert_eq!(own["name"], names.next().unwrap());
        assert_eq!((&own["schema"], &own["strict"]), (&schema, &json!(true)));
        assert_eq!(request["tools"], json!([tool]));
        assert_eq!(request["tool_choice"], named);
        assert_eq!(request["parallel_tool_calls"], false);
    }
    let mut body = json!({"input":"x","text":{"format":{"type":"json_object"}}});
    responses::translate(&mut body).unwrap();
    let (request, _) = http::translate(&mut body, true).unwrap();
    assert_eq!(request["response_format"], json!({"type":"json_object"}));
    for text in [json!("plain"), json!(1), json!([])] {
        assert!(responses::translate(&mut json!({"input":"x","text":text})).is_err());
    }
    let mut text = json!({"prompt":"x","response_format":{"type":"json_object"}});
    assert!(http::translate(&mut text, false).is_err());
}
/// What a client of vLLM or Splash may send without a wish to change anything.
#[test]
fn neutral_and_older_forms_are_accepted() {
    let mut body = json!({"messages":[
            {"role":"system"},
            {"role":"user","content":[{"type":"input_text","text":"a"},{"type":"output_text","text":"b"},{"type":"refusal","refusal":"c"}]},
            {"role":"assistant","content":null,"tool_calls":[{"function":{"name":"read","arguments":"{\"path\":"}},{"function":{"name":"read","arguments":"[1]"}}]},
            {"role":"tool","content":null}],
        "tools":[{"function":{"name":"read"}}],"logit_bias":{},"response_format":{"type":"text"},"best_of":1,"logprobs":false,
        "max_tokens":0,"max_completion_tokens":9,"repetition_penalty":1.1,"stop":"x".repeat(5000)});
    let (request, _) = http::translate(&mut body, true).unwrap();
    let messages = &request["messages"];
    assert_eq!(
        (&messages[0]["content"], &messages[1]["content"]),
        (&json!(""), &json!("abc"))
    );
    // The module decides about calls whose arguments are no object.
    let calls = &messages[2]["tool_calls"];
    assert_eq!(calls[0]["function"]["arguments"], "{\"path\":");
    assert_eq!(calls[1]["function"]["arguments"], "[1]");
    assert_eq!(messages[3]["content"], "");
    assert_eq!(
        request["overrides"],
        json!({"max_tokens":9,"repeat_penalty":1.1})
    );
}
#[test]
fn reasoning_ends_at_its_mark_however_the_text_is_cut() {
    use reasoning::{Piece, Split};
    let text = "a < b</thé</think>\n\nYes\n</think>";
    for size in 1..=text.len() {
        let mut split = Split::default();
        split.open();
        let mut whole = Piece::default();
        let mut rest = text;
        while !rest.is_empty() {
            let cut = (size..=rest.len()).find(|&at| rest.is_char_boundary(at));
            let (piece, after) = rest.split_at(cut.unwrap_or(rest.len()));
            whole.add(split.token(piece));
            rest = after;
        }
        whole.add(split.end(""));
        assert_eq!(whole.reasoning, "a < b</thé", "{size}");
        assert_eq!(whole.answer, "Yes\n</think>", "{size}");
    }
    // Without the mark at the start of the reply the text stays whole.
    assert_eq!(Split::default().token("a</think>b").answer, "a</think>b");
    // A reply that ends inside its reasoning keeps what was held back.
    let mut split = Split::default();
    split.open();
    assert_eq!(split.token("a</th").reasoning, "a");
    assert_eq!(split.end("").reasoning, "</th");
    assert_eq!(split.tokens, 1);
}
#[test]
fn generated_calls_use_string_arguments() {
    let stats =
        json!({"tool_calls":[{"name":"a","arguments":{"x":1}},{"name":"b","arguments":{}}]});
    let calls = http::generated_calls(&stats, "id", true);
    assert_eq!(calls[0]["function"]["arguments"], "{\"x\":1}");
    assert_eq!(calls[1]["id"], "call_id_1");
    assert_eq!(http::generated_calls(&stats, "id", false).len(), 1);
}
#[test]
fn responses_items_become_chat_messages() {
    let mut body = json!({"instructions":"s","tools":[{"type":"function","name":"read","parameters":{"type":"object"}}],
        "input":[{"role":"user","content":"Read a"},
        {"type":"reasoning","summary":[]},
        {"type":"function_call","call_id":"c1","name":"read","arguments":"{}"},
        {"type":"function_call","call_id":"c2","name":"read","arguments":"{}"},
        {"type":"function_call_output","call_id":"c1","output":"one"},
        {"type":"function_call_output","call_id":"c2","output":[{"type":"input_text","text":"two"}]}]});
    responses::translate(&mut body).unwrap();
    assert_eq!(body["tools"][0]["function"]["name"], "read");
    let m = &body["messages"];
    assert_eq!(m.as_array().unwrap().len(), 5);
    assert_eq!(m[2]["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(
        (m[3]["role"].as_str(), m[4]["content"].as_str()),
        (Some("tool"), Some("two"))
    );
    let mut other = json!({"input":[{"type":"web_search_call"}]});
    assert!(responses::translate(&mut other).is_err());
}

#[test]
fn messages_become_a_chat_request() {
    let tool = json!({"name":"read","description":"d","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}});
    let body = json!({"max_tokens":9,"temperature":0.5,"top_k":4,"stop_sequences":["x"],"stream":true,
        "system":[{"type":"text","text":"x-anthropic-billing-header: cch=1;"},{"type":"text","text":"Be"},{"type":"text","text":" brief."}],
        "tools":[tool],"tool_choice":{"type":"auto","disable_parallel_tool_use":true},
        "thinking":{"type":"enabled","budget_tokens":2000},"output_config":{"effort":"low"},
        "messages":[{"role":"user","content":"Read a"},
        {"role":"assistant","content":[{"type":"thinking","thinking":"Hm","signature":"lwie"},{"type":"redacted_thinking","data":"z"},
            {"type":"text","text":"Yes"},{"type":"tool_use","id":"t1","name":"read","input":{"path":"a"}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"body"}]},
            {"type":"tool_result","tool_use_id":"t2"},{"type":"text","text":"Go"},{"type":"text","text":" on"}]}]});
    let mut chat = messages::translate(&body).unwrap();
    assert_eq!(chat["parallel_tool_calls"], false);
    assert_eq!(chat["stream"], true);
    let (request, _) = http::translate(&mut chat, true).unwrap();
    assert_eq!(
        request["messages"],
        json!([{"role":"system","content":"Be brief."},{"role":"user","content":"Read a"},
            {"role":"assistant","content":"Yes","reasoning_content":"Hm","tool_calls":[{"id":"t1","type":"function","function":{"name":"read","arguments":{"path":"a"}}}]},
            {"role":"tool","tool_call_id":"t1","content":"body"},{"role":"tool","tool_call_id":"t2","content":""},
            {"role":"user","content":"Go on"}])
    );
    assert_eq!(
        request["tools"],
        json!([{"type":"function","function":{"name":"read","description":"d","parameters":{"type":"object"}}}])
    );
    assert_eq!(
        request["overrides"],
        json!({"max_tokens":9,"temperature":0.5,"top_k":4,"enable_thinking":true})
    );
    assert_eq!(
        (&request["stop"], &request["reasoning_effort"]),
        (&json!(["x"]), &json!("low"))
    );
    // Without a word about thinking there is none.
    let hello = json!([{"role":"user","content":"x"}]);
    let mut chat = messages::translate(&json!({"messages":hello})).unwrap();
    let (request, _) = http::translate(&mut chat, true).unwrap();
    assert_eq!(request["overrides"], json!({"enable_thinking":false}));
    for (key, value) in [
        ("messages", json!([])),
        ("messages", json!([{"role":"assistant","content":"x"}])),
        ("messages", json!([{"role":"system","content":"x"}])),
        (
            "messages",
            json!([{"role":"user","content":[{"type":"image","source":{}}]}]),
        ),
        (
            "messages",
            json!([{"role":"user","content":[{"type":"tool_result"}]}]),
        ),
        (
            "tools",
            json!([{"type":"web_search_20250305","name":"web_search"}]),
        ),
        ("tools", json!([{"input_schema":{}}])),
        ("tool_choice", json!({"type":"some"})),
        ("tool_choice", json!("auto")),
        ("stop_sequences", json!("x")),
        ("stop_sequences", json!(["a", "b", "c", "d", "e"])),
        ("thinking", json!({"type":"much"})),
        ("output_config", json!({"format":{"type":"grammar"}})),
    ] {
        let mut body = json!({"messages":hello,"tools":[]});
        body[key] = value;
        let chat = messages::translate(&body);
        let refused = chat.and_then(|mut chat| http::translate(&mut chat, true));
        assert!(refused.is_err(), "{body}");
    }
}

#[test]
fn reasoning_controls_reach_the_module() {
    let messages = json!([{"role":"user","content":"x"}]);
    for mut body in [
        json!({"messages":messages,"reasoning_effort":"low","preserve_thinking":false}),
        json!({"messages":messages,"chat_template_kwargs":{"reasoning_effort":"low","preserve_thinking":false}}),
    ] {
        let (request, _) = http::translate(&mut body, true).unwrap();
        assert_eq!(request["reasoning_effort"], "low");
        assert_eq!(request["preserve_thinking"], false);
        assert_eq!(request["overrides"], json!({}));
    }
    let mut body = json!({"input":"x","reasoning":{"effort":"xhigh"}});
    responses::translate(&mut body).unwrap();
    let (request, _) = http::translate(&mut body, true).unwrap();
    assert_eq!(request["reasoning_effort"], "xhigh");
    let (request, _) = http::translate(&mut json!({"messages":messages}), true).unwrap();
    assert!(request.get("reasoning_effort").is_none());
}

#[test]
fn embedding_inputs_keep_their_shape_and_order() {
    use embeddings::{base64, translate};
    assert_eq!(
        translate(&json!("one")).unwrap(),
        (json!({"input":["one"]}), vec![], 1)
    );
    assert_eq!(
        translate(&json!(["one", "two"])).unwrap(),
        (json!({"input":["one","two"]}), vec![], 2)
    );
    assert_eq!(
        translate(&json!([7, 8, 9])).unwrap(),
        (json!({"lengths":[3]}), vec![7, 8, 9], 1)
    );
    assert_eq!(
        translate(&json!([[7, 8], [9]])).unwrap(),
        (json!({"lengths":[2,1]}), vec![7, 8, 9], 2)
    );
    for bad in [
        json!(null),
        json!(""),
        json!([]),
        json!(["a", ""]),
        json!(["a", 1]),
        json!([1, "a"]),
        json!([[1], []]),
        json!([[1], "a"]),
        json!([-1]),
        json!([1.5]),
        json!({"text":"a"}),
    ] {
        assert!(translate(&bad).is_err(), "{bad}");
    }
    assert!(translate(&json!(vec!["a"; 2048])).is_ok());
    assert!(translate(&json!(vec!["a"; 2049])).is_err());
    for (plain, encoded) in [
        ("", ""),
        ("f", "Zg=="),
        ("fo", "Zm8="),
        ("foo", "Zm9v"),
        ("foobar", "Zm9vYmFy"),
    ] {
        assert_eq!(base64(plain.as_bytes()), encoded);
    }
    assert_eq!(base64(&[0xfb, 0xff, 0xfe]), "+//+");
}

fn shared() -> Shared {
    Shared {
        state: Arc::new(RwLock::new(State {
            model: Some(json!({"profile":"m"})),
            loading: None,
            fan: Value::Null,
        })),
        policy: Arc::new(RwLock::new(Policy {
            config: Config {
                log: Level::Error,
                ..Default::default()
            },
            key: None,
        })),
        events: broadcast::channel(1).0,
        stop: watch::channel(false).0,
        counter: Arc::default(),
        work: Arc::default(),
    }
}
/// A generation with room for two tokens, and what its client reads.
fn generation(body: Value) -> (worker::Request, worker::Events) {
    generation_with(body, 2)
}
fn generation_with(body: Value, room: usize) -> (worker::Request, worker::Events) {
    let (tx, done, events) = worker::channel(room);
    let req = worker::Request {
        model: "m".into(),
        body,
        ids: vec![],
        arrival: Instant::now(),
        tx,
        done,
    };
    (req, events)
}
/// Runs the worker's part with a module that emits the pieces until one is refused.
fn deliver(shared: &Shared, req: &worker::Request, pieces: &[&str]) -> Answer<Value> {
    worker::deliver(shared, req, |emit| {
        let taken = (0..).zip(pieces).all(|(i, p)| emit(i, p.as_bytes()));
        Ok(json!({"finish_reason":if taken {"length"} else {"cancelled"},"completion_tokens":1}))
    })
}
/// The tokens a client reads after the worker is done, and the one event that ends them.
async fn read(mut events: worker::Events) -> (String, Answer<Value>) {
    let mut text = String::new();
    loop {
        let end = match events.next().await.expect("the reply has an end") {
            worker::Event::Token(_, t) => {
                text += &t;
                continue;
            }
            worker::Event::Thinking => continue,
            worker::Event::End(stats) => Ok(stats),
            worker::Event::Error(e) => Err(e),
        };
        assert!(events.next().await.is_none(), "the end comes once");
        return (text, end);
    }
}
#[tokio::test]
async fn every_generation_reports_one_end_after_its_tokens() {
    let slow = "Generation cancelled or consumer too slow";
    // The client reads nothing until the worker is done. Two tokens fill the queue.
    for (pieces, stop, text, end) in [
        (&["a"][..], json!(null), "a", Ok("length")),
        (&["a", "b"], json!(null), "ab", Ok("length")),
        (&["a", "b", "c"], json!(null), "ab", Err(slow)),
        (&["a", "b!", "c"], json!(["!"]), "ab", Ok("stop")),
        // The piece before the stop text does not fit.
        (&["a", "b", "c!"], json!(["!"]), "ab", Err(slow)),
    ] {
        let (req, events) = generation(json!({"stop":stop}));
        let outcome = deliver(&shared(), &req, pieces);
        assert!(req.done.send(outcome).is_ok());
        drop(req.tx);
        let (got, outcome) = read(events).await;
        assert_eq!(got, text, "{pieces:?}");
        match end {
            Ok(reason) => assert_eq!(outcome.unwrap()["finish_reason"], reason, "{pieces:?}"),
            Err(e) => assert_eq!(
                outcome.unwrap_err(),
                Failure::new(Kind::Cancelled, e),
                "{pieces:?}"
            ),
        }
    }
}
#[tokio::test]
async fn a_stop_text_also_ends_the_text_that_a_module_withheld() {
    // The pieces, what the module withheld as a call, and what the client reads.
    for (pieces, withheld, tail, reason) in [
        // The stop is inside the withheld text.
        (
            &[&b"a"[..]][..],
            "<tool_call>x STOP y",
            "<tool_call>x ",
            "stop",
        ),
        // It starts in the last token.
        (&[b"a ST"], "OP y", "", "stop"),
        (&[b"a ", b"S"], "TOP", "", "stop"),
        // The first of two wins.
        (&[b"a"], "b END c STOP", "b ", "stop"),
        // Nothing matches, so all the text arrives.
        (&[b"a ST"], "O<tool_call>", "STO<tool_call>", "length"),
        (&[b"a\xc3"], "b", "\u{fffd}b", "length"),
        // The token itself matched, and nothing follows.
        (&[b"a STOP\xc3"], "", "", "stop"),
        (&[b"a STOP"], "b", "", "stop"),
    ] {
        let (req, events) = generation(json!({"stop":["STOP","END"]}));
        let outcome = worker::deliver(&shared(), &req, |emit| {
            let taken = (0..).zip(pieces).all(|(i, p)| emit(i, p));
            let reason = if taken { "length" } else { "cancelled" };
            Ok(json!({"finish_reason":reason,"completion_tokens":7,
                "tool_calls":[{"name":"f STOP"}],"unparsed_text":withheld}))
        });
        assert!(req.done.send(outcome).is_ok());
        drop(req.tx);
        let (text, end) = read(events).await;
        let end = end.unwrap();
        let start = if text.starts_with("a ") { "a " } else { "a" };
        assert_eq!(
            (text.as_str(), &end["tail"]),
            (start, &json!(tail)),
            "{withheld}"
        );
        assert_eq!(end["finish_reason"], reason, "{withheld}");
        assert_eq!(end["completion_tokens"], 7);
        assert_eq!(end["tool_calls"][0]["name"], "f STOP");
    }
}
#[tokio::test]
async fn a_stop_text_is_found_wherever_the_pieces_divide() {
    // The queue holds every piece, so only the stop texts can change the reply.
    for (output, stops, visible, reason) in [
        ("xé!z", json!(["é!"]), "x", "stop"),
        ("xé?z", json!(["é!"]), "xé?z", "length"),
        // The start of a stop text at the end of the reply.
        ("xé", json!(["é!"]), "xé", "length"),
        ("xSTOPyENDz", json!(["END", "STOP"]), "x", "stop"),
        ("xSTOPyENDz", json!(["STOP", "END"]), "x", "stop"),
    ] {
        let bytes = output.as_bytes();
        // Whole, in two at each byte, which also cuts the character, and byte by byte.
        let mut divisions = vec![vec![bytes], bytes.chunks(1).collect()];
        divisions.extend((1..bytes.len()).map(|at| vec![&bytes[..at], &bytes[at..]]));
        for pieces in divisions {
            let (req, events) = generation_with(json!({"stop":stops}), bytes.len());
            let outcome = worker::deliver(&shared(), &req, |emit| {
                let taken = (0..).zip(&pieces).all(|(i, piece)| emit(i, piece));
                Ok(json!({"finish_reason":if taken {"length"} else {"cancelled"}}))
            });
            assert!(req.done.send(outcome).is_ok());
            drop(req.tx);
            let (text, end) = read(events).await;
            let end = end.unwrap();
            let text = text + end["tail"].as_str().unwrap();
            assert_eq!(text, visible, "{pieces:?}, {stops}");
            assert_eq!(end["finish_reason"], reason, "{pieces:?}, {stops}");
        }
    }
}
#[test]
fn a_lost_last_token_is_an_error_whatever_reason_the_module_gives() {
    let (req, _events) = generation(json!({}));
    let outcome = worker::deliver(&shared(), &req, |emit| {
        assert!(emit(0, b"a") && emit(1, b"b") && !emit(2, b"c"));
        Ok(json!({"finish_reason":"length","completion_tokens":3}))
    });
    assert_eq!(outcome.unwrap_err().kind, Kind::Cancelled);

    let (req, _events) = generation(json!({}));
    let stopping = shared();
    let outcome = worker::deliver(&stopping, &req, |emit| {
        assert!(emit(0, b"a"));
        stopping.stop.send_replace(true);
        assert!(!emit(1, b"b"));
        Ok(json!({"finish_reason":"length","completion_tokens":2}))
    });
    assert_eq!(outcome.unwrap_err().kind, Kind::Unavailable);
}
#[tokio::test]
async fn a_stopped_daemon_or_a_gone_client_ends_the_generation() {
    let (req, events) = generation(json!({}));
    let stopping = shared();
    stopping.stop.send_replace(true);
    let outcome = deliver(&stopping, &req, &["a"]);
    assert!(req.done.send(outcome).is_ok());
    drop(req.tx);
    let (text, end) = read(events).await;
    assert!(text.is_empty());
    assert_eq!(end.unwrap_err().kind, Kind::Unavailable);

    // A job that the worker never took.
    let (req, events) = generation(json!({}));
    drop(req);
    let gone = Failure::new(Kind::Unavailable, "Generation stopped");
    assert_eq!(read(events).await.1.unwrap_err(), gone);

    let (req, events) = generation(json!({}));
    drop(events);
    assert!(deliver(&shared(), &req, &["a"]).is_err());
}
#[tokio::test]
async fn a_dropped_wait_loses_no_event() {
    use std::{future::Future, pin::pin, task::Context, task::Waker};
    let (req, mut events) = generation(json!({}));
    drop(req.tx);
    let mut cx = Context::from_waker(Waker::noop());
    assert!(pin!(events.next()).poll(&mut cx).is_pending());
    req.done.send(Ok(json!({"finish_reason":"stop"}))).unwrap();
    assert!(read(events).await.1.is_ok());
}
/// An application whose jobs the test takes in place of the engine.
fn app() -> (App, mpsc::Receiver<worker::Job>) {
    // Tests run at once, so each application has a directory of its own.
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let name = format!(
        "lwied-test-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    );
    let home = std::env::temp_dir().join(name);
    let (tx, jobs) = mpsc::channel(1);
    let app = App {
        shared: shared(),
        home: Home::at(home.clone()).unwrap(),
        address: "127.0.0.1:0".parse().unwrap(),
        embeddings: Some(Err("no listener".into())),
        dedicated: false,
        worker: tx,
    };
    let _ = fs::remove_dir(home);
    (app, jobs)
}
async fn ask(app: App, path: &str, stream: bool) -> (u16, String) {
    let body = json!({"model":"m","messages":[{"role":"user","content":"x"}],"input":"x","prompt":"x","stream":stream});
    post(app, path, body).await
}
async fn post(app: App, path: &str, body: Value) -> (u16, String) {
    let request = axum::extract::Request::builder()
        .uri(path)
        .body(body.to_string().into())
        .unwrap();
    let reply = if path == EMBEDDINGS {
        embeddings::create(axum::extract::State(app), request).await
    } else {
        http::generate(app, request, path != "/v1/completions").await
    };
    let status = reply.status().as_u16();
    let bytes = axum::body::to_bytes(reply.into_body(), 1 << 20)
        .await
        .unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
const EMBEDDINGS: &str = "/v1/embeddings";
const ROUTES: [&str; 3] = ["/v1/chat/completions", "/v1/completions", "/v1/responses"];
/// The reply of a route whose worker sends `tokens` tokens, or fills the queue, before
/// the client reads.
async fn answer(
    path: &str,
    stream: bool,
    tokens: usize,
    end: Option<Answer<Value>>,
) -> (u16, String) {
    let (app, mut jobs) = app();
    let worker = async {
        let Some(worker::Job::Generate(req)) = jobs.recv().await else {
            panic!("the route asks for a generation")
        };
        for _ in 0..tokens {
            if req
                .tx
                .try_send(worker::Event::Token(7, "a".into()))
                .is_err()
            {
                break;
            }
        }
        if let Some(end) = end {
            assert!(req.done.send(end).is_ok());
        }
    };
    tokio::join!(ask(app, path, stream), worker).0
}
/// The events of a stream, without the mark that closes the chat routes.
fn events(path: &str, text: &str) -> Vec<Value> {
    let mut data: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    if path != "/v1/responses" {
        assert_eq!(data.pop(), Some("[DONE]"));
    }
    data.iter()
        .map(|d| serde_json::from_str(d).unwrap())
        .collect()
}
#[tokio::test]
async fn every_route_reads_the_end_behind_a_full_queue() {
    let ends = |e: &Value| {
        e["choices"][0]["finish_reason"].is_string() || e["type"] == "response.incomplete"
    };
    for path in ROUTES {
        let good = Some(Ok(json!({"finish_reason":"length","tail":"z"})));
        let (status, text) = answer(path, true, usize::MAX, good.clone()).await;
        assert_eq!(status, 200);
        let events = events(path, &text);
        assert!(events.len() > 256, "the tokens come first");
        assert_eq!(
            events.iter().position(ends),
            Some(events.len() - 1),
            "{path}"
        );
        let (status, text) = answer(path, false, usize::MAX, good).await;
        assert_eq!(status, 200);
        assert!(text.contains(&("a".repeat(256) + "z")), "{path}");
    }
}
#[tokio::test]
async fn every_route_gives_a_failure_the_same_status_type_and_code() {
    let context = format!("{}4 tokens", lwie::CONTEXT_EXCEEDED);
    for (kind, message, status, name, code) in [
        (
            Kind::Invalid,
            "bad",
            400,
            "invalid_request_error",
            "invalid_request",
        ),
        (
            Kind::Context,
            &context,
            400,
            "invalid_request_error",
            "context_length_exceeded",
        ),
        (Kind::Cancelled, "slow", 500, "server_error", "cancelled"),
        (
            Kind::Internal,
            "broken",
            500,
            "server_error",
            "server_error",
        ),
        // The worker goes away without an outcome.
        (
            Kind::Unavailable,
            "Generation stopped",
            503,
            "server_error",
            "unavailable",
        ),
    ] {
        let failure = Failure::new(kind, message);
        let end = || (kind != Kind::Unavailable).then(|| Err(failure.clone()));
        let body = json!({"error":{"message":message,"type":name,"param":null,"code":code}});
        for path in ROUTES {
            // Before the first token the status can still tell, also for a stream.
            for (stream, tokens) in [(true, 0), (false, 0), (false, 3), (false, usize::MAX)] {
                let (got, text) = answer(path, stream, tokens, end()).await;
                assert_eq!(got, status, "{path} {kind:?}");
                assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), body);
            }
            for tokens in [3, usize::MAX] {
                let (got, text) = answer(path, true, tokens, end()).await;
                assert_eq!(got, 200);
                let mut events = events(path, &text);
                assert!(events.len() > 3, "the tokens come first");
                let last = events.pop().unwrap();
                if path == "/v1/responses" {
                    assert_eq!(last["type"], "response.failed");
                    let error = json!({"code":code,"message":message});
                    assert_eq!(last["response"]["error"], error);
                } else {
                    assert_eq!(last, body);
                }
                assert!(events
                    .iter()
                    .all(|e| e["error"].is_null() && e["type"] != "response.failed"));
            }
        }
        let (app, mut jobs) = app();
        app.shared.state.write().unwrap().model.as_mut().unwrap()["embeddings"] =
            json!({"dimensions":4});
        let worker = async {
            let Some(worker::Job::Embed(req)) = jobs.recv().await else {
                panic!("the route asks for an embedding")
            };
            if let Some(Err(e)) = end() {
                assert!(req.tx.send(Err(e)).is_ok());
            }
        };
        let ((got, text), ()) = tokio::join!(ask(app, EMBEDDINGS, false), worker);
        assert_eq!(got, status, "{kind:?}");
        let error = &serde_json::from_str::<Value>(&text).unwrap()["error"];
        assert_eq!([&error["type"], &error["code"]], [name, code]);
    }
}
#[tokio::test]
async fn a_full_queue_and_a_closed_one_are_told_apart() {
    for path in ROUTES.into_iter().chain([EMBEDDINGS]) {
        let (app, jobs) = app();
        app.shared.state.write().unwrap().model.as_mut().unwrap()["embeddings"] =
            json!({"dimensions":4});
        app.worker.try_send(worker::Job::Shutdown).unwrap();
        let (status, text) = ask(app.clone(), path, true).await;
        assert_eq!(status, 429, "{path}");
        assert!(text.contains("queue_full"));
        drop(jobs);
        let (status, text) = ask(app, path, true).await;
        assert_eq!(status, 503, "{path}");
        assert!(text.contains("\"unavailable\""));
    }
}
#[test]
fn an_error_of_the_engine_keeps_its_kind_whenever_it_comes() {
    use lwie::FaultKind;
    // The words of another kind change nothing.
    let context = format!("{}4 tokens", lwie::CONTEXT_EXCEEDED);
    for (fault, tokens, kind) in [
        (FaultKind::Context, 0, Kind::Context),
        (FaultKind::Invalid, 0, Kind::Invalid),
        (FaultKind::Internal, 0, Kind::Internal),
        (FaultKind::Invalid, 1, Kind::Invalid),
        (FaultKind::Internal, 1, Kind::Internal),
        // The error of a module that was cut off is the client's doing.
        (FaultKind::Internal, 3, Kind::Cancelled),
    ] {
        let (req, _events) = generation(json!({}));
        let outcome = worker::deliver(&shared(), &req, |emit| {
            for i in 0..tokens {
                emit(i, b"a");
            }
            Err(lwie::Fault {
                kind: fault,
                message: context.clone(),
            })
        });
        assert_eq!(outcome.unwrap_err().kind, kind, "{fault:?} {tokens}");
    }
}

/// The engine request that a route makes of `body`, its status and its reply without the ID
/// and the time. The module emits two tokens and ends with `stats`. The first of the three
/// is null when the request never reaches the engine.
async fn exchange(path: &str, body: Value, features: Value, stats: Value) -> (Value, u16, String) {
    let (app, mut jobs) = app();
    app.shared.state.write().unwrap().model = Some(json!({"profile":"m","features":features}));
    let worker = async {
        let Some(worker::Job::Generate(req)) = jobs.recv().await else {
            return Value::Null;
        };
        for (id, text) in [(7, "a"), (8, "b")] {
            req.tx
                .try_send(worker::Event::Token(id, text.into()))
                .unwrap();
        }
        assert!(req.done.send(Ok(stats)).is_ok());
        req.body
    };
    let ((status, text), request) = tokio::join!(post(app, path, body), worker);
    let mut text = text;
    for (key, end) in [("\"id\":\"", '"'), ("\"created\":", ',')] {
        let parts = text.split(key).collect::<Vec<_>>();
        let rest = parts[1..].iter().map(|p| &p[p.find(end).unwrap()..]);
        text = [parts[0]]
            .into_iter()
            .chain(rest)
            .collect::<Vec<_>>()
            .join(key);
    }
    (request, status, text)
}
const CHAT: &str = "/v1/chat/completions";
fn question(more: Value) -> Value {
    let mut body =
        json!({"model":"m","messages":[{"role":"user","content":"x"}],"temperature":0.5});
    body.as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    body
}
/// The bodies below were taken before the daemon knew the token scores.
#[tokio::test]
async fn a_request_without_token_scores_is_served_as_before() {
    let stats = json!({"finish_reason":"stop","tail":"","prompt_tokens":3,"completion_tokens":2});
    for same in [
        json!({}),
        json!({"logprobs":false}),
        json!({"logprobs":null,"top_logprobs":null,"lwie_prompt_logprobs":null}),
        json!({"logprobs":false,"top_logprobs":4,"lwie_prompt_logprobs":false}),
    ] {
        let body = question(same.clone());
        let (request, status, text) = exchange(CHAT, body, Value::Null, stats.clone()).await;
        assert_eq!(request.to_string(), REQUEST, "{same}");
        assert_eq!((status, text.as_str()), (200, REPLY), "{same}");
        let mut body = question(same.clone());
        body["stream"] = json!(true);
        let (request, status, text) = exchange(CHAT, body, Value::Null, stats.clone()).await;
        assert_eq!(request.to_string(), REQUEST, "{same}");
        assert_eq!((status, text.as_str()), (200, STREAM), "{same}");
    }
}
const REQUEST: &str = r#"{"overrides":{"temperature":0.5},"messages":[{"role":"user","content":"x"}],"mark_reasoning":true}"#;
const REPLY: &str = r#"{"id":"","object":"chat.completion","created":,"model":"m","choices":[{"index":0,"finish_reason":"stop","logprobs":null,"message":{"role":"assistant","content":"ab"}}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":0}}}"#;
const STREAM: &str = r#"data: {"id":"","object":"chat.completion.chunk","created":,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null,"logprobs":null}]}

data: {"id":"","object":"chat.completion.chunk","created":,"model":"m","choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null,"logprobs":null}]}

data: {"id":"","object":"chat.completion.chunk","created":,"model":"m","choices":[{"index":0,"delta":{"content":"b"},"finish_reason":null,"logprobs":null}]}

data: {"id":"","object":"chat.completion.chunk","created":,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop","logprobs":null}]}

data: [DONE]

"#;

fn scored() -> Value {
    json!({"finish_reason":"tool_calls","tail":"","prompt_tokens":3,"completion_tokens":2,
        "logprobs":[
            {"id":7,"position":3,"bytes":[195],"logprob":-0.5,"rank":2,"entropy":0.75,"margin":0.25,"phase":"text",
                "top":[{"id":9,"bytes":[97,98],"logprob":-0.25},{"id":7,"bytes":[195],"logprob":-0.5}]},
            {"id":8,"position":4,"bytes":[],"logprob":-1.5,"rank":1,"entropy":2.5,"margin":0.0,"phase":"end"}],
        "prompt_logprobs":{"first_position":1,"ids":[4,5],"bytes":[[104,105],[255]],"logprob":[-1.0,-2.0],
            "rank":[1,40],"entropy":[0.5,3.5],"margin":[1.0,0.125]},
        "sampling":{"temperature":0.5,"top_k":20,"top_p":0.95,"min_p":0.0,"seed":3,"rule":false}})
}
fn features() -> Value {
    json!(["declared-output", "token-scores"])
}
fn scores_of(reply: &Value) -> [Value; 3] {
    [
        reply["choices"][0]["logprobs"].clone(),
        reply["lwie_prompt_logprobs"].clone(),
        reply["lwie_sampling"].clone(),
    ]
}
#[tokio::test]
async fn token_scores_come_with_the_reply_and_once_in_a_stream() {
    let generated = json!({"content":[
        {"token":"\u{fffd}","bytes":[195],"logprob":-0.5,
            "top_logprobs":[{"token":"ab","bytes":[97,98],"logprob":-0.25,"lwie_id":9},
                {"token":"\u{fffd}","bytes":[195],"logprob":-0.5,"lwie_id":7}],
            "lwie_id":7,"lwie_position":3,"lwie_rank":2,"lwie_entropy":0.75,"lwie_margin":0.25,"lwie_phase":"text"},
        {"token":"","bytes":[],"logprob":-1.5,"top_logprobs":[],
            "lwie_id":8,"lwie_position":4,"lwie_rank":1,"lwie_entropy":2.5,"lwie_margin":0.0,"lwie_phase":"end"}]});
    let mut prompt = scored()["prompt_logprobs"].clone();
    prompt["text"] = json!(["hi", "\u{fffd}"]);
    let sampling = scored()["sampling"].clone();
    for (asked, columns) in [
        (
            json!({"logprobs":true,"top_logprobs":2}),
            ["logprobs"].as_slice(),
        ),
        (json!({"lwie_prompt_logprobs":true}), &["prompt_logprobs"]),
        (
            json!({"logprobs":true,"top_logprobs":2,"lwie_prompt_logprobs":true}),
            &["logprobs", "prompt_logprobs"],
        ),
    ] {
        let mut stats = scored();
        stats["tool_calls"] = json!([{"name":"f","arguments":{}}]);
        let mut expected = [generated.clone(), prompt.clone(), sampling.clone()];
        for (i, name) in ["logprobs", "prompt_logprobs"].into_iter().enumerate() {
            if !columns.contains(&name) {
                stats.as_object_mut().unwrap().remove(name);
                expected[i] = Value::Null;
            }
        }
        let body = question(asked.clone());
        let (request, status, text) = exchange(CHAT, body, features(), stats.clone()).await;
        assert_eq!(status, 200, "{text}");
        for (key, value) in asked.as_object().unwrap() {
            assert_eq!(request[key], *value);
        }
        assert_eq!(request["overrides"], json!({"temperature":0.5}));
        let reply: Value = serde_json::from_str(&text.replace("\"created\":,", "")).unwrap();
        assert_eq!(scores_of(&reply), expected);

        let mut body = question(asked);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage":true});
        let (_, status, text) = exchange(CHAT, body, features(), stats).await;
        assert_eq!(status, 200);
        let chunks = events(CHAT, &text.replace("\"created\":,", ""));
        let carries = |c: &Value| c.get("lwie_sampling").is_some();
        assert_eq!(chunks.iter().filter(|c| carries(c)).count(), 1);
        let at = chunks.iter().position(carries).unwrap();
        assert_eq!(scores_of(&chunks[at]), expected);
        assert_eq!(chunks[at]["choices"][0]["delta"], json!({}));
        assert!(chunks[at]["choices"][0]["finish_reason"].is_null());
        assert_eq!(chunks[at + 1]["choices"][0]["finish_reason"], "tool_calls");
        for (i, chunk) in chunks.iter().enumerate().filter(|(i, _)| *i != at) {
            assert_eq!(
                scores_of(chunk),
                [Value::Null, Value::Null, Value::Null],
                "{i}"
            );
        }
    }
}
#[tokio::test]
async fn token_scores_are_refused_where_nothing_gives_them() {
    for asked in [
        json!({"logprobs":true}),
        json!({"lwie_prompt_logprobs":true}),
    ] {
        // A module without the feature, also in a stream, before the request waits.
        for (listed, stream) in [(Value::Null, false), (json!(["declared-output"]), true)] {
            let mut body = question(asked.clone());
            body["stream"] = json!(stream);
            let (request, status, text) = exchange(CHAT, body, listed, scored()).await;
            assert_eq!((&request, status), (&Value::Null, 400));
            assert!(text.contains("token-scores"), "{text}");
        }
        for path in ["/v1/completions", "/v1/responses"] {
            let mut body = json!({"model":"m","input":"x","prompt":"x"});
            let (_, status, _) = exchange(path, body.clone(), features(), scored()).await;
            assert_eq!(status, 200, "{path}");
            let (key, value) = asked.as_object().unwrap().iter().next().unwrap();
            body[key] = value.clone();
            let (request, status, text) = exchange(path, body, features(), scored()).await;
            assert_eq!((&request, status), (&Value::Null, 400), "{path}");
            let says = format!("This route does not support {key}");
            assert!(text.contains(&says), "{text}");
        }
    }
    for wrong in [
        json!({"logprobs":"yes"}),
        json!({"logprobs":5}),
        json!({"lwie_prompt_logprobs":1}),
        json!({"logprobs":true,"top_logprobs":21}),
        json!({"logprobs":true,"top_logprobs":-1}),
        json!({"logprobs":true,"top_logprobs":1.5}),
        json!({"logprobs":true,"top_logprobs":true}),
        json!({"lwie_prompt_logprobs":true,"top_logprobs":3}),
    ] {
        let body = question(wrong.clone());
        let (request, status, _) = exchange(CHAT, body, features(), scored()).await;
        assert_eq!((request, status), (Value::Null, 400), "{wrong}");
    }
}
