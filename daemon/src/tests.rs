use super::*;
use lwie::service::{Access, Auth};
use serde_json::json;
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
        json!({"messages":[{"role":"user","content":"x"}],"tools":[tool.clone()],"tool_choice":"required"}),
        json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"web_search"}]}),
        json!({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{}}]}),
        json!({"messages":["x"]}),
        json!({"messages":[{"role":"user","content":7}]}),
        json!({"messages":[{"role":"user","content":[{"type":"image_url"}]}]}),
        json!({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}}),
        json!({"messages":[{"role":"user","content":"x"}],"response_format":"text"}),
        json!({"messages":[{"role":"user","content":"x"}],"logit_bias":{"5":1}}),
        json!({"messages":[{"role":"user","content":"x"}],"best_of":2}),
        json!({"messages":[{"role":"user","content":"x"}],"stop":[""]}),
        json!({"messages":[{"role":"user","content":"x"}],"functions":[{"name":"f"}]}),
    ] {
        assert!(http::translate(&mut invalid, true).is_err(), "{invalid}");
    }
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
