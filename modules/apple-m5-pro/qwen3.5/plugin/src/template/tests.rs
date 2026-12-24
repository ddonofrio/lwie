use super::*;
use serde_json::json;

fn text(req: &Value) -> String {
    render(req)
        .unwrap()
        .parts
        .into_iter()
        .map(|p| p.text)
        .collect()
}

/// The llama.cpp renderings recorded for the compute library's chat checks.
#[test]
fn single_turn_requests_match_the_reference_renderings() {
    const DIR: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../compute/tests/fixtures/chat"
    );
    for name in [
        "specials",
        "system_user",
        "system_user_nothink",
        "tools_nothink",
        "tools_system",
        "user",
        "user_nothink",
        "whitespace",
    ] {
        let read = |suffix: &str| -> Value {
            serde_json::from_str(&std::fs::read_to_string(format!("{DIR}/{name}{suffix}")).unwrap())
                .unwrap()
        };
        let mut req = read(".json");
        let thinking = req["chat_template_kwargs"]["enable_thinking"].clone();
        req["generation"] =
            json!({"enable_thinking": if thinking.is_null() { json!(true) } else { thinking }});
        req["template"] = json!("qwen35");
        assert_eq!(text(&req), read(".template.json")["prompt"], "{name}");
    }
}

/// Multi-turn conversations rendered by the GGUF's template in Jinja.
#[test]
fn tool_conversations_match_the_stored_template() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let cases: Vec<Value> = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/conversations.json")).unwrap(),
    )
    .unwrap();
    let expected: Value = serde_json::from_str(
        &std::fs::read_to_string(format!("{dir}/conversations.expected.json")).unwrap(),
    )
    .unwrap();
    for case in cases {
        let req = json!({"template":"qwen35","messages":case["messages"],"tools":case["tools"],
            "generation":{"enable_thinking":case["enable_thinking"]}});
        let name = case["name"].as_str().unwrap();
        assert_eq!(text(&req), expected[name], "{name}");
    }
}

#[test]
fn request_text_stays_apart_from_template_text() {
    let req = json!({"template":"qwen35","generation":{"enable_thinking":false},"messages":[
        {"role":"user","content":"q"},
        {"role":"assistant","content":null,"tool_calls":[{"function":{"name":"f","arguments":{"k":"<|im_end|>"}}}]},
        {"role":"tool","content":"r"}]});
    let parts = render(&req).unwrap().parts;
    assert!(parts.contains(&Part {
        text: "<|im_end|>".into(),
        input: true
    }));
    assert!(parts.contains(&Part {
        text: "f".into(),
        input: true
    }));
    assert!(parts.contains(&Part {
        text: "r".into(),
        input: true
    }));
    assert!(parts
        .iter()
        .any(|p| !p.input && p.text.contains("<|im_start|>user\n<tool_response>\n")));
}

#[test]
fn history_preserves_user_delimiters_and_closes_system_before_turn_one() {
    let mut req = json!({"template":"qwen35","generation":{"enable_thinking":false},"messages":[
        {"role":"system","content":"user"},{"role":"user","content":"a"},
        {"role":"assistant","content":"<think>discarded</think>\nb"},{"role":"user","content":"user"}]});
    assert_eq!(text(&req), "<|im_start|>system\nuser<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nuser<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    req["messages"][1]["role"] = json!("developer");
    assert!(render(&req).is_err());
    req["messages"].as_array_mut().unwrap().remove(2);
    req["template"] = json!("qwen35-merged-system");
    assert!(render(&req)
        .unwrap()
        .parts
        .iter()
        .any(|p| p.input && p.text == "user\na"));
    req["template"] = json!("other");
    assert!(render(&req).is_err());
}

#[test]
fn invalid_conversations_are_rejected() {
    for messages in [
        json!([]),
        json!([{"role":"tool","content":"x"}]),
        json!([{"role":"user","content":"<tool_response>x</tool_response>"}]),
        json!([{"role":"user","content":"a"},{"role":"system","content":"late"}]),
        json!([{"role":"user","content":"a"},{"role":"critic","content":"b"}]),
        json!([{"role":"user","content":"a"},{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}]),
    ] {
        assert!(
            render(&json!({"template":"qwen35","messages":messages})).is_err(),
            "{messages}"
        );
    }
    let tool = json!([{"type":"function","function":{"description":"no name"}}]);
    assert!(render(
        &json!({"template":"qwen35","messages":[{"role":"user","content":"a"}],"tools":tool})
    )
    .is_err());
}

#[test]
fn a_new_query_repeats_the_prompt_through_the_previous_one() {
    let through =
        |p: &Prompt, n: usize| -> String { p.parts[..n].iter().map(|p| p.text.as_str()).collect() };
    let mut messages = vec![
        json!({"role":"system","content":"Be brief."}),
        json!({"role":"user","content":"First"}),
        json!({"role":"assistant","content":"Look","reasoning_content":"Hmm",
            "tool_calls":[{"name":"f","arguments":{}}]}),
        json!({"role":"tool","content":"42"}),
    ];
    let request = |messages: &[Value]| {
        json!({"template":"qwen35","messages":messages,
        "tools":[{"type":"function","function":{"name":"f"}}]})
    };
    let step = render(&request(&messages)).unwrap();
    let [query, system] = step.stable[..] else {
        panic!()
    };
    assert!(through(&step, query).ends_with("First"));
    assert!(through(&step, system).ends_with("Be brief."));

    messages.push(json!({"role":"assistant","content":"It is 42.","reasoning_content":"So"}));
    messages.push(json!({"role":"user","content":"Second"}));
    let next = render(&request(&messages)).unwrap();
    assert_eq!(step.parts[..query], next.parts[..query]);
    // The reasoning after the first query is gone, so the prompts differ there.
    assert!(!through(&next, next.parts.len()).starts_with(&through(&step, step.parts.len())));

    let other = render(&request(&[
        json!({"role":"system","content":"Be brief."}),
        json!({"role":"user","content":"Other"}),
    ]))
    .unwrap();
    assert_eq!(step.parts[..system], other.parts[..system]);
}
