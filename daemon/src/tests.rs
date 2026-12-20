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
