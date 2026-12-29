//! Writes the tables of `fixtures/tokenizer.json` into the header of a synthetic model.

use crate::fixture::{model, Contents, Meta};
use serde_json::Value;

pub fn spelled(tables: &Value) -> [Contents; 2] {
    let text = |value: &Value| value.as_str().unwrap().to_owned();
    let mut contents = model();
    let mut tokens = vec![String::new(); tables["count"].as_u64().unwrap() as usize];
    let mut types = vec![5; tokens.len()];
    for row in tables["tokens"].as_array().unwrap() {
        let id = row[0].as_u64().unwrap() as usize;
        tokens[id] = text(&row[2]);
        types[id] = row[1].as_i64().unwrap() as i32;
    }
    let merges = tables["merges"].as_array().unwrap().iter().map(text);
    contents[0].set("tokenizer.ggml.tokens", Meta::Texts(tokens));
    contents[0].set("tokenizer.ggml.token_type", Meta::I32s(types.clone()));
    let extra = [
        ("tokenizer.ggml.model", Meta::Text("gpt2".into())),
        ("tokenizer.ggml.pre", Meta::Text("qwen4".into())),
        ("tokenizer.ggml.merges", Meta::Texts(merges.collect())),
    ];
    contents[0]
        .metadata
        .extend(extra.map(|(key, value)| (key.to_owned(), value)));
    contents
}
