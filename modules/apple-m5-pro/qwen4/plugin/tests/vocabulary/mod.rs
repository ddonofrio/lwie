//! Reads the tables of `fixtures/tokenizer.json`.
#![allow(dead_code)]

use compute::tokenizer::Tokenizer;
use serde_json::Value;

pub fn read(path: &str) -> Value {
    serde_json::from_slice(&std::fs::read(path).expect(path)).unwrap()
}

pub fn reduced() -> Value {
    read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fixtures/tokenizer.json"
    ))
}

pub fn tokenizer(tables: &Value) -> Tokenizer {
    // An ID that the tables leave out is an unused token, type 5 in the file.
    let mut tokens = vec![("", 5); tables["count"].as_u64().unwrap() as usize];
    for row in tables["tokens"].as_array().unwrap() {
        tokens[row[0].as_u64().unwrap() as usize] =
            (row[2].as_str().unwrap(), row[1].as_u64().unwrap());
    }
    let merges: Vec<_> = tables["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|merge| merge.as_str().unwrap())
        .collect();
    Tokenizer::from_tables(tokens, &merges).unwrap()
}
