//! Prints the token IDs of a request's prompt: MODEL REQUEST.json. A tool for issue #122 only.
use compute::{gguf, tokenizer::Tokenizer};
use lwie_module_qwen4::prompt::Prompt;
use std::path::Path;

fn main() {
    let paths: Vec<_> = std::env::args().skip(1).collect();
    let tokenizer = Tokenizer::load(&gguf::open(Path::new(&paths[0])).unwrap()).unwrap();
    let request = serde_json::from_str(&std::fs::read_to_string(&paths[1]).unwrap()).unwrap();
    let ids = Prompt::render(&request).unwrap().encode(&tokenizer);
    println!("{}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" "));
}
