//! Compares the tokenizer with the IDs of the `tokenizers` package, over the part of the
//! vocabulary that the texts can reach. `fixtures/tokenizer.py` explains both.

use compute::tokenizer::{Tokenizer, IM_END};
use lwie_module_qwen4::prompt::Prompt;
use serde_json::Value;

#[path = "../../compute/tests/fixtures/qwen4.rs"]
mod fixture;
mod vocabulary;
use fixture::{model, Files, Meta};
use vocabulary::{read, tokenizer};

fn compare(tables: &Value) {
    let tokenizer = tokenizer(tables);
    let start = std::time::Instant::now();
    let (mut bytes, mut count) = (0, 0);
    for case in tables["cases"].as_array().unwrap() {
        let text = case[0].as_str().unwrap();
        let mut ids = Vec::new();
        tokenizer.encode(text, &mut ids);
        let expected: Vec<u32> = serde_json::from_value(case[1].clone()).unwrap();
        assert_eq!(ids, expected, "{text:?}");
        let decoded: Vec<u8> = ids
            .iter()
            .flat_map(|&id| tokenizer.bytes(id).unwrap().to_vec())
            .collect();
        assert_eq!(decoded, text.as_bytes());
        bytes += text.len();
        count += ids.len();
    }
    println!(
        "{bytes} bytes, {count} tokens in {:?}, tables of {} bytes",
        start.elapsed(),
        tokenizer.resident_bytes()
    );
}

#[test]
fn texts_get_the_ids_of_the_reference() {
    compare(&vocabulary::reduced());
}

/// Writes the tables into the header of a synthetic model and reads them back.
#[test]
fn the_tables_load_from_a_model_file() {
    let tables = vocabulary::reduced();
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
    let load = |contents: &[fixture::Contents; 2]| {
        let files = Files::new(contents);
        Tokenizer::load(&compute::gguf::open(&files.first()).unwrap()).map_err(|e| e.to_string())
    };
    let loaded = load(&contents).unwrap();
    assert_eq!(loaded.count(), 248_320);
    for case in tables["cases"].as_array().unwrap() {
        let mut ids = Vec::new();
        loaded.encode(case[0].as_str().unwrap(), &mut ids);
        assert_eq!(serde_json::json!(ids), case[1]);
    }

    let error = |change: &dyn Fn(&mut fixture::Contents)| {
        let mut wrong = contents.clone();
        change(&mut wrong[0]);
        load(&wrong).err().expect("a refused tokenizer")
    };
    let wrong = error(&|c| c.set("tokenizer.ggml.pre", Meta::Text("qwen35".into())));
    assert!(wrong.contains("expected qwen4"), "{wrong}");
    let wrong = error(&|c| c.unset("tokenizer.ggml.merges"));
    assert!(wrong.contains("tokenizer.ggml.merges"), "{wrong}");
    let wrong = error(&|c| c.set("tokenizer.ggml.token_type", Meta::I32s(vec![1; 9])));
    assert!(wrong.contains("9 items; expected 248320"), "{wrong}");
    let wrong = error(&|c| {
        let Some((_, Meta::Texts(tokens))) = c
            .metadata
            .iter_mut()
            .find(|m| m.0 == "tokenizer.ggml.tokens")
        else {
            panic!("no tokens");
        };
        tokens.swap(248_045, 248_046);
    });
    assert!(
        wrong.contains("248045 is not the control token <|im_start|>"),
        "{wrong}"
    );
}

/// Reads the header of the real model only. `LWIE_QWEN4_MODEL` names its first file.
#[test]
#[ignore = "needs the model file"]
fn the_model_file_gives_the_ids_of_the_reference() {
    let path = std::env::var("LWIE_QWEN4_MODEL").unwrap();
    let directory = compute::gguf::open(path.as_ref()).unwrap();
    let start = std::time::Instant::now();
    let loaded = Tokenizer::load(&directory).unwrap();
    println!(
        "loaded in {:?}, tables of {} bytes",
        start.elapsed(),
        loaded.resident_bytes()
    );
    for case in vocabulary::reduced()["cases"].as_array().unwrap() {
        let mut ids = Vec::new();
        loaded.encode(case[0].as_str().unwrap(), &mut ids);
        assert_eq!(serde_json::json!(ids), case[1]);
    }
}

/// `tokenizer.py --full FILE`, then this test with `LWIE_TOKENIZER_TABLES=FILE`.
#[test]
#[ignore = "needs the whole vocabulary"]
fn random_texts_get_the_ids_of_the_reference() {
    compare(&read(&std::env::var("LWIE_TOKENIZER_TABLES").unwrap()));
}

#[test]
fn reference_prompts_render_to_their_ids() {
    let tokenizer = tokenizer(&vocabulary::reduced());
    let cases = read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../fixtures/prompts.json"
    ));
    let mut checked = 0;
    for case in cases.as_array().unwrap() {
        let prompt = Prompt::render(&case["request"]);
        if case["name"] == "image" {
            assert!(prompt.unwrap_err().contains("text only"));
            continue;
        }
        let prompt = prompt.unwrap();
        assert_eq!(prompt.text(), case["text"], "{}", case["name"]);
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(prompt.encode(&tokenizer).0, ids, "{}", case["name"]);
        assert_eq!(case["input_tokens"], ids.len());
        checked += 1;
    }
    assert_eq!(checked, 20);
}

/// Later prompts of a conversation repeat what a stable position marks.
#[test]
fn stable_positions_are_where_later_prompts_differ() {
    let tokenizer = tokenizer(&vocabulary::reduced());
    let ids = |messages: Value| {
        let prompt = Prompt::render(&serde_json::json!({"messages":messages})).unwrap();
        prompt.encode(&tokenizer)
    };
    let system = serde_json::json!({"role":"system","content":"a b"});
    let user = |text| serde_json::json!({"role":"user","content":text});
    let reply =
        |thought| serde_json::json!({"role":"assistant","reasoning_content":thought,"content":"b"});
    let common = |a: &[u32], b: &[u32]| a.iter().zip(b).take_while(|(a, b)| a == b).count();

    let (first, stable) = ids(serde_json::json!([system, user("a")]));
    let [query, instructions] = stable[..] else {
        panic!("{stable:?}")
    };
    assert!(instructions < query && query < first.len());
    for position in [query, instructions] {
        assert_eq!(first[position - 1], IM_END);
    }
    // Another conversation with the same instructions, and the same one a turn later.
    let (other, _) = ids(serde_json::json!([system, user("b")]));
    assert!(common(&first, &other) >= instructions && common(&first, &other) < query);
    let (next, stable) = ids(serde_json::json!([
        system,
        user("a"),
        reply("a"),
        user("b")
    ]));
    assert!(common(&first, &next) >= query && stable[0] > first.len() && stable[1] == instructions);
    // Without a user query only the end of the instructions is left.
    assert_eq!(ids(serde_json::json!([system])).1, [instructions]);
}
