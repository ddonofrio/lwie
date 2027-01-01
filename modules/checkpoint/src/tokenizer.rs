//! The byte-BPE tokenizer of a checkpoint as the metadata of a GGUF.

use crate::{invalid, json, layout::Metadata, read};
use serde_json::Value;
use std::{collections::BTreeMap, io, path::Path};

const NORMAL: i32 = 1;
const CONTROL: i32 = 3;
const USER_DEFINED: i32 = 4;
const UNUSED: i32 = 5;

/// What the tokenizer of an architecture has to be, because the engine has its rules built in.
pub struct Expected {
    pub name: &'static str,
    /// The expressions that a file can name for the split of a text before the merges. The
    /// engine has the first one built in.
    pub splits: &'static [&'static str],
    /// Rows of the token table. Tokens without a text fill it.
    pub vocabulary: usize,
}

/// llama.cpp's converter takes these for control tokens even if the publisher does not say so.
fn looks_special(text: &str) -> bool {
    matches!(text, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || text.starts_with("<|") && text.ends_with("|>")
}

pub fn describe(folder: &Path, expected: &Expected, metadata: &mut Metadata) -> io::Result<()> {
    let file = json(folder, "tokenizer.json")?;
    let config = json(folder, "tokenizer_config.json")?;
    let model = &file["model"];
    let split = &file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"];
    if model["type"] != "BPE" || !expected.splits.iter().any(|known| split == known) {
        return Err(invalid(format!(
            "LWIE requires the {} byte-BPE tokenizer",
            expected.name
        )));
    }

    let mut tokens = vec![None; expected.vocabulary];
    let mut place = |id: Option<u64>, text: &str, kind: i32| {
        let slot = id.and_then(|id| tokens.get_mut(usize::try_from(id).ok()?));
        let slot =
            slot.ok_or_else(|| invalid(format!("Token {text:?} is outside the vocabulary")))?;
        *slot = Some((text.to_owned(), kind));
        Ok::<_, io::Error>(())
    };
    let vocabulary = model["vocab"].as_object();
    for (text, id) in vocabulary.ok_or_else(|| invalid("tokenizer.json has no vocabulary"))? {
        place(id.as_u64(), text, NORMAL)?;
    }
    // Either file can hold added tokens that the other leaves out.
    let mut added = BTreeMap::new();
    for (id, token) in config["added_tokens_decoder"]
        .as_object()
        .into_iter()
        .flatten()
    {
        added.insert(id.parse().ok(), token);
    }
    for token in file["added_tokens"].as_array().into_iter().flatten() {
        added.insert(token["id"].as_u64(), token);
    }
    for (id, token) in added {
        let text = token["content"]
            .as_str()
            .ok_or_else(|| invalid("An added token has no text"))?;
        let control = token["special"] == true || looks_special(text);
        place(id, text, if control { CONTROL } else { USER_DEFINED })?;
    }

    // A token is its text, or an object with the text.
    let eos = &config["eos_token"];
    let eos = eos.as_str().or_else(|| eos["content"].as_str());
    let eos = tokens.iter().position(|t| {
        t.as_ref()
            .is_some_and(|(text, kind)| *kind == CONTROL && Some(text.as_str()) == eos)
    });
    let eos = eos.ok_or_else(|| invalid("tokenizer_config.json names no known eos_token"))?;

    let merges = model["merges"].as_array();
    let merges = merges.ok_or_else(|| invalid("tokenizer.json has no merges"))?;
    // Older files write a merge as "a b", newer ones as ["a", "b"].
    let merge = |merge: &Value| match merge.as_array().map(Vec::as_slice) {
        Some([left, right]) => Some(format!("{} {}", left.as_str()?, right.as_str()?)),
        Some(_) => None,
        None => merge.as_str().map(str::to_owned),
    };
    let merges: Option<Vec<_>> = merges.iter().map(merge).collect();
    let merges = merges.ok_or_else(|| invalid("tokenizer.json has a malformed merge"))?;

    let tokens = tokens.into_iter().enumerate();
    let (texts, kinds): (Vec<_>, Vec<_>) = tokens
        .map(|(id, token)| token.unwrap_or_else(|| (format!("[PAD{id}]"), UNUSED)))
        .unzip();
    metadata.text("tokenizer.ggml.model", "gpt2");
    metadata.text("tokenizer.ggml.pre", expected.name);
    metadata.texts("tokenizer.ggml.tokens", &texts);
    metadata.numbers("tokenizer.ggml.token_type", &kinds);
    metadata.texts("tokenizer.ggml.merges", &merges);
    metadata.number("tokenizer.ggml.eos_token_id", eos as u32);
    if let Some(template) = template(folder, &config)? {
        metadata.text("tokenizer.chat_template", &template);
    }
    Ok(())
}

/// The profile chooses the template. This one tells models apart.
fn template(folder: &Path, config: &Value) -> io::Result<Option<String>> {
    const FILE: &str = "chat_template.jinja";
    if folder.join(FILE).is_file() {
        let text = String::from_utf8(read(folder, FILE)?);
        return text
            .map(Some)
            .map_err(|_| invalid("chat_template.jinja is not UTF-8"));
    }
    Ok(config["chat_template"].as_str().map(str::to_owned))
}
