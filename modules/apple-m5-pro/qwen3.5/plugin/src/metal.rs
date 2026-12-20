use super::Settings;
use compute::{
    bpe::ByteBpe,
    chat::{self, Specials},
    gguf,
    native_model::NativeModel,
    qwen35,
    sample::Params,
};
use lwie_module_api::Emit;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};

pub fn probe(path: &str) -> io::Result<Value> {
    let mut file = BufReader::new(File::open(path)?);
    let len = file.get_ref().metadata()?.len();
    let dir = gguf::inspect(&mut file, len)?;
    qwen35::bind(&dir).map_err(io::Error::other)?;
    file.rewind()?;
    let mut hash = Sha256::new();
    let bytes = io::copy(&mut file.take(dir.data_offset), &mut hash)?;
    if bytes != dir.data_offset {
        return Err(io::Error::other("Truncated tensor directory"));
    }
    Ok(
        json!({"header_sha256":format!("{:x}",hash.finalize()),"tensor_count":dir.tensors.len(),
        "bytes":len,"quantization":"Q8_0"}),
    )
}

pub struct State {
    model: NativeModel,
    bpe: ByteBpe,
    specials: Specials,
    used: bool,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

impl State {
    pub fn open(path: &str, s: &Settings) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let len = reader.get_ref().metadata()?.len();
        let data = gguf::read_tokenizer(&mut reader, len)?;
        let specials = Specials::from_gguf(&data);
        let bpe = ByteBpe::from_gguf(data)?;
        let mut model = NativeModel::load(reader, len, s.context)?;
        match s.prefill.as_str() {
            "fp16" => model.set_fp16_prefill(true)?,
            "hybrid" => model.set_hybrid_prefill(true)?,
            "blocked" => model.set_blocked_prefill(true)?,
            _ => (),
        }
        Ok(Self {
            model,
            bpe,
            specials,
            used: false,
        })
    }

    pub fn status(&self) -> Value {
        json!({"context":self.model.capacity(),"position":self.model.position(),
            "metal_bytes":self.model.metal_allocated_bytes()})
    }

    fn tokenize(&self, req: &Value) -> io::Result<Vec<u32>> {
        if let Some(text) = req["prompt"].as_str() {
            return compute::text::encode(&self.bpe, text);
        }
        let messages = req["messages"]
            .as_array()
            .ok_or_else(|| bad("Supply messages, a prompt or token IDs"))?;
        let (last, prior) = messages
            .split_last()
            .ok_or_else(|| bad("Supply a user message"))?;
        if last["role"] != "user" {
            return Err(bad("End the conversation with a user message"));
        }
        let mut body =
            json!({"messages":[last],"enable_thinking":req["generation"]["enable_thinking"]});
        if let Some(tools) = req.get("tools") {
            body["tools"] = tools.clone();
        }
        let mut request = chat::Request::from_json(&body.to_string())?;
        let mut history = prior;
        let mut system = vec![];
        while let Some(first) = history.first() {
            if first["role"] != "system" && first["role"] != "developer" {
                break;
            }
            system.push(
                first["content"]
                    .as_str()
                    .ok_or_else(|| bad("Use a text system message"))?
                    .trim(),
            );
            history = &history[1..];
        }
        if !system.is_empty() {
            request.system = Some(system.join("\n"));
        }
        if history.is_empty() {
            return chat::prompt(&request, &self.specials, &self.bpe);
        }
        let mut parts = request.parts()?;
        let start = parts
            .iter()
            .position(|p| p.text == "user" && p.input)
            .and_then(|i| i.checked_sub(1))
            .ok_or_else(|| bad("Invalid conversation format"))?;
        let mut extra = Vec::new();
        for message in history {
            let role = message["role"]
                .as_str()
                .ok_or_else(|| bad("Supply a message role"))?;
            let text = message["content"]
                .as_str()
                .ok_or_else(|| bad("Use text messages"))?;
            let content = match role {
                "assistant" => text
                    .rsplit("</think>")
                    .next()
                    .unwrap()
                    .trim_start_matches('\n'),
                "user" => text,
                _ => {
                    return Err(bad(
                        "Use a leading system message followed by user and assistant messages",
                    ))
                }
            };
            extra.extend([
                chat::Part {
                    text: "<|im_start|>".into(),
                    input: false,
                },
                chat::Part {
                    text: role.into(),
                    input: true,
                },
                chat::Part {
                    text: "\n".into(),
                    input: false,
                },
                chat::Part {
                    text: content.trim().into(),
                    input: true,
                },
                chat::Part {
                    text: "<|im_end|>\n".into(),
                    input: false,
                },
            ]);
        }
        parts.splice(start..start, extra);
        let mut tokens = Vec::new();
        for part in parts {
            tokens.extend(self.specials.encode(&self.bpe, &part.text, !part.input)?);
        }
        Ok(tokens)
    }

    pub fn run(
        &mut self,
        s: &Settings,
        req: &Value,
        ids: &[u32],
        emit: &mut Emit<'_>,
    ) -> io::Result<Value> {
        let g = &req["generation"];
        let max = g["max_tokens"]
            .as_u64()
            .ok_or_else(|| bad("Set max_tokens"))? as usize;
        let f =
            |k: &str| -> io::Result<f32> { g[k].as_f64().map(|n| n as f32).ok_or_else(|| bad(k)) };
        let u = |k: &str| -> io::Result<u64> { g[k].as_u64().ok_or_else(|| bad(k)) };
        let params = Params {
            temperature: f("temperature")?,
            top_k: u("top_k")? as usize,
            top_p: f("top_p")?,
            min_p: f("min_p")?,
            presence_penalty: f("presence_penalty")?,
            frequency_penalty: f("frequency_penalty")?,
            repeat_penalty: f("repeat_penalty")?,
            penalty_last_n: u("penalty_last_n")? as usize,
            seed: u("seed")?,
        };
        params.validate()?;
        if req["validate"] == true {
            return Ok(self.status());
        }
        let owned;
        let input = if ids.is_empty() {
            owned = self.tokenize(req)?;
            &owned[..]
        } else {
            ids
        };
        if input.is_empty()
            || max == 0
            || input.len().saturating_add(max - 1) > self.model.capacity()
        {
            return Err(bad(
                "Supply a nonempty prompt and fit the output limit within the context",
            ));
        }
        self.model
            .set_sampling((params.temperature > 0.).then_some(params))?;
        self.model.set_attention_path(s.attention.parse()?)?;
        self.model.set_kv_sharing(s.kv_sharing.parse()?)?;
        self.model.set_matrix_reader(s.attention_matrix.parse()?)?;
        self.model
            .set_prefill_attention(s.prefill_attention.parse()?);
        if self.used {
            self.model.reset()?;
        }
        self.used = true;
        let mut id = self.model.greedy(input)?;
        let mut count = 0;
        let reason = loop {
            count += 1;
            let stop = qwen35::ends_generation(id, self.bpe.eos());
            let bytes = if stop {
                Vec::new()
            } else {
                self.specials.decode(&self.bpe, id)?
            };
            if !emit.token(id, &bytes) {
                break "cancelled";
            }
            if stop {
                break "stop";
            }
            if count == max {
                break "length";
            }
            id = self.model.greedy(&[id])?;
        };
        Ok(
            json!({"prompt_tokens":input.len(),"completion_tokens":count,"finish_reason":reason,
            "device":self.status()}),
        )
    }
}
