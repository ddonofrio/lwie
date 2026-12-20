use super::Settings;
use compute::{
    attention_dispatch::ChunkedReader,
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
    #[cfg(feature = "bench-mtp")]
    head: Option<compute::native_model::mtp::MtpHead>,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

fn chat_parts(req: &Value) -> io::Result<Vec<chat::Part>> {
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
    match req["template"].as_str() {
        Some("qwen35") if system.len() <= 1 => (),
        Some("qwen35") => return Err(bad("Combine the system instructions into one message")),
        Some("qwen35-merged-system") => (),
        _ => return Err(bad("Select a supported Qwen3.5 chat template")),
    }
    if !system.is_empty() {
        request.system = Some(system.join("\n"));
    }
    if history.is_empty() {
        return request.parts();
    }
    let mut parts = request.parts()?;
    let start = parts
        .windows(2)
        .rposition(|pair| {
            !pair[0].input
                && pair[0].text.ends_with("<|im_start|>")
                && pair[1].input
                && pair[1].text == "user"
        })
        .map(|i| i + 1)
        .ok_or_else(|| bad("Invalid conversation format"))?;
    let mut extra = Vec::new();
    if history.len() % 2 != 0 {
        return Err(bad("Supply complete user and assistant turns"));
    }
    for (i, message) in history.iter().enumerate() {
        let role = message["role"]
            .as_str()
            .ok_or_else(|| bad("Supply a message role"))?;
        let text = message["content"]
            .as_str()
            .ok_or_else(|| bad("Use text messages"))?;
        if role != ["user", "assistant"][i % 2] {
            return Err(bad("Alternate user and assistant messages"));
        }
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
                text: "<|im_end|>\n<|im_start|>".into(),
                input: false,
            },
        ]);
    }
    parts.splice(start..start, extra);
    Ok(parts)
}

// Use the observer's timebase. Ordinary generation takes the clock-free branch.
fn native_phase_clock(enabled: bool) -> Option<u64> {
    enabled.then(|| {
        let mut t = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: t is writable and CLOCK_MONOTONIC is a valid system clock.
        let result = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
        assert_eq!(result, 0);
        t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
    })
}

impl State {
    pub fn open(path: &str, s: &Settings) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let len = reader.get_ref().metadata()?.len();
        let data = gguf::read_tokenizer(&mut reader, len)?;
        let specials = Specials::from_gguf(&data);
        let bpe = ByteBpe::from_gguf(data)?;
        let mut model = NativeModel::load(reader, len, s.context)?;
        #[cfg(feature = "bench-mtp")]
        let head = if s.mtp_head.is_empty() {
            None
        } else {
            model.enable_speculation()?;
            let mut head = compute::native_model::mtp::MtpHead::load(&model, &s.mtp_head)?;
            head.set_variants(&[compute::mtp::DraftVocab::Context(16384)])?;
            Some(head)
        };
        model.set_prefill_width(s.prefill_width)?;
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
            #[cfg(feature = "bench-mtp")]
            head,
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
        let parts = chat_parts(req)?;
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
        #[cfg(feature = "bench-mtp")]
        if self.head.is_some()
            && (params.temperature != 0.0
                || req["native_timing"] != true
                || input.len() + max > self.model.capacity())
        {
            return Err(bad(
                "Use greedy native MTP measurement and reserve the full output budget",
            ));
        }
        self.model
            .set_sampling((params.temperature > 0.).then_some(params))?;
        self.model
            .set_chunked_reader(match s.chunked_reader.as_str() {
                "serial" => ChunkedReader::Serial,
                "split" => ChunkedReader::Split,
                _ => ChunkedReader::Auto,
            });
        self.model.set_attention_path(s.attention.parse()?)?;
        self.model.set_kv_sharing(s.kv_sharing.parse()?)?;
        self.model.set_matrix_reader(s.attention_matrix.parse()?)?;
        self.model
            .set_prefill_attention(s.prefill_attention.parse()?);
        let measured = req.get("native_timing").and_then(Value::as_bool) == Some(true);
        let reset_start = native_phase_clock(measured && self.used);
        if self.used {
            self.model.reset()?;
        }
        self.used = true;
        let prefill_start = native_phase_clock(measured);
        #[cfg(feature = "bench-mtp")]
        if let Some(head) = &mut self.head {
            use compute::native_model::mtp::{fixed, prefill_with_head_as, PrefillHead};
            let first = prefill_with_head_as(&mut self.model, head, input, PrefillHead::Auto)?;
            let finish = native_phase_clock(true).unwrap();
            let begin = prefill_start.unwrap();
            let mut count = 0;
            let mut reason = "length";
            let mut deliver = |id| {
                count += 1;
                let stop = qwen35::ends_generation(id, self.bpe.eos());
                let bytes = if stop {
                    Vec::new()
                } else {
                    self.specials.decode(&self.bpe, id)?
                };
                if !emit.token(id, &bytes) {
                    reason = "cancelled";
                    return Ok(false);
                }
                if stop {
                    reason = "stop";
                    return Ok(false);
                }
                Ok(true)
            };
            let steps = if deliver(first)? {
                fixed::run(&mut self.model, head, input, first, max - 1, deliver)?
            } else {
                Vec::new()
            };
            let rows: Vec<_>=steps.into_iter().map(|s|json!({"depth":s.proposed,"proposed":s.proposed,"accepted":s.accepted,"rejected":s.proposed-s.accepted,"bonus":s.bonus,"fallback":s.fallback,"draft_ns":s.draft_ns,"verify_ns":s.verify_ns})).collect();
            return Ok(
                json!({"prompt_tokens":input.len(),"completion_tokens":count,"finish_reason":reason,
                "device":self.status(),"mtp_steps":rows,
                "native_timing":{"prefill_start_ns":begin,"prefill_end_ns":finish,"reset_ns":reset_start.map_or(0, |t| begin-t)}}),
            );
        }
        let mut id = self.model.greedy(input)?;
        let prefill_end = native_phase_clock(measured);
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
        let mut result = json!({"prompt_tokens":input.len(),"completion_tokens":count,"finish_reason":reason,
            "device":self.status()});
        if let (Some(a), Some(z)) = (prefill_start, prefill_end) {
            result["native_timing"] = json!({"prefill_start_ns":a,"prefill_end_ns":z,
                "reset_ns":reset_start.map_or(0, |t| a-t)});
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_clocks_are_opt_in_and_monotonic() {
        assert_eq!(native_phase_clock(false), None);
        let start = native_phase_clock(true).unwrap();
        assert!(start > 0 && native_phase_clock(true).unwrap() >= start);
    }

    #[test]
    fn history_preserves_user_delimiters_and_closes_system_before_turn_one() {
        let mut req = json!({"template":"qwen35","generation":{"enable_thinking":false},"messages":[
 {"role":"system","content":"user"},{"role":"user","content":"a"},
 {"role":"assistant","content":"<think>discarded</think>\nb"},{"role":"user","content":"user"}]});
        let s: String = chat_parts(&req)
            .unwrap()
            .into_iter()
            .map(|p| p.text)
            .collect();
        assert_eq!(s,"<|im_start|>system\nuser<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\nb<|im_end|>\n<|im_start|>user\nuser<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        req["messages"][1]["role"] = json!("developer");
        assert!(chat_parts(&req).is_err());
        req["messages"].as_array_mut().unwrap().remove(2);
        req["template"] = json!("qwen35-merged-system");
        assert!(chat_parts(&req)
            .unwrap()
            .iter()
            .any(|p| p.input && p.text == "user\na"));
        req["template"] = json!("other");
        assert!(chat_parts(&req).is_err());
    }
}
