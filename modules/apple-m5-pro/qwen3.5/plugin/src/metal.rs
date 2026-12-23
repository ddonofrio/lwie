use super::{
    embeddings::{Input, DIMENSIONS, POOLING},
    tools::Calls,
    Settings,
};
use compute::{
    attention_dispatch::ChunkedReader, bpe::ByteBpe, chat::Specials, gguf,
    native_model::NativeModel, qwen35, sample::Params,
};
use lwie_module_api::{output_budget, Emit};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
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
        let parts = crate::template::render(req).map_err(|e| bad(&e))?;
        let mut tokens = Vec::new();
        for part in parts {
            tokens.extend(self.specials.encode(&self.bpe, &part.text, !part.input)?);
        }
        Ok(tokens)
    }

    /// Set the session controls of a request.
    fn apply(&mut self, s: &Settings) -> io::Result<()> {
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
        Ok(())
    }

    /// Emit the final hidden state of each input. Every input starts from a
    /// reset, and the next generation request resets again.
    pub fn embed(
        &mut self,
        s: &Settings,
        inputs: &[Input<'_>],
        emit: &mut Emit<'_>,
    ) -> io::Result<Value> {
        #[cfg(feature = "bench-mtp")]
        if self.head.is_some() {
            return Err(bad("Load without mtp_head to use embeddings"));
        }
        // Special spellings parse as their tokens, as in llama.cpp.
        let mut prompts = Vec::with_capacity(inputs.len());
        for input in inputs {
            let tokens = match input {
                Input::Text(text) => Cow::Owned(self.specials.encode(&self.bpe, text, true)?),
                Input::Ids(ids) => Cow::Borrowed(*ids),
            };
            output_budget(self.model.capacity(), tokens.len(), 1).map_err(|e| bad(&e))?;
            prompts.push(tokens);
        }
        // An active sampler turns off the fastest prompt routes. Generation
        // sets its own on every request.
        self.model.set_sampling(None)?;
        self.apply(s)?;
        for (index, tokens) in prompts.iter().enumerate() {
            if self.used {
                self.model.reset()?;
            }
            self.used = true;
            let values = self.model.hidden(tokens)?;
            if !emit.vector(index as u32, &values) {
                return Err(bad("Embedding cancelled"));
            }
        }
        Ok(
            json!({"prompt_tokens":prompts.iter().map(|p| p.len()).sum::<usize>(),
            "dimensions":DIMENSIONS,"pooling":POOLING,"device":self.status()}),
        )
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
        if max == 0 {
            return Err(bad("Set max_tokens to a positive integer"));
        }
        let max = output_budget(self.model.capacity(), input.len(), max).map_err(|e| bad(&e))?;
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
        self.apply(s)?;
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
        let mut calls = if req["messages"].is_array() && ids.is_empty() {
            Calls::new(&req["tools"], g["enable_thinking"] != false)
        } else {
            None
        };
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
            let delivered = match &mut calls {
                Some(calls) => emit.token(id, &calls.push(&bytes)),
                None => emit.token(id, &bytes),
            };
            if !delivered {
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
        if let Some(calls) = calls {
            let (tool_calls, text) = calls.finish();
            result["tool_calls"] = json!(tool_calls);
            result["unparsed_text"] = json!(String::from_utf8_lossy(&text));
        }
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
}
