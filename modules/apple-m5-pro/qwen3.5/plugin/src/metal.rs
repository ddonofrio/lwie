use super::{
    delivery::Delivery,
    embeddings::{Input, DIMENSIONS, POOLING},
    tools::Calls,
    Settings,
};
use compute::{
    attention_dispatch::{ChunkedReader, MatrixReader},
    bpe::ByteBpe,
    chat::Specials,
    gguf,
    mtp::DraftVocab,
    native_model::{
        mtp::{stream_mtp, CatchUp, LoopStats, MtpHead},
        NativeModel, Planned,
    },
    qwen35,
    sample::Params,
};
use lwie_module_api::{output_budget, Emit, Fault, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::PathBuf;

/// Output rows every draft scores, before the request's own tokens.
const DRAFT_ROWS: u32 = 16_384;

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

/// A load whose settings, files and memory are checked. It holds no weight.
pub struct Prepared {
    settings: Settings,
    model: Planned<BufReader<File>>,
    bpe: ByteBpe,
    specials: Specials,
    /// The head's file, or why requests run plain steps.
    head: std::result::Result<PathBuf, String>,
}

impl Prepared {
    pub fn new(
        path: &str,
        settings: Settings,
        mut head: std::result::Result<PathBuf, String>,
    ) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let len = reader.get_ref().metadata()?.len();
        let data = gguf::read_tokenizer(&mut reader, len)?;
        let specials = Specials::from_gguf(&data);
        let bpe = ByteBpe::from_gguf(data)?;
        let model = Planned::new(reader, len, settings.context)?;
        if let Ok(file) = &head {
            if settings.mtp_head != "auto" {
                // A named head that exceeds the working set is a load error.
                MtpHead::check(&model, file)?;
            } else if !MtpHead::fits(&model, file)? {
                head = Err(
                    "The prediction head exceeds the Metal working set. Load a smaller context"
                        .into(),
                );
            }
        }
        Ok(Self {
            settings,
            model,
            bpe,
            specials,
            head,
        })
    }
}

pub struct State {
    model: NativeModel,
    bpe: ByteBpe,
    specials: Specials,
    head: Option<MtpHead>,
    /// The head's file, or why requests run plain steps.
    speculation: Value,
}

/// A text that the tokenizer refuses is the caller's. Its other errors are not.
fn encoding(error: io::Error) -> Fault {
    match error.kind() {
        io::ErrorKind::InvalidInput => Fault::invalid(error),
        _ => Fault::internal(error),
    }
}

/// Refuses token IDs of a client that the vocabulary does not have.
fn known(ids: &[u32]) -> Result<()> {
    match ids.iter().find(|&&id| u64::from(id) >= qwen35::VOCABULARY) {
        Some(id) => Err(Fault::invalid(format!(
            "Token {id} is outside the vocabulary of {} tokens",
            qwen35::VOCABULARY
        ))),
        None => Ok(()),
    }
}

/// The reply's longest length and how its tokens are chosen.
pub fn sampling(g: &Value) -> Result<(usize, Params)> {
    let max = g["max_tokens"]
        .as_u64()
        .ok_or_else(|| Fault::invalid("Set max_tokens"))? as usize;
    let f = |k: &str| -> Result<f32> {
        let number = g[k].as_f64().map(|n| n as f32);
        number.ok_or_else(|| Fault::invalid(k))
    };
    let u = |k: &str| -> Result<u64> { g[k].as_u64().ok_or_else(|| Fault::invalid(k)) };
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
    params.validate().map_err(Fault::invalid)?;
    Ok((max, params))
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

/// Whether a request drafts tokens. A pass reproduces chunked attention steps,
/// and an output of one or two tokens ends before a draft can repay its cost.
fn drafts(max: usize, attention: &str) -> bool {
    max > 2 && attention == "chunked"
}

/// Passes by width and, per proposer, the proposals carried and accepted.
fn report(stats: &LoopStats) -> Value {
    let source = |(passes, proposed, accepted): (usize, usize, usize)| json!({"passes":passes,"proposed":proposed,"accepted":accepted});
    json!({"passes":{"1":stats.passes[1],"2":stats.passes[2],"4":stats.passes[4],"8":stats.passes[8]},
        "lookup":source(stats.lookup),"head":source(stats.head),"drafted":stats.drafted})
}

impl State {
    pub fn open(prepared: Prepared) -> io::Result<Self> {
        let Prepared {
            settings: s,
            model,
            bpe,
            specials,
            head,
        } = prepared;
        let mut model = NativeModel::load_planned(model)?;
        let (head, speculation) = match head {
            Err(reason) => (None, json!({"enabled":false,"reason":reason})),
            Ok(file) => {
                model.enable_speculation()?;
                let mut head = MtpHead::load(&model, &file)?;
                head.set_variants(&[DraftVocab::Context(DRAFT_ROWS)])?;
                let info = json!({"enabled":true,"head":file,"head_bytes":head.resident_bytes()});
                (Some(head), info)
            }
        };
        model.set_prefill_width(s.prefill_width)?;
        match s.prefill.as_str() {
            "fp16" => {
                model.set_fp16_prefill(true)?;
                model.set_shared_prompt_blocks(s.prefill_shared_blocks)?;
            }
            "hybrid" => model.set_hybrid_prefill(true)?,
            "blocked" => model.set_blocked_prefill(true)?,
            _ => (),
        }
        Ok(Self {
            model,
            bpe,
            specials,
            head,
            speculation,
        })
    }

    pub fn status(&self) -> Value {
        json!({"context":self.model.capacity(),"position":self.model.position(),
            "metal_bytes":self.model.metal_allocated_bytes(),"speculation":self.speculation,
            "prefix_snapshot_bytes":self.model.prefix_snapshot_bytes()})
    }

    /// The prompt's IDs and the lengths that later prompts are likely to share.
    fn tokenize(&self, req: &Value) -> Result<(Vec<u32>, Vec<usize>)> {
        if let Some(text) = req["prompt"].as_str() {
            let tokens = compute::text::encode(&self.bpe, text).map_err(encoding)?;
            return Ok((tokens, Vec::new()));
        }
        let prompt = crate::template::render(req).map_err(Fault::invalid)?;
        let mut tokens = Vec::new();
        let mut ends = vec![0];
        for part in &prompt.parts {
            let encoded = self.specials.encode(&self.bpe, &part.text, !part.input);
            tokens.extend(encoded.map_err(encoding)?);
            ends.push(tokens.len());
        }
        Ok((tokens, prompt.stable.iter().map(|&n| ends[n]).collect()))
    }

    /// Set the session controls of a request, except the attention reader,
    /// which a session with a head accepts only after a reset.
    fn apply(&mut self, s: &Settings) -> io::Result<()> {
        self.model
            .set_chunked_reader(match s.chunked_reader.as_str() {
                "serial" => ChunkedReader::Serial,
                "split" => ChunkedReader::Split,
                _ => ChunkedReader::Auto,
            });
        self.model.set_kv_sharing(s.kv_sharing.parse()?)?;
        // Passes must score each position as a plain step does. The matrix
        // reader rounds queries to FP16, so automatic selection leaves it out.
        let matrix = if self.head.is_some() && s.attention_matrix == "auto" {
            MatrixReader::Off
        } else {
            s.attention_matrix.parse()?
        };
        self.model.set_matrix_reader(matrix)?;
        self.model
            .set_prefill_attention(s.prefill_attention.parse()?);
        Ok(())
    }

    /// Emit the final hidden state of each input. Every input starts from a
    /// reset, and the next generation request resets again. A loaded head
    /// takes no part: it starts over after each generation prompt.
    pub fn embed(
        &mut self,
        s: &Settings,
        inputs: &[Input<'_>],
        emit: &mut Emit<'_>,
    ) -> Result<Value> {
        // Special spellings parse as their tokens, as in llama.cpp.
        let mut prompts = Vec::with_capacity(inputs.len());
        for input in inputs {
            let tokens = match input {
                Input::Text(text) => {
                    let encoded = self.specials.encode(&self.bpe, text, true);
                    Cow::Owned(encoded.map_err(encoding)?)
                }
                Input::Ids(ids) => {
                    known(ids)?;
                    Cow::Borrowed(*ids)
                }
            };
            output_budget(self.model.capacity(), tokens.len(), 1)?;
            prompts.push(tokens);
        }
        // An active sampler turns off the fastest prompt routes. Generation
        // sets its own on every request.
        self.model.set_sampling(None)?;
        self.apply(s)?;
        for (index, tokens) in prompts.iter().enumerate() {
            self.model.start_afresh()?;
            self.model.set_attention_path(s.attention.parse()?)?;
            let values = self.model.hidden(tokens)?;
            if !emit.vector(index as u32, &values) {
                return Err(Fault::internal("Embedding cancelled"));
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
    ) -> Result<Value> {
        let (max, params) = sampling(&req["generation"])?;
        let (owned, stable) = if ids.is_empty() {
            self.tokenize(req)?
        } else {
            Default::default()
        };
        known(ids)?;
        let input = if ids.is_empty() { &owned[..] } else { ids };
        if max == 0 {
            return Err(Fault::invalid("Set max_tokens to a positive integer"));
        }
        let max = output_budget(self.model.capacity(), input.len(), max)?;
        self.model
            .set_sampling((params.temperature > 0.).then_some(params))?;
        self.apply(s)?;
        let measured = req.get("native_timing").and_then(Value::as_bool) == Some(true);
        let reset_start = native_phase_clock(measured && self.model.position() != 0);
        // The benchmark build measures a fixed depth on greedy timed requests.
        let fixed_depth = cfg!(feature = "bench-mtp")
            && self.head.is_some()
            && measured
            && params.temperature == 0.0
            && input.len() < self.model.capacity();
        // A session with a head accepts another reader only at its first
        // position, and the fixed depth feeds the head the whole prompt.
        let whole = fixed_depth || (self.head.is_some() && s.attention != "chunked");
        self.model.set_prefix_snapshots(s.prefix_snapshots)?;
        let reused = if whole {
            // Drops the copies and keeps their memory for the next request.
            self.model.reset()?;
            0
        } else {
            self.model.begin(input, &stable)?
        };
        self.model.set_attention_path(s.attention.parse()?)?;
        let prefill_start = native_phase_clock(measured);
        #[cfg(feature = "bench-mtp")]
        if let Some(head) = self.head.as_mut().filter(|_| fixed_depth) {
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
        let calls = if req["messages"].is_array() && ids.is_empty() {
            Calls::new(&req["tools"], req["generation"]["enable_thinking"] != false)
        } else {
            None
        };
        let head = self.head.as_mut().filter(|_| drafts(max, &s.attention));
        let (bpe, specials) = (&self.bpe, &self.specials);
        let mut sink = |id: u32, bytes: &[u8]| emit.token(id, bytes);
        let mut delivery = Delivery::new(max, calls, &mut sink);
        let mut deliver = |id: u32| -> io::Result<bool> {
            Ok(if qwen35::ends_generation(id, bpe.eos()) {
                delivery.token(id, None)
            } else {
                delivery.token(id, Some(&specials.decode(bpe, id)?))
            })
        };
        let model = &mut self.model;
        let mut passes = None;
        let mut id = model.prompt(input)?;
        let prefill_end = native_phase_clock(measured);
        if let Some(head) = head {
            // The head prepares once the first token is on its way.
            if deliver(id)? {
                head.follow(model, id)?;
                passes = Some(stream_mtp(
                    model,
                    head,
                    input,
                    id,
                    max - 1,
                    CatchUp::Lazy,
                    deliver,
                )?);
            }
        } else {
            while deliver(id)? {
                id = model.greedy(&[id])?;
            }
        }
        let mut result = delivery.finish();
        result["prompt_tokens"] = json!(input.len());
        result["cached_tokens"] = json!(reused);
        result["device"] = self.status();
        if let Some(stats) = passes {
            result["speculation"] = report(&stats);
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
    fn short_outputs_and_other_attention_readers_take_plain_steps() {
        assert!(!drafts(1, "chunked") && !drafts(2, "chunked"));
        assert!(drafts(3, "chunked"));
        assert!(!drafts(1024, "legacy"));
    }
    #[test]
    fn only_a_refused_text_is_the_callers_error() {
        use lwie_module_api::FaultKind;
        let kind = |kind| encoding(io::Error::new(kind, "text")).kind;
        assert_eq!(kind(io::ErrorKind::InvalidInput), FaultKind::Invalid);
        assert_eq!(kind(io::ErrorKind::InvalidData), FaultKind::Internal);
    }
    #[test]
    fn a_token_outside_the_vocabulary_is_the_callers_error() {
        let last = qwen35::VOCABULARY as u32 - 1;
        known(&[0, last]).unwrap();
        let error = known(&[0, last + 1]).unwrap_err();
        assert_eq!(error.kind, lwie_module_api::FaultKind::Invalid);
        assert!(error.message.contains("Token 248320 is outside"));
    }
    #[test]
    fn native_clocks_are_opt_in_and_monotonic() {
        assert_eq!(native_phase_clock(false), None);
        let start = native_phase_clock(true).unwrap();
        assert!(start > 0 && native_phase_clock(true).unwrap() >= start);
    }
}
