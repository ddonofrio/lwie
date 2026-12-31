use super::{
    delivery::Delivery,
    embeddings::{Input, DIMENSIONS, POOLING},
    logprobs::{Asked, Phases, Records},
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
    sample::{Params, Rule},
};
use lwie_grammar::{Marks, Outline, Vocabulary};
use lwie_module_api::{output_budget, Emit, Fault, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::PathBuf;
use std::sync::OnceLock;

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

/// The tokenizer of a model with its special tokens.
pub struct Text {
    bpe: ByteBpe,
    specials: Specials,
    /// The tokens as the grammars of the replies read them. The first request that declares
    /// its output prepares them.
    vocabulary: OnceLock<std::result::Result<Vocabulary, String>>,
}

/// The rule of one reply, as the sampler asks it.
struct Held(lwie_grammar::Rule);

impl Rule for Held {
    fn admitted(&mut self, reply: &[u32]) -> io::Result<Option<Vec<u32>>> {
        self.0.admitted(reply).map_err(io::Error::other)
    }
}

impl Text {
    /// Read it alone, without a weight.
    pub fn open(path: &str) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let len = reader.get_ref().metadata()?.len();
        Self::read(&mut reader, len)
    }

    fn read(reader: &mut BufReader<File>, len: u64) -> io::Result<Self> {
        let data = gguf::read_tokenizer(reader, len)?;
        let specials = Specials::from_gguf(&data);
        let bpe = ByteBpe::from_gguf(data)?;
        Ok(Self {
            bpe,
            specials,
            vocabulary: OnceLock::new(),
        })
    }

    /// The rule that a request asks for, if it leaves its reply less than free.
    fn rule(&self, req: &Value) -> Result<Option<Held>> {
        if !req["messages"].is_array() {
            return Ok(None);
        }
        let Some(outline) = Outline::read(req).map_err(Fault::invalid)? else {
            return Ok(None);
        };
        let vocabulary = self.vocabulary.get_or_init(|| self.read_vocabulary());
        let vocabulary = vocabulary.as_ref().map_err(Fault::internal)?;
        let rule = vocabulary.rule(&outline, thinks(req));
        Ok(Some(Held(rule.map_err(Fault::invalid)?)))
    }

    fn read_vocabulary(&self) -> std::result::Result<Vocabulary, String> {
        let count = qwen35::VOCABULARY as usize;
        let find = |name: &str| {
            let id = (0..count as u32).find(|&id| self.specials.spelling(id) == Some(name));
            id.ok_or_else(|| format!("The model has no token {name}"))
        };
        let eos = self.bpe.eos();
        let others = (0..count as u32).filter(|&id| id != eos && qwen35::ends_generation(id, eos));
        let marks = Marks {
            think_end: find("</think>")?,
            tool_call: find("<tool_call>")?,
            tool_call_end: find("</tool_call>")?,
            ends: [eos].into_iter().chain(others).collect(),
            calls_in_reasoning: false,
        };
        Vocabulary::new(count, marks, |id| match self.specials.spelling(id) {
            Some(name) => Err(name.into()),
            None => self.bpe.decode_bytes(id).map_err(|_| Vec::new()),
        })
    }

    /// The prompt's IDs and the lengths that later prompts are likely to share.
    pub fn tokenize(&self, req: &Value) -> Result<(Vec<u32>, Vec<usize>)> {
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
}

/// A load whose settings, files and memory are checked. It holds no weight.
pub struct Prepared {
    settings: Settings,
    model: Planned<BufReader<File>>,
    text: Text,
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
        let text = Text::read(&mut reader, len)?;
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
            text,
            head,
        })
    }
}

pub struct State {
    model: NativeModel,
    text: Text,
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

/// Whether the reply starts inside the reasoning.
fn thinks(req: &Value) -> bool {
    req["generation"]["enable_thinking"] != false
}

/// The highest admitted score, for a reply that keeps to a rule.
fn highest(params: Params) -> Params {
    Params {
        temperature: 0.,
        top_k: 1,
        top_p: 1.,
        min_p: 0.,
        presence_penalty: 0.,
        frequency_penalty: 0.,
        repeat_penalty: 1.,
        ..params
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
            text,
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
        // Without it a request after a pause waits for the memory.
        match &head {
            Some(head) => head.keep_ready(&mut model)?,
            None => model.keep_ready()?,
        };
        Ok(Self {
            model,
            text,
            head,
            speculation,
        })
    }

    pub fn status(&self) -> Value {
        json!({"context":self.model.capacity(),"position":self.model.position(),
            "metal_bytes":self.model.metal_allocated_bytes(),"speculation":self.speculation,
            "prefix_snapshot_bytes":self.model.prefix_snapshot_bytes(),
            "prompt_forms":self.model.prompt_forms().names()})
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
        self.model
            .set_matrix_reader(matrix_reader(&s.attention_matrix, self.head.is_some())?)?;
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
        self.model.arrive();
        // Special spellings parse as their tokens, as in llama.cpp.
        let mut prompts = Vec::with_capacity(inputs.len());
        for input in inputs {
            let tokens = match input {
                Input::Text(text) => {
                    let encoded = self.text.specials.encode(&self.text.bpe, text, true);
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
        let asked = Asked::read(req)?;
        self.model.arrive();
        let (owned, stable) = if ids.is_empty() {
            self.text.tokenize(req)?
        } else {
            Default::default()
        };
        known(ids)?;
        let input = if ids.is_empty() { &owned[..] } else { ids };
        if max == 0 {
            return Err(Fault::invalid("Set max_tokens to a positive integer"));
        }
        let max = output_budget(self.model.capacity(), input.len(), max)?;
        let rule = if ids.is_empty() {
            self.text.rule(req)?
        } else {
            None
        };
        let held = rule.is_some();
        let sampled = (params.temperature > 0.).then_some(params);
        self.model
            .set_sampling(sampled.or(held.then(|| highest(params))))?;
        if let Some(rule) = rule {
            self.model.set_rule(Box::new(rule), input.len())?;
        }
        self.apply(s)?;
        let measured = req.get("native_timing").and_then(Value::as_bool) == Some(true);
        let reset_start = native_phase_clock(measured && self.model.position() != 0);
        // The benchmark build measures a fixed depth on greedy timed requests.
        let fixed_depth = cfg!(feature = "bench-mtp")
            && !held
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
        if let Some(asked) = asked {
            let mut result = self.run_scored(req, ids, input, max, asked, emit)?;
            result["cached_tokens"] = json!(if asked.prompt { 0 } else { reused });
            return Ok(result);
        }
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
                let stop = qwen35::ends_generation(id, self.text.bpe.eos());
                let bytes = if stop {
                    Vec::new()
                } else {
                    self.text.specials.decode(&self.text.bpe, id)?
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
            Calls::new(&req["tools"], thinks(req), held)
        } else {
            None
        };
        let head = self.head.as_mut().filter(|_| drafts(max, &s.attention));
        let Text { bpe, specials, .. } = &self.text;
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

    /// The rest of `run` for a request that asks for the scores of its tokens, once its
    /// settings are in force. It writes without drafts, because the rows of a pass stay
    /// inside the drafted loop, and reads the whole vocabulary for every token with a record.
    fn run_scored(
        &mut self,
        req: &Value,
        ids: &[u32],
        input: &[u32],
        max: usize,
        asked: Asked,
        emit: &mut Emit<'_>,
    ) -> Result<Value> {
        let chat = req["messages"].is_array() && ids.is_empty();
        // The session already holds this rule. A prompt read below needs it again.
        let rule = if chat { self.text.rule(req)? } else { None };
        let held = rule.is_some();
        let thinking = chat && thinks(req);
        let calls = if chat {
            Calls::new(&req["tools"], thinking, held)
        } else {
            None
        };
        let mut records = Records::new(asked, Phases::new(thinking, calls.is_some()));
        let model = &mut self.model;
        let Text { bpe, specials, .. } = &self.text;
        let spell = |id: u32| specials.decode(bpe, id).unwrap_or_default();
        let mut id = if asked.prompt {
            // One plain step for each token leaves the row that judges the next one. The
            // sampler and the rule wait for the last, whose choice begins the reply.
            let sampler = model.sampling();
            model.set_sampling(None)?;
            model.reset()?;
            for pair in input.windows(2) {
                model.greedy(&pair[..1])?;
                records.read(&model.scores()?, pair[1], spell(pair[1]))?;
            }
            model.set_sampling(sampler)?;
            if let Some(rule) = rule {
                model.set_rule(Box::new(rule), input.len())?;
            }
            model.greedy(&input[input.len() - 1..])?
        } else {
            model.prompt(input)?
        };
        let mut sink = |id: u32, bytes: &[u8]| emit.token(id, bytes);
        let mut delivery = Delivery::new(max, calls, &mut sink);
        let mut position = input.len();
        loop {
            let end = qwen35::ends_generation(id, bpe.eos());
            if asked.generated.is_some() {
                records.wrote(&model.scores()?, position, id, end, spell)?;
            }
            let more = if end {
                delivery.token(id, None)
            } else {
                delivery.token(id, Some(&specials.decode(bpe, id)?))
            };
            if !more {
                break;
            }
            id = model.greedy(&[id])?;
            position += 1;
        }
        let mut result = delivery.finish();
        result["prompt_tokens"] = json!(input.len());
        result["device"] = self.status();
        records.finish(&mut result, &req["generation"], held);
        Ok(result)
    }
}

/// With a head, automatic selection gives a position the same reader in a plain
/// step as in a pass.
fn matrix_reader(setting: &str, head: bool) -> io::Result<MatrixReader> {
    if head && setting == "auto" {
        return Ok(MatrixReader::drafted());
    }
    setting.parse()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_head_changes_only_the_automatic_matrix_reader() {
        let reader = |setting, head| matrix_reader(setting, head).unwrap();
        assert_eq!(reader("auto", true), MatrixReader::drafted());
        assert_eq!(reader("auto", false), MatrixReader::auto());
        for setting in ["off", "always", "lanes:100", "from:100"] {
            assert_eq!(reader(setting, true), reader(setting, false));
        }
        assert!(matrix_reader("on", true).is_err());
    }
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
