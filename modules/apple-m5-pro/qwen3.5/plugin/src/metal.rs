use super::{delivery::Delivery, tools::Calls, Settings};
use compute::{
    attention_dispatch::{ChunkedReader, MatrixReader},
    bpe::ByteBpe,
    chat::Specials,
    gguf,
    mtp::DraftVocab,
    native_model::{
        mtp::{prefill_with_head_as, stream_mtp, CatchUp, LoopStats, MtpHead, PrefillHead},
        NativeModel,
    },
    qwen35,
    sample::Params,
};
use lwie_module_api::{output_budget, Emit};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::{Path, PathBuf};

/// The standalone head's file name beside the model.
const HEAD_FILE: &str = "nextn-only.gguf";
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

pub struct State {
    model: NativeModel,
    bpe: ByteBpe,
    specials: Specials,
    used: bool,
    head: Option<MtpHead>,
    /// The head's file, or why requests run plain steps.
    speculation: Value,
}

/// The head beside the model, as named or behind a symbolic link.
fn neighbor(model: &Path) -> Option<PathBuf> {
    [Some(model.to_owned()), model.canonicalize().ok()]
        .into_iter()
        .flatten()
        .filter_map(|p| Some(p.parent()?.join(HEAD_FILE)))
        .find(|p| p.is_file())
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

/// Passes by width and, per proposer, the proposals carried and accepted.
fn report(stats: &LoopStats) -> Value {
    let source = |(passes, proposed, accepted): (usize, usize, usize)| json!({"passes":passes,"proposed":proposed,"accepted":accepted});
    json!({"passes":{"1":stats.passes[1],"2":stats.passes[2],"4":stats.passes[4],"8":stats.passes[8]},
        "lookup":source(stats.lookup),"head":source(stats.head),"drafted":stats.drafted})
}

impl State {
    pub fn open(path: &str, s: &Settings) -> io::Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let len = reader.get_ref().metadata()?.len();
        let data = gguf::read_tokenizer(&mut reader, len)?;
        let specials = Specials::from_gguf(&data);
        let bpe = ByteBpe::from_gguf(data)?;
        let mut model = NativeModel::load(reader, len, s.context)?;
        let named = !matches!(s.mtp_head.as_str(), "auto" | "off");
        let (file, plain) = match s.mtp_head.as_str() {
            "off" => (None, "Disabled by mtp_head=off".to_owned()),
            "auto" => (
                neighbor(Path::new(path)),
                format!("Place {HEAD_FILE} beside the model"),
            ),
            file => (Some(file.into()), String::new()),
        };
        let (head, speculation) = match file {
            None => (None, json!({"enabled":false,"reason":plain})),
            // A named head that exceeds the working set is a load error.
            Some(file) if !named && !MtpHead::fits(&model, &file)? => (
                None,
                json!({"enabled":false,"reason":"The prediction head exceeds the Metal working set. Load a smaller context"}),
            ),
            Some(file) => {
                model.enable_speculation()?;
                let mut head = MtpHead::load(&model, &file)?;
                head.set_variants(&[DraftVocab::Context(DRAFT_ROWS)])?;
                let info = json!({"enabled":true,"head":file,"head_bytes":head.resident_bytes()});
                (Some(head), info)
            }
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
            head,
            speculation,
        })
    }

    pub fn status(&self) -> Value {
        json!({"context":self.model.capacity(),"position":self.model.position(),
            "metal_bytes":self.model.metal_allocated_bytes(),"speculation":self.speculation})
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
        let measured = req.get("native_timing").and_then(Value::as_bool) == Some(true);
        let reset_start = native_phase_clock(measured && self.used);
        if self.used {
            self.model.reset()?;
        }
        self.used = true;
        let prefill_start = native_phase_clock(measured);
        // The benchmark build measures a fixed depth on greedy timed requests.
        #[cfg(feature = "bench-mtp")]
        if let Some(head) = self.head.as_mut().filter(|_| {
            measured && params.temperature == 0.0 && input.len() < self.model.capacity()
        }) {
            use compute::native_model::mtp::fixed;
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
            Calls::new(&req["tools"], g["enable_thinking"] != false)
        } else {
            None
        };
        // A pass reproduces chunked attention steps. One output needs no draft.
        let head = self
            .head
            .as_mut()
            .filter(|_| max > 1 && s.attention == "chunked");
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
        let prefill_end;
        if let Some(head) = head {
            let first = prefill_with_head_as(model, head, input, PrefillHead::Empty)?;
            prefill_end = native_phase_clock(measured);
            if deliver(first)? {
                passes = Some(stream_mtp(
                    model,
                    head,
                    input,
                    first,
                    max - 1,
                    CatchUp::Lazy,
                    deliver,
                )?);
            }
        } else {
            let mut id = model.greedy(input)?;
            prefill_end = native_phase_clock(measured);
            while deliver(id)? {
                id = model.greedy(&[id])?;
            }
        }
        let mut result = delivery.finish();
        result["prompt_tokens"] = json!(input.len());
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
    fn the_head_is_found_beside_the_model_and_behind_a_link() {
        let dir = std::env::temp_dir().join(format!("lwie-head-{}", std::process::id()));
        let (store, links) = (dir.join("store"), dir.join("links"));
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&links).unwrap();
        std::fs::write(store.join("model.gguf"), b"").unwrap();
        let link = links.join("model.gguf");
        std::os::unix::fs::symlink(store.join("model.gguf"), &link).unwrap();
        assert_eq!(neighbor(&link), None);
        std::fs::write(store.join(HEAD_FILE), b"").unwrap();
        let real = store.canonicalize().unwrap().join(HEAD_FILE);
        assert_eq!(neighbor(&link), Some(real));
        std::fs::write(links.join(HEAD_FILE), b"").unwrap();
        assert_eq!(neighbor(&link), Some(links.join(HEAD_FILE)));
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn native_clocks_are_opt_in_and_monotonic() {
        assert_eq!(native_phase_clock(false), None);
        let start = native_phase_clock(true).unwrap();
        assert!(start > 0 && native_phase_clock(true).unwrap() >= start);
    }
}
