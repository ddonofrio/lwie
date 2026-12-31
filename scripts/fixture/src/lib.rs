//! Explicit test library. The production library scanner only matches lwie_module_*.
use lwie_module_api::{output_budget, Counter, Emit, Fault, Module, Result};
use serde_json::{json, Value};

struct Fixture;

/// Add made-up scores to the `result` of a request that asks for them. Each of `tokens` is
/// a generated token with its phase, and each byte of the question a token of the prompt.
fn score<'a>(
    result: &mut Value,
    req: &Value,
    question: &str,
    tokens: impl Iterator<Item = (&'a [u8], &'static str)>,
) {
    let (generated, prompt) = (req["logprobs"] == true, req["lwie_prompt_logprobs"] == true);
    if !generated && !prompt {
        return;
    }
    let logprob = |n: usize| -0.25 * (n + 1) as f64;
    let read = question.as_bytes();
    result["prompt_tokens"] = json!(read.len());
    if generated {
        let top = req["top_logprobs"].as_u64().unwrap_or(0) as usize;
        let records = tokens.enumerate().map(|(i, (bytes, phase))| {
            let mut record = json!({"id":i,"position":read.len() + i,"bytes":bytes,"logprob":logprob(i),
                "rank":1,"entropy":0.5,"margin":0.25,"phase":phase});
            if top > 0 {
                let others = (1..top)
                    .map(|n| json!({"id":100 + n,"bytes":b"?","logprob":logprob(i + n)}));
                let own = json!({"id":i,"bytes":bytes,"logprob":logprob(i)});
                record["top"] = std::iter::once(own).chain(others).collect();
            }
            record
        });
        result["logprobs"] = records.collect();
    }
    if prompt {
        let read = read.get(1..).unwrap_or_default();
        let column = |value: &dyn Fn(usize) -> Value| (0..read.len()).map(value).collect::<Value>();
        result["prompt_logprobs"] = json!({"first_position":1,"ids":read,
            "bytes":column(&|i| json!([read[i]])),"logprob":column(&|i| json!(logprob(i))),
            "rank":column(&|i| json!(i + 1)),"entropy":column(&|_| json!(0.5)),
            "margin":column(&|_| json!(0.25))});
    }
    result["sampling"] = req["generation"].clone();
    result["sampling"]["rule"] = json!(!req["response_format"].is_null());
}

impl Module for Fixture {
    type Prepared = ();
    fn describe() -> Value {
        #[cfg(target_os = "macos")]
        let hardware = String::from_utf8(
            std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .unwrap()
                .stdout,
        )
        .unwrap()
        .trim()
        .to_owned();
        #[cfg(not(target_os = "macos"))]
        let hardware = std::env::consts::ARCH;
        json!({"hardware":hardware,"id":"test","architecture":"fixture","version":"0.0.1",
        "features":["declared-output","token-scores"],"embeddings":{"dimensions":4,"pooling":["last"]},
        "options":{"context":{"scope":"load","default":256,"help":"Fixture capacity"},"interval":{"scope":"session","default":4,"help":"Step interval"}}})
    }
    fn probe(path: &str) -> Result<Value> {
        match std::fs::read(path).as_deref() {
            Ok(b"first") => Ok(json!({"header_sha256":"first","quantization":"test"})),
            Ok(b"second") => Ok(json!({"header_sha256":"second","quantization":"test"})),
            _ => Err(Fault::invalid("Select a test fixture")),
        }
    }
    fn prepare(_: &str, _: &Value, _: &str, _: &Value) -> Result<()> {
        Ok(())
    }
    fn load(_: ()) -> Result<Self> {
        Ok(Self)
    }
    fn check(&self, _: &Value) -> Result<()> {
        Ok(())
    }
    fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        let context = req["module"]["context"].as_u64().unwrap() as usize;
        let requested = req["generation"]["max_tokens"].as_u64().unwrap() as usize;
        let max = output_budget(context, ids.len().max(1), requested)?;
        // A question that starts with "think" gets reasoning, with its end mark cut
        // into two tokens. "think late" waits first, and "think fail" breaks off.
        let asked = req["messages"].as_array().and_then(|m| m.last());
        let asked = asked.and_then(|m| m["content"].as_str()).unwrap_or("");
        // "refuse" and "break" fail before the first token.
        match asked {
            "refuse" => return Err(Fault::invalid("The fixture refused")),
            "break" => return Err(Fault::internal("The fixture broke")),
            _ => (),
        }
        if asked.starts_with("think") {
            if asked == "think late" {
                std::thread::sleep(std::time::Duration::from_millis(2500));
            }
            let open: &[u8] = if req["mark_reasoning"] == true {
                b"<think>Why"
            } else {
                b"Why"
            };
            let pieces: [&[u8]; 5] = [open, b"?</th", b"ink>", b"\n\nYes", b"."];
            for (id, piece) in (0..max as u32).zip(pieces) {
                if !emit.token(id, piece) {
                    return Err(Fault::internal("Stopped"));
                }
                if asked == "think fail" {
                    return Err(Fault::internal("The fixture failed"));
                }
            }
            let count = max.min(pieces.len());
            let reason = if count < pieces.len() {
                "length"
            } else {
                "stop"
            };
            let mut result =
                json!({"finish_reason":reason,"prompt_tokens":1,"completion_tokens":count});
            let phase = |i| if i < 3 { "thinking" } else { "text" };
            let tokens = (0..count).map(|i| (pieces[i], phase(i)));
            score(&mut result, req, asked, tokens);
            return Ok(result);
        }
        // A declared format comes back as it arrived.
        if let Some(format) = req.get("response_format") {
            let text = format.to_string();
            emit.token(0, text.as_bytes());
            let mut result =
                json!({"finish_reason":"stop","prompt_tokens":1,"completion_tokens":1});
            let token = std::iter::once((text.as_bytes(), "text"));
            score(&mut result, req, asked, token);
            return Ok(result);
        }
        let mut count = 0;
        let mut reason = "stop";
        let pieces: [&[u8]; 4] = [b"Hi ", &[0xc3], &[0xa9], b"!"];
        // "slow" waits before each token. "flood" fills the socket of a client that
        // does not read.
        let steps = if req["prompt"] == "slow" {
            1000
        } else if req["prompt"] == "flood" || asked == "flood" {
            100_000
        } else {
            4
        };
        for i in 0..steps {
            if req["prompt"] == "slow" {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
            count += 1;
            if !emit.token(i, pieces[i as usize % 4]) {
                reason = "cancelled";
                break;
            }
            if count == max {
                reason = "length";
                break;
            }
        }
        let mut result = json!({"finish_reason":reason,"prompt_tokens":ids.len().max(1),"cached_tokens":ids.len() / 2,
            "completion_tokens":count});
        let tokens = (0..count).map(|i| (pieces[i % 4], "text"));
        score(&mut result, req, asked, tokens);
        // With tools, report one call per declared tool, as a module that
        // parsed its own output would. A query of "broken" returns an
        // incomplete call as text instead, and "half broken" returns both.
        if let Some(tools) = req["tools"].as_array() {
            let query = req["messages"]
                .as_array()
                .and_then(|m| m.last())
                .map(|m| &m["content"]);
            if query == Some(&json!("broken")) {
                result["tool_calls"] = json!([]);
                result["unparsed_text"] = json!("<tool_call>\n<function=");
            } else {
                result["tool_calls"] = json!(tools
                    .iter()
                    .map(
                        |t| json!({"name":t["function"]["name"],"arguments":{"path":"a.txt","n":2}})
                    )
                    .collect::<Vec<_>>());
                let half = query == Some(&json!("half broken"));
                result["unparsed_text"] = json!(if half { "<tool_call>\n<function=" } else { "" });
            }
        }
        Ok(result)
    }
    /// One token for each byte of the messages.
    fn counter(path: &str, _: &str) -> Result<Counter> {
        Self::probe(path)?;
        Ok(Box::new(|req| {
            let messages = req["messages"]
                .as_array()
                .ok_or_else(|| Fault::invalid("Supply messages"))?;
            Ok(messages
                .iter()
                .map(|m| m["content"].as_str().map_or(0, str::len))
                .sum())
        }))
    }
    /// One vector per input along (3, 4, 0, 0), scaled by its token count. A
    /// text input counts one token per byte. The input "slow" waits, and "narrow"
    /// gets fewer values than the module declares.
    fn embed(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        let context = req["module"]["context"].as_u64().unwrap() as usize;
        let sizes: Vec<usize> = match req["input"].as_array() {
            Some(texts) => texts
                .iter()
                .map(|t| {
                    if t == "slow" {
                        std::thread::sleep(std::time::Duration::from_millis(300))
                    }
                    t.as_str().map_or(0, str::len)
                })
                .collect(),
            None => req["lengths"]
                .as_array()
                .ok_or_else(|| Fault::invalid("Supply input or lengths"))?
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect(),
        };
        if req["input"].is_null() && sizes.iter().sum::<usize>() != ids.len() {
            return Err(Fault::invalid("Token lengths do not match the IDs"));
        }
        for (index, &n) in sizes.iter().enumerate() {
            output_budget(context, n, 1)?;
            let scale = n as f32;
            let narrow = req["input"][index] == "narrow";
            let values = [3. * scale, 4. * scale, 0., 0.];
            if !emit.vector(index as u32, &values[..if narrow { 3 } else { 4 }]) {
                return Err(Fault::internal("Embedding cancelled"));
            }
        }
        Ok(json!({"prompt_tokens":sizes.iter().sum::<usize>(),"dimensions":4,"pooling":"last"}))
    }
}
lwie_module_api::export_module!(Fixture);
