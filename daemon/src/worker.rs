//! A single thread owns the GPU state from discovery through final release.
use crate::{Result, Shared};
use lwie::Engine;
use serde_json::{json, Value};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

pub enum Event {
    /// The reply starts with reasoning. Comes before the first token, and only for a
    /// request with `mark_reasoning` on a module that knows it.
    Thinking,
    Token(u32, String),
    End(Value),
    Error(String),
}
pub struct Request {
    pub model: String,
    pub body: Value,
    pub ids: Vec<u32>,
    pub arrival: Instant,
    /// The reasoning mark and the tokens. A full queue cancels the generation.
    pub tx: mpsc::Sender<Event>,
    /// How the generation ended, sent once and apart from the tokens, so that a full
    /// queue cannot lose it and the worker never waits for a client.
    pub done: oneshot::Sender<Result<Value>>,
}
/// What the client of a generation reads. `next` gives the queued tokens and then
/// exactly one `End` or `Error`. A dropped `next` loses nothing.
pub struct Events {
    tokens: mpsc::Receiver<Event>,
    done: Option<oneshot::Receiver<Result<Value>>>,
    /// The worker went away without an outcome.
    pub abandoned: bool,
}
impl Events {
    pub async fn next(&mut self) -> Option<Event> {
        if let Some(event) = self.tokens.recv().await {
            return Some(event);
        }
        let outcome = self.done.as_mut()?.await;
        self.done = None;
        Some(match outcome {
            Ok(Ok(stats)) => Event::End(stats),
            Ok(Err(e)) => Event::Error(e),
            Err(_) => {
                self.abandoned = true;
                Event::Error("Generation stopped".into())
            }
        })
    }
}
/// The two ends of a generation with room for `depth` tokens.
pub fn channel(depth: usize) -> (mpsc::Sender<Event>, oneshot::Sender<Result<Value>>, Events) {
    let (tx, tokens) = mpsc::channel(depth);
    let (done, outcome) = oneshot::channel();
    let events = Events {
        tokens,
        done: Some(outcome),
        abandoned: false,
    };
    (tx, done, events)
}
/// Unit vectors in input order and the module's report.
pub type Embedded = (Vec<Vec<f32>>, Value);
pub struct Embed {
    pub model: String,
    pub body: Value,
    pub ids: Vec<u32>,
    pub arrival: Instant,
    pub tx: oneshot::Sender<Result<Embedded>>,
}
pub enum Job {
    Shutdown,
    Embed(Embed),
    Manage(Value, oneshot::Sender<Result<Value>>),
    Generate(Request),
}

pub fn decode(bytes: &mut Vec<u8>, piece: &[u8]) -> String {
    bytes.extend_from_slice(piece);
    let mut out = String::new();
    loop {
        match std::str::from_utf8(bytes) {
            Ok(text) => {
                out.push_str(text);
                bytes.clear();
                break;
            }
            Err(err) => {
                let good = err.valid_up_to();
                out.push_str(std::str::from_utf8(&bytes[..good]).unwrap());
                bytes.drain(..good);
                if let Some(len) = err.error_len() {
                    bytes.drain(..len);
                    out.push('�');
                } else {
                    break;
                }
            }
        }
    }
    out
}

fn manage(engine: &mut Engine, cmd: &Value) -> Result<Value> {
    let path = || {
        cmd["path"]
            .as_str()
            .filter(|s| std::path::Path::new(s).is_absolute())
            .ok_or("Pass an absolute model path")
    };
    match cmd["op"].as_str() {
        Some("inspect") => {
            engine.refresh()?;
            engine.inspect(path()?)
        }
        Some("refresh") => {
            engine.refresh()?;
            Ok(json!({"refreshed":true}))
        }
        Some("load") => engine.load(path()?, &cmd["settings"]),
        Some("set") => engine.set(&cmd["settings"]),
        Some("reset") => engine.reset(),
        Some("eject") => {
            let active = engine.info()?;
            if cmd["model"] != active["profile"] {
                return Err(format!("Select the resident model {}", active["profile"]));
            }
            Ok(json!({"ejected":engine.eject()}))
        }
        _ => Err("Unknown model command".into()),
    }
}

fn generate(shared: &Shared, engine: &mut Engine, req: &Request) -> Result<Value> {
    if req.tx.is_closed() {
        return Err("Client disconnected".into());
    }
    if engine.info()?["profile"] != req.model {
        return Err("The resident model changed before generation".into());
    }
    deliver(shared, req, |emit| engine.run(&req.body, &req.ids, emit))
}

/// Pass the tokens of `run` to the client and return the end of the reply.
pub fn deliver(
    shared: &Shared,
    req: &Request,
    run: impl FnOnce(&mut dyn FnMut(u32, &[u8]) -> bool) -> Result<Value>,
) -> Result<Value> {
    let start = Instant::now();
    let queue = start.duration_since(req.arrival).as_secs_f64() * 1000.;
    let mut first = None;
    let mut pending = Vec::new();
    let mut held = String::new();
    let mut stopped = false;
    let mut lost = false;
    let mut marked = req.body["mark_reasoning"] == true;
    let stops: Vec<&str> = req.body["stop"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    shared.log(format!("Starting {} · queue {queue:.2} ms", req.model));
    let mut stats = run(&mut |id, bytes| {
        if first.is_none() {
            first = Some(Instant::now());
            shared.log(format!(
                "Generating · first token {:.2} ms",
                req.arrival.elapsed().as_secs_f64() * 1000.
            ));
        }
        lost |= shared.stopping() || req.tx.is_closed();
        if lost {
            return false;
        }
        let mut text = decode(&mut pending, bytes);
        if std::mem::take(&mut marked) {
            if let Some(rest) = text.strip_prefix(crate::reasoning::OPEN) {
                text = rest.to_owned();
                lost = req.tx.try_send(Event::Thinking).is_err();
                if lost {
                    return false;
                }
            }
        }
        if !stops.is_empty() {
            held.push_str(&text);
            if let Some(n) = stops.iter().filter_map(|s| held.find(s)).min() {
                text = held[..n].to_string();
                held.clear();
                stopped = true;
            } else {
                let keep = held
                    .char_indices()
                    .find(|(i, _)| stops.iter().any(|s| s.starts_with(&held[*i..])))
                    .map(|(i, _)| i)
                    .unwrap_or(held.len());
                text = held.drain(..keep).collect();
            }
        }
        lost = req.tx.try_send(Event::Token(id, text)).is_err();
        !lost && !stopped
    })?;
    let end = Instant::now();
    let first = first.unwrap_or(end);
    let total = end.duration_since(req.arrival).as_secs_f64() * 1000.;
    let count = stats["completion_tokens"].as_u64().unwrap_or(0);
    let decode = end.duration_since(first).as_secs_f64();
    let speed = if decode > 0. {
        count.saturating_sub(1) as f64 / decode
    } else {
        0.
    };
    // A reply is whole only if its last piece reached the queue, whatever reason the
    // module gives.
    if lost || (!stopped && stats["finish_reason"] == "cancelled") {
        shared.log("Generation cancelled".to_owned());
        return Err("Generation cancelled or consumer too slow".into());
    }
    // A stop text cancels the engine too.
    if stopped {
        stats["finish_reason"] = json!("stop")
    }
    held.push_str(&String::from_utf8_lossy(&pending));
    // Text a module withheld as a possible tool call and then returned.
    if !stopped {
        held.push_str(stats["unparsed_text"].as_str().unwrap_or(""));
    }
    stats["tail"] = json!(held);
    stats["timing"] = json!({"queue_ms":queue,"first_ms":first.duration_since(req.arrival).as_secs_f64()*1000.,
        "elapsed_ms":total,"tokens_per_second":speed});
    shared.log(format!(
        "Completed · {count} tokens · {total:.2} ms · {speed:.2} tokens/s after first"
    ));
    Ok(stats)
}

fn embed(shared: &Shared, engine: &mut Engine, req: &Embed) -> Result<Embedded> {
    if engine.info()?["profile"] != req.model {
        return Err("The resident model changed before embedding".into());
    }
    let queue = req.arrival.elapsed().as_secs_f64() * 1000.;
    let mut vectors: Vec<Vec<f32>> = Vec::new();
    let mut invalid = None;
    let stats = engine.embed(&req.body, &req.ids, &mut |index, values| {
        if index != vectors.len() || values.iter().any(|v| !v.is_finite()) {
            invalid = Some("The module returned an invalid embedding");
            return false;
        }
        let mut unit = values.to_vec();
        lwie::normalize(&mut unit);
        vectors.push(unit);
        !(shared.stopping() || req.tx.is_closed())
    });
    if let Some(reason) = invalid {
        return Err(reason.into());
    }
    let stats = stats?;
    shared.log(format!(
        "Embedded · {} inputs · {} tokens · queue {queue:.2} ms · {:.2} ms",
        vectors.len(),
        stats["prompt_tokens"].as_u64().unwrap_or(0),
        req.arrival.elapsed().as_secs_f64() * 1000.
    ));
    Ok((vectors, stats))
}

pub fn serve(shared: Shared, mut jobs: mpsc::Receiver<Job>, ready: oneshot::Sender<Result<()>>) {
    let mut engine = match Engine::discover() {
        Ok(v) => v,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let _ = ready.send(Ok(()));
    while let Some(job) = jobs.blocking_recv() {
        if shared.stopping() {
            break;
        }
        match job {
            Job::Shutdown => break,
            Job::Manage(cmd, tx) => {
                let op = cmd["op"].as_str().unwrap_or_default();
                if op == "load" {
                    shared.state.write().unwrap().loading = Some(cmd["path"].clone());
                }
                let result = manage(&mut engine, &cmd);
                {
                    let mut state = shared.state.write().unwrap();
                    state.model = engine.info().ok();
                    state.loading = None;
                }
                if op != "inspect" {
                    shared.log(format!(
                        "{op} · {}",
                        if result.is_ok() {
                            "complete"
                        } else {
                            "rejected"
                        }
                    ));
                }
                let _ = tx.send(result);
            }
            Job::Embed(req) => {
                if !req.tx.is_closed() {
                    let result = embed(&shared, &mut engine, &req);
                    let _ = req.tx.send(result);
                }
            }
            Job::Generate(req) => {
                let outcome = generate(&shared, &mut engine, &req);
                let _ = req.done.send(outcome);
            }
        }
    }
    engine.eject();
}
