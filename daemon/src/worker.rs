//! A single thread owns the GPU state from discovery through final release.
use crate::{Result, Shared};
use lwie::Engine;
use serde_json::{json, Value};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};

/// Why a request failed, decided where the failure starts. Every route turns the kind
/// into its status and code, and the message is only for people.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The request asks for something that the model or its module refuses.
    Invalid,
    /// The prompt is longer than the context.
    Context,
    /// The request queue is full.
    Busy,
    /// The daemon is stopping, or the model of the request is no longer resident.
    Unavailable,
    /// The client left or fell behind.
    Cancelled,
    Internal,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    pub kind: Kind,
    pub message: String,
}
impl Failure {
    pub fn new(kind: Kind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
    /// The kind of an error that the SDK or a module reports as text. This is the one
    /// place that reads the text. Before the first token a module refuses requests, so
    /// an unknown error counts as a refusal until the reply has `begun`.
    fn classify(message: String, begun: bool) -> Self {
        let kind = if message.starts_with(lwie::CONTEXT_EXCEEDED) {
            Kind::Context
        } else if message == lwie::EMBEDDINGS_UNSUPPORTED || !begun {
            Kind::Invalid
        } else {
            Kind::Internal
        };
        Self { kind, message }
    }
    fn stopped() -> Self {
        Self::new(Kind::Unavailable, "Generation stopped")
    }
}
pub type Answer<T> = std::result::Result<T, Failure>;

pub enum Event {
    /// The reply starts with reasoning. Comes before the first token, and only for a
    /// request with `mark_reasoning` on a module that knows it.
    Thinking,
    Token(u32, String),
    End(Value),
    Error(Failure),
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
    pub done: oneshot::Sender<Answer<Value>>,
}
/// What the client of a generation reads. `next` gives the queued tokens and then
/// exactly one `End` or `Error`. A dropped `next` loses nothing.
pub struct Events {
    tokens: mpsc::Receiver<Event>,
    done: Option<oneshot::Receiver<Answer<Value>>>,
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
            // The worker went away without an outcome.
            Err(_) => Event::Error(Failure::stopped()),
        })
    }
}
/// The two ends of a generation with room for `depth` tokens.
pub fn channel(depth: usize) -> (mpsc::Sender<Event>, oneshot::Sender<Answer<Value>>, Events) {
    let (tx, tokens) = mpsc::channel(depth);
    let (done, outcome) = oneshot::channel();
    let events = Events {
        tokens,
        done: Some(outcome),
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
    pub tx: oneshot::Sender<Answer<Embedded>>,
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

fn resident(engine: &Engine, model: &str, work: &str) -> Answer<()> {
    match engine.info() {
        Ok(info) if info["profile"] == model => Ok(()),
        _ => Err(Failure::new(
            Kind::Unavailable,
            format!("The resident model changed before {work}"),
        )),
    }
}

fn generate(shared: &Shared, engine: &mut Engine, req: &Request) -> Answer<Value> {
    if req.tx.is_closed() {
        return Err(Failure::new(Kind::Cancelled, "Client disconnected"));
    }
    resident(engine, &req.model, "generation")?;
    deliver(shared, req, |emit| engine.run(&req.body, &req.ids, emit))
}

/// Where the first of the stop texts starts, and which one it is.
fn stop_at<'a>(text: &str, stops: &[&'a str]) -> Option<(usize, &'a str)> {
    let places = stops
        .iter()
        .filter_map(|stop| Some((text.find(stop)?, *stop)));
    places.min_by_key(|&(place, _)| place)
}

/// Pass the tokens of `run` to the client and return the end of the reply.
pub fn deliver(
    shared: &Shared,
    req: &Request,
    run: impl FnOnce(&mut dyn FnMut(u32, &[u8]) -> bool) -> Result<Value>,
) -> Answer<Value> {
    let start = Instant::now();
    let queue = start.duration_since(req.arrival).as_secs_f64() * 1000.;
    let mut first = None;
    let mut pending = Vec::new();
    let mut held = String::new();
    let mut stopped = None;
    let mut lost = false;
    let mut marked = req.body["mark_reasoning"] == true;
    let stops: Vec<&str> = req.body["stop"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    shared.log(format!("Starting {} · queue {queue:.2} ms", req.model));
    let result = run(&mut |id, bytes| {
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
            if let Some((n, stop)) = stop_at(&held, &stops) {
                text = held[..n].to_string();
                held.clear();
                stopped = Some(stop);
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
        !lost && stopped.is_none()
    });
    // A reply is whole only if its last piece reached the queue, whatever the module
    // answers.
    let unfinished = match &result {
        Ok(stats) => stats["finish_reason"] == "cancelled" && stopped.is_none(),
        Err(_) => shared.stopping(),
    };
    if lost || unfinished {
        shared.log("Generation cancelled".to_owned());
        return Err(if shared.stopping() {
            Failure::stopped()
        } else {
            Failure::new(Kind::Cancelled, "Generation cancelled or consumer too slow")
        });
    }
    let mut stats = result.map_err(|e| Failure::classify(e, first.is_some()))?;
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
    // Nothing follows a stop text. Without one the reply ends with the text that no token
    // delivered: a possible start of a stop, an incomplete character, and what the module
    // withheld as a possible tool call. A stop text can be there too.
    if stopped.is_none() {
        held.push_str(&String::from_utf8_lossy(&pending));
        held.push_str(stats["unparsed_text"].as_str().unwrap_or(""));
        if let Some((n, stop)) = stop_at(&held, &stops) {
            held.truncate(n);
            stopped = Some(stop);
        }
    }
    // A stop text cancels the engine too.
    if let Some(stop) = stopped {
        stats["finish_reason"] = json!("stop");
        stats["stop_sequence"] = json!(stop);
    }
    stats["tail"] = json!(held);
    stats["timing"] = json!({"queue_ms":queue,"first_ms":first.duration_since(req.arrival).as_secs_f64()*1000.,
        "elapsed_ms":total,"tokens_per_second":speed});
    shared.log(format!(
        "Completed · {count} tokens · {total:.2} ms · {speed:.2} tokens/s after first"
    ));
    Ok(stats)
}

fn embed(shared: &Shared, engine: &mut Engine, req: &Embed) -> Answer<Embedded> {
    resident(engine, &req.model, "embedding")?;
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
        return Err(Failure::new(Kind::Internal, reason));
    }
    let stats = stats.map_err(|e| {
        if shared.stopping() {
            Failure::new(Kind::Unavailable, "Embedding stopped")
        } else {
            Failure::classify(e, true)
        }
    })?;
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
                let model = engine.info().unwrap_or_default();
                shared
                    .counter
                    .lock()
                    .unwrap()
                    .take_if(|c| !c.serves(&model));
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
                    let _work = shared.work.start();
                    let result = embed(&shared, &mut engine, &req);
                    let _ = req.tx.send(result);
                }
            }
            Job::Generate(req) => {
                let work = shared.work.start();
                let outcome = generate(&shared, &mut engine, &req);
                drop(work);
                let _ = req.done.send(outcome);
            }
        }
    }
    engine.eject();
}
