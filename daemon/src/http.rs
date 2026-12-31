use crate::reasoning::{Piece, Split};
use crate::{
    messages,
    worker::{Event, Events, Failure, Kind},
    Access, App, Result,
};
use axum::{
    body::to_bytes,
    extract::{Path, Request, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event as SseEvent, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// A stream sends something at least this often, so that no client gives up while the
/// engine reads a long prompt.
pub(crate) const SILENCE: Duration = Duration::from_secs(2);

pub fn routes(app: App) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(complete))
        .route("/v1/responses", post(chat))
        .route("/v1/messages", post(messages::create))
        .route("/v1/messages/count_tokens", post(messages::count))
        .route("/v1/embeddings", post(crate::embeddings::create))
        .fallback(|| async { error(404, "Unknown endpoint") })
        .layer(axum::middleware::from_fn(local_request))
        .with_state(app)
}
/// The embeddings listener: the model catalog and the embeddings route.
pub fn embedding_routes(app: App) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route("/v1/embeddings", post(crate::embeddings::create))
        .fallback(|| async { error(404, "Unknown endpoint") })
        .layer(axum::middleware::from_fn(local_request))
        .with_state(app)
}
async fn local_request(req: Request, next: axum::middleware::Next) -> Response {
    let host = req
        .headers()
        .get("host")
        .and_then(|v| v.to_str().ok())
        .or(req.uri().host());
    let local = host
        .and_then(|s| s.parse::<axum::http::uri::Authority>().ok())
        .is_some_and(|a| {
            let name = a.host();
            name.eq_ignore_ascii_case("localhost")
                || name
                    .trim_matches(['[', ']'])
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        });
    let error = if req.uri().path().starts_with("/v1/messages") {
        messages::error
    } else {
        error
    };
    if !local {
        return error(403, "Use the local host name or loopback address");
    }
    if req.method() == axum::http::Method::POST
        && !req
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| {
                let kind = v.split(';').next().unwrap_or("").trim();
                let kind = kind.to_ascii_lowercase();
                kind == "application/json"
                    || (kind.starts_with("application/") && kind.ends_with("+json"))
            })
    {
        return error(415, "Use Content-Type application/json");
    }
    next.run(req).await
}

/// The status, type and code of a failed request, the same on every route.
pub(crate) fn meaning(kind: Kind) -> (u16, &'static str, &'static str) {
    match kind {
        Kind::Invalid => (400, "invalid_request_error", "invalid_request"),
        Kind::Context => (400, "invalid_request_error", "context_length_exceeded"),
        Kind::Busy => (429, "rate_limit_error", "queue_full"),
        Kind::Unavailable => (503, "server_error", "unavailable"),
        Kind::Cancelled => (500, "server_error", "cancelled"),
        Kind::Internal => (500, "server_error", "server_error"),
    }
}
/// The code of a failure, for a stream that has already sent its status.
pub(crate) fn code(failure: &Failure) -> &'static str {
    meaning(failure.kind).2
}
/// The body of a failure.
fn problem(failure: &Failure) -> Value {
    let (_, kind, code) = meaning(failure.kind);
    body(&failure.message, kind, code)
}
/// The answer to a request that failed before its reply began.
pub(crate) fn failed(failure: &Failure) -> Response {
    let status = StatusCode::from_u16(meaning(failure.kind).0).unwrap();
    (status, Json(problem(failure))).into_response()
}
fn body(message: &str, kind: &str, code: &str) -> Value {
    json!({"error":{"message":message,"type":kind,"param":null,"code":code}})
}
/// The answer of a route that refuses a request before it reaches the engine.
pub(crate) fn error(code: u16, message: &str) -> Response {
    let status = StatusCode::from_u16(code).unwrap();
    let (kind, reason) = match code {
        401 => ("authentication_error", "invalid_api_key"),
        404 => ("invalid_request_error", "model_not_found"),
        500 => ("server_error", "server_error"),
        _ => ("invalid_request_error", "invalid_request"),
    };
    let mut res = (status, Json(body(message, kind, reason))).into_response();
    if code == 401 {
        res.headers_mut()
            .insert("www-authenticate", "Bearer".parse().unwrap());
    }
    res
}
pub(crate) fn permit(app: &App, headers: &HeaderMap, op: Access) -> bool {
    let text = |name: &str| headers.get(name).and_then(|h| h.to_str().ok());
    let key = text("authorization")
        .and_then(|s| s.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, key)| key);
    // Where the Anthropic clients put it.
    app.permitted(op, key.or(text("x-api-key")))
}
const UNAVAILABLE: &str = "Select a resident model from GET /v1/models";
const UNAUTHORIZED: &str = "Provide a valid local Bearer key";
pub(crate) fn unavailable() -> Response {
    error(404, UNAVAILABLE)
}
pub(crate) fn unauthorized() -> Response {
    error(401, UNAUTHORIZED)
}
/// The body of a request for the resident model and the model's ID, or the status and the
/// text of a refusal.
pub(crate) async fn accept(
    app: &App,
    req: Request,
) -> std::result::Result<(Value, String), (u16, &'static str)> {
    if !permit(app, req.headers(), Access::Inference) {
        return Err((401, UNAUTHORIZED));
    }
    let data = to_bytes(req.into_body(), 8 << 20).await;
    let data = data.map_err(|_| (413, "Request exceeds 8 MiB"))?;
    let body: Value = serde_json::from_slice(&data).map_err(|_| (400, "Supply a JSON request"))?;
    // Only one model is resident, so a request without a name means that one.
    let named = match &body["model"] {
        Value::Null => "",
        Value::String(name) => name,
        _ => return Err((400, "Supply a model ID")),
    };
    match resident(app).and_then(|m| m["id"].as_str().map(str::to_owned)) {
        Some(id) if named.is_empty() || named == id => Ok((body, id)),
        _ => Err((404, UNAVAILABLE)),
    }
}
/// The part of a reply's ID that no other reply has.
pub(crate) fn unique() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!(
        "{}-{}",
        now.as_micros(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}
/// The served model. The embeddings listener lists a model only if its
/// module provides embeddings.
fn resident(app: &App) -> Option<Value> {
    app.shared
        .state
        .read()
        .unwrap()
        .model
        .as_ref()
        .filter(|config| !(app.dedicated && config["embeddings"].is_null()))
        .map(describe)
}
/// The OpenAI model object plus the context capacity, under the names used by
/// OpenRouter (`context_length`) and vLLM (`max_model_len`). What the loaded
/// device holds comes before the setting, which can be a few tokens larger.
pub fn describe(config: &Value) -> Value {
    let mut model = json!({"id":config["profile"],"object":"model","created":0,"owned_by":"local"});
    let context = config["device"]["context"]
        .as_u64()
        .or(config["settings"]["context"].as_u64());
    if let Some(context) = context {
        model["context_length"] = json!(context);
        model["max_model_len"] = json!(context);
    }
    model
}
async fn models(State(app): State<App>, headers: HeaderMap) -> Response {
    if !permit(&app, &headers, Access::Models) {
        return unauthorized();
    }
    let data: Vec<_> = resident(&app).into_iter().collect();
    Json(json!({"object":"list","data":data})).into_response()
}
async fn model(State(app): State<App>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if !permit(&app, &headers, Access::Models) {
        return unauthorized();
    }
    match resident(&app) {
        Some(m) if m["id"] == id => Json(m).into_response(),
        _ => unavailable(),
    }
}
async fn chat(State(app): State<App>, req: Request) -> Response {
    generate(app, req, true).await
}
async fn complete(State(app): State<App>, req: Request) -> Response {
    generate(app, req, false).await
}

/// The bytes of the longest stop string.
const MOST_STOP: usize = 1 << 16;

pub(crate) fn translate(body: &mut Value, chat: bool) -> Result<(Value, Vec<u32>)> {
    let mut req = json!({"overrides":{}});
    let mut ids = Vec::new();
    if body.get("n").is_some_and(|n| !n.is_null() && n != 1) {
        return Err("Use n=1".into());
    }
    if body
        .get("stream")
        .is_some_and(|v| !(v.is_null() || v.is_boolean()))
    {
        return Err("Set stream to true or false".into());
    }
    for key in [
        "functions",
        "function_call",
        "logit_bias",
        "logprobs",
        "lwie_prompt_logprobs",
        "suffix",
        "echo",
    ] {
        let empty = [json!(null), json!(false), json!([]), json!({})];
        if body.get(key).is_some_and(|v| !empty.contains(v)) {
            return Err(format!(
                "Use plain text generation. This route does not support {key}"
            ));
        }
    }
    match body["response_format"]["type"].as_str() {
        None if body["response_format"].is_null() => (),
        Some("text") => (),
        Some("json_object" | "json_schema") if chat => {
            req["response_format"] = body["response_format"].take();
        }
        _ if chat => {
            return Err("Use response_format of type text, json_object or json_schema".into())
        }
        _ => return Err("Use plain text generation. This route does not constrain the output to a response_format".into()),
    }
    if !(body["best_of"].is_null() || body["best_of"] == 1) {
        return Err("Use best_of=1".into());
    }
    for k in [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "max_tokens",
        "presence_penalty",
        "frequency_penalty",
        "repeat_penalty",
        "penalty_last_n",
        "seed",
        "enable_thinking",
    ] {
        if !body[k].is_null() {
            req["overrides"][k] = body[k].clone();
        }
    }
    // The name that vLLM and Splash use.
    if body["repeat_penalty"].is_null() && !body["repetition_penalty"].is_null() {
        req["overrides"]["repeat_penalty"] = body["repetition_penalty"].clone();
    }
    // The newer name wins.
    if !body["max_completion_tokens"].is_null() {
        req["overrides"]["max_tokens"] = body["max_completion_tokens"].clone();
    }
    if let Some(n) = req["overrides"].get("max_tokens") {
        if n.as_u64().unwrap_or_default() == 0 {
            return Err("Set max_tokens to a positive integer".into());
        }
    }
    if let Some(v) = body["chat_template_kwargs"].get("enable_thinking") {
        req["overrides"]["enable_thinking"] = v.clone()
    }
    // The module whose template has these decides what they accept.
    for key in ["reasoning_effort", "preserve_thinking"] {
        let named = [&body[key], &body["chat_template_kwargs"][key]];
        if let Some(value) = named.into_iter().find(|value| !value.is_null()) {
            req[key] = value.clone();
        }
    }
    if !body["stop"].is_null() {
        let stops = match &body["stop"] {
            Value::String(s) => vec![json!(s)],
            Value::Array(a) => a.clone(),
            _ => return Err("Use a stop string or a list of strings".into()),
        };
        if stops.len() > 4
            || stops.iter().any(|s| {
                s.as_str()
                    .is_none_or(|s| s.is_empty() || s.len() > MOST_STOP)
            })
        {
            return Err(format!(
                "Supply up to four stop strings of 1 to {MOST_STOP} bytes"
            ));
        }
        req["stop"] = json!(stops);
    }
    if chat {
        let messages = body["messages"]
            .as_array_mut()
            .filter(|v| !v.is_empty())
            .ok_or("Pass a list of messages")?;
        for m in messages {
            if !m.is_object() {
                return Err("Pass each message as an object".into());
            }
            if let Some(parts) = m["content"].as_array() {
                let mut text = String::new();
                for p in parts {
                    let part = match p["type"].as_str() {
                        Some("text" | "input_text" | "output_text") => &p["text"],
                        Some("refusal") => &p["refusal"],
                        _ => return Err("Use text content parts".into()),
                    };
                    text.push_str(part.as_str().ok_or("Supply text")?);
                }
                m["content"] = json!(text);
            }
            let calls = tool_calls(m)?;
            if m["content"].is_null() && !calls {
                m["content"] = json!("");
            }
            if !(m["content"].is_string() || m["content"].is_null()) {
                return Err("Supply text for each message".into());
            }
        }
        req["messages"] = body["messages"].take();
        req["mark_reasoning"] = json!(true);
        if let Some(tools) = tools(body)? {
            req["tools"] = tools;
        }
        for key in ["tool_choice", "parallel_tool_calls"] {
            if !body[key].is_null() {
                req[key] = body[key].clone();
            }
        }
    } else {
        match body["prompt"].take() {
            v @ Value::String(_) => req["prompt"] = v,
            Value::Array(v) if !v.is_empty() => {
                ids.reserve(v.len());
                for id in v {
                    ids.push(
                        id.as_u64()
                            .and_then(|x| x.try_into().ok())
                            .ok_or("Pass an array of unsigned token IDs")?,
                    );
                }
            }
            _ => return Err("Pass text or a nonempty array of token IDs as prompt".into()),
        }
    }
    Ok((req, ids))
}

/// Take the fields that ask for the scores of the tokens out of a chat request. `None` when
/// it asks for none. Every other route leaves them to the refusal of [`translate`].
fn take_scores(body: &mut Value) -> Result<Option<Map<String, Value>>> {
    let asks = |key: &str| match &body[key] {
        // The empty forms that `translate` lets through.
        Value::Null | Value::Bool(false) => Ok(false),
        Value::Array(list) if list.is_empty() => Ok(false),
        Value::Object(map) if map.is_empty() => Ok(false),
        Value::Bool(true) => Ok(true),
        _ => Err(format!("Set {key} to true or false")),
    };
    let (generated, prompt) = (asks("logprobs")?, asks("lwie_prompt_logprobs")?);
    if !generated && !prompt {
        return Ok(None);
    }
    let top = &body["top_logprobs"];
    if !top.is_null() && !(generated && top.as_u64().is_some_and(|n| n <= 20)) {
        return Err("Set top_logprobs from 0 to 20, with logprobs true".into());
    }
    let mut asked = Map::new();
    for key in ["logprobs", "top_logprobs", "lwie_prompt_logprobs"] {
        let value = body[key].take();
        if !value.is_null() {
            asked.insert(key.into(), value);
        }
    }
    Ok(Some(asked))
}

/// The text of a token, whose bytes can be a part of a character.
fn lossy(bytes: &Value) -> String {
    let bytes = bytes.as_array().into_iter().flatten();
    let bytes: Vec<u8> = bytes.filter_map(|b| b.as_u64()).map(|b| b as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Put the scores that a module returned into `reply`, a whole reply or the one chunk of a
/// stream that carries them.
fn place_scores(reply: &mut Value, stats: &Value) {
    if let Some(records) = stats["logprobs"].as_array() {
        let item = |r: &Value| {
            let top = r["top"].as_array().into_iter().flatten();
            let top: Vec<_> = top
                .map(|t| {
                    json!({"token":lossy(&t["bytes"]),"bytes":t["bytes"],"logprob":t["logprob"],
                    "lwie_id":t["id"]})
                })
                .collect();
            json!({"token":lossy(&r["bytes"]),"bytes":r["bytes"],"logprob":r["logprob"],"top_logprobs":top,
                "lwie_id":r["id"],"lwie_position":r["position"],"lwie_rank":r["rank"],
                "lwie_entropy":r["entropy"],"lwie_margin":r["margin"],"lwie_phase":r["phase"]})
        };
        let content: Vec<_> = records.iter().map(item).collect();
        reply["choices"][0]["logprobs"] = json!({"content":content});
    }
    if let Some(columns) = stats["prompt_logprobs"].as_object() {
        let bytes = columns.get("bytes").and_then(Value::as_array);
        let text: Vec<_> = bytes.into_iter().flatten().map(lossy).collect();
        reply["lwie_prompt_logprobs"] = json!(columns);
        reply["lwie_prompt_logprobs"]["text"] = json!(text);
    }
    reply["lwie_sampling"] = stats["sampling"].clone();
}

/// Validate function tools and apply `tool_choice`. Returns the tools to
/// declare to the model.
fn tools(body: &Value) -> Result<Option<Value>> {
    let list = match &body["tools"] {
        Value::Null if matches!(body["tool_choice"].as_str(), Some("auto" | "none")) => {
            return Ok(None)
        }
        Value::Null if body["tool_choice"].is_null() => return Ok(None),
        Value::Null => return Err("Declare the tools that tool_choice asks for".into()),
        Value::Array(list) => list,
        _ => return Err("Pass tools as a list".into()),
    };
    for tool in list {
        if !(tool["type"].is_null() || tool["type"] == "function") {
            return Err("Declare each tool with type function".into());
        }
        if tool["function"]["name"].as_str().is_none_or(str::is_empty) {
            return Err("Give each tool a function name".into());
        }
        let parameters = &tool["function"]["parameters"];
        if !(parameters.is_null() || parameters.is_object()) {
            return Err("Describe tool parameters with a JSON schema object".into());
        }
    }
    match &body["tool_choice"] {
        Value::Null => (),
        Value::String(s) if s == "auto" => (),
        Value::String(s) if s == "none" => return Ok(None),
        choice => {
            let name = &choice["function"]["name"];
            let named = choice["type"] == "function" && name.is_string();
            if !(named || choice == "required") {
                return Err(
                    "Use tool_choice auto, none, required or a function by its name".into(),
                );
            }
            if !list
                .iter()
                .any(|tool| !named || tool["function"]["name"] == *name)
            {
                return Err("Declare the function that tool_choice asks for in tools".into());
            }
        }
    }
    Ok((!list.is_empty()).then(|| json!(list)))
}

/// Normalize an assistant message's `tool_calls`: each call's arguments
/// become a JSON object. A module decides about those that are none, such as a
/// call that an output limit cut. Returns whether the message holds calls.
fn tool_calls(message: &mut Value) -> Result<bool> {
    let Some(calls) = message.get_mut("tool_calls") else {
        return Ok(false);
    };
    if calls.is_null() {
        return Ok(false);
    }
    if message["role"] != "assistant" {
        return Err("Only assistant messages carry tool_calls".into());
    }
    let calls = message["tool_calls"]
        .as_array_mut()
        .ok_or("Pass tool_calls as a list")?;
    for call in calls.iter_mut() {
        let function = &mut call["function"];
        if function["name"].as_str().is_none_or(str::is_empty) {
            return Err("Name the function of each tool call".into());
        }
        function["arguments"] = match function["arguments"].take() {
            Value::Null => json!({}),
            Value::String(text) if text.trim().is_empty() => json!({}),
            Value::String(text) => match serde_json::from_str(&text) {
                Ok(Value::Object(arguments)) => arguments.into(),
                _ => text.into(),
            },
            v => v,
        };
    }
    Ok(!calls.is_empty())
}

/// The calls a generation produced, in the OpenAI shape with string
/// arguments. With `parallel_tool_calls: false` only the first is kept.
pub(crate) fn generated_calls(stats: &Value, id: &str, parallel: bool) -> Vec<Value> {
    let calls = stats["tool_calls"].as_array().cloned().unwrap_or_default();
    calls
        .into_iter()
        .take(if parallel { usize::MAX } else { 1 })
        .enumerate()
        .map(|(i, call)| {
            json!({"id":format!("call_{id}_{i}"),"type":"function","function":{
                "name":call["name"],"arguments":call["arguments"].to_string()}})
        })
        .collect()
}

struct Reply {
    chat: bool,
    id: String,
    model: String,
    created: u64,
    details: bool,
    usage: bool,
    parallel: bool,
}
impl Reply {
    fn message(&self, choices: Value, stream: bool) -> Value {
        let object = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            _ => "text_completion",
        };
        json!({"id":self.id,"object":object,"created":self.created,"model":self.model,"choices":choices})
    }
    fn chunk(&self, delta: Value, reason: Value) -> Value {
        let choice = if self.chat {
            json!({"index":0,"delta":delta,"finish_reason":reason,"logprobs":null})
        } else {
            json!({"index":0,"text":delta["content"].as_str().unwrap_or(""),"finish_reason":reason,"logprobs":null})
        };
        let mut v = self.message(json!([choice]), true);
        if self.usage {
            v["usage"] = Value::Null;
        }
        v
    }
}
/// The change that a piece of the reply makes to its message.
fn delta(piece: Piece) -> Value {
    let mut delta = json!({});
    if !piece.reasoning.is_empty() {
        delta["reasoning_content"] = json!(piece.reasoning);
    }
    if !piece.answer.is_empty() || piece.reasoning.is_empty() {
        delta["content"] = json!(piece.answer);
    }
    delta
}
fn usage(stats: &Value, split: &Split) -> Value {
    let p = stats["prompt_tokens"].as_u64().unwrap_or_default();
    let n = stats["completion_tokens"].as_u64().unwrap_or_default();
    json!({"prompt_tokens":p,"completion_tokens":n,"total_tokens":p+n,
        "prompt_tokens_details":{"cached_tokens":stats["cached_tokens"].as_u64().unwrap_or_default()},
        "completion_tokens_details":{"reasoning_tokens":split.tokens}})
}
fn event(v: Value) -> std::result::Result<SseEvent, std::convert::Infallible> {
    Ok(SseEvent::default().data(v.to_string()))
}
/// The first event of a reply, or the failure of a request that ends before it. A
/// stream does not wait for it longer than `SILENCE`.
pub(crate) async fn first(rx: &mut Events, streams: bool) -> crate::Answer<Option<Event>> {
    let event = if streams {
        match tokio::time::timeout(SILENCE, rx.next()).await {
            Ok(event) => event,
            Err(_) => return Ok(None),
        }
    } else {
        rx.next().await
    };
    match event {
        Some(Event::Error(e)) => Err(e),
        first => Ok(first),
    }
}
pub(crate) async fn generate(app: App, req: Request, chat: bool) -> Response {
    let arrival = Instant::now();
    let responses = req.uri().path() == "/v1/responses";
    let (mut body, model) = match accept(&app, req).await {
        Ok(accepted) => accepted,
        Err((code, message)) => return error(code, message),
    };
    let declared = json!({"tools":body["tools"].clone(),"tool_choice":body["tool_choice"].clone(),
        "parallel_tool_calls":body["parallel_tool_calls"].clone()});
    if responses {
        if let Err(e) = crate::responses::translate(&mut body) {
            return error(400, &e);
        }
    }
    let asked = if chat && !responses {
        match take_scores(&mut body) {
            Ok(asked) => asked,
            Err(e) => return error(400, &e),
        }
    } else {
        None
    };
    let (mut request, ids) = match translate(&mut body, chat) {
        Ok(v) => v,
        Err(e) => return error(400, &e),
    };
    let scores = asked.is_some();
    if let Some(asked) = asked {
        request.as_object_mut().unwrap().extend(asked);
        // The SDK checks the model that serves the request. A stream would learn that too
        // late for a status if it has to wait.
        let resident = app.shared.state.read().unwrap().model.clone();
        if let Err(e) = lwie::check_token_scores(&request, &resident.unwrap_or_default()) {
            return failed(&e.into());
        }
    }
    let mut rx = match app.generate(model.clone(), request, ids, arrival) {
        Ok(v) => v,
        Err(e) => return failed(&e),
    };
    let prefix = if chat { "chatcmpl" } else { "cmpl" };
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let reply = Reply {
        chat,
        model,
        id: format!("{prefix}-{}", unique()),
        created: now.as_secs(),
        details: body["lwie_details"] == true,
        usage: body["stream_options"]["include_usage"] == true,
        parallel: body["parallel_tool_calls"] != false,
    };
    let streams = body["stream"] == true;
    let first = match first(&mut rx, streams).await {
        Ok(first) => first,
        Err(e) => return failed(&e),
    };
    if responses {
        return crate::responses::send(
            &reply.model,
            &reply.id,
            reply.created,
            streams,
            &declared,
            first,
            rx,
        )
        .await;
    }
    let mut split = Split::default();
    if streams {
        // Clients that time out on missing events do not count comments.
        let mut alive = KeepAlive::new().interval(SILENCE);
        if chat {
            let nothing = reply.chunk(json!({}), Value::Null);
            alive = alive.event(SseEvent::default().data(nothing.to_string()));
        }
        let stream = async_stream::stream! {
            if chat{yield event(reply.chunk(json!({"role":"assistant","content":""}),Value::Null));}
            let mut item=match first{Some(first)=>Some(first),None=>rx.next().await};
            while let Some(next)=item{
                match next{
                    Event::Thinking=>split.open(),
                    Event::Token(id,text)=>{
                        let piece=split.token(&text);
                        if piece!=Piece::default()||reply.details{
                            let mut v=reply.chunk(delta(piece),Value::Null);
                            if reply.details{v["lwie_token_id"]=json!(id);}
                            yield event(v);
                        }
                    }
                    Event::End(stats)=>{
                        let last=split.end(stats["tail"].as_str().unwrap_or(""));
                        if last!=Piece::default(){
                            yield event(reply.chunk(delta(last),Value::Null));
                        }
                        let calls=generated_calls(&stats,&reply.id,reply.parallel);
                        for (i,call) in calls.iter().enumerate(){
                            let mut call=call.clone();
                            call["index"]=json!(i);
                            yield event(reply.chunk(json!({"tool_calls":[call]}),Value::Null));
                        }
                        if scores{
                            let mut v=reply.chunk(json!({}),Value::Null);
                            place_scores(&mut v,&stats);
                            yield event(v);
                        }
                        let reason=if calls.is_empty(){stats["finish_reason"].clone()}else{json!("tool_calls")};
                        let mut v=reply.chunk(json!({}),reason);
                        if reply.details{v["lwie_timing"]=stats["timing"].clone();}
                        yield event(v);
                        if reply.usage{
                            let mut v=reply.message(json!([]),true);v["usage"]=usage(&stats,&split);yield event(v);
                        }
                        yield Ok(SseEvent::default().data("[DONE]"));break;
                    }
                    Event::Error(e)=>{
                        yield event(problem(&e));
                        yield Ok(SseEvent::default().data("[DONE]"));break;
                    }
                }
                item=rx.next().await;
            }
        };
        return Sse::new(stream).keep_alive(alive).into_response();
    }
    let mut output = Piece::default();
    let mut tokens = Vec::new();
    let mut item = first;
    while let Some(next) = item {
        match next {
            Event::Thinking => split.open(),
            Event::Token(id, text) => {
                output.add(split.token(&text));
                if reply.details {
                    tokens.push(id)
                }
            }
            Event::End(stats) => {
                output.add(split.end(stats["tail"].as_str().unwrap_or("")));
                let mut choice =
                    json!({"index":0,"finish_reason":stats["finish_reason"],"logprobs":null});
                let calls = generated_calls(&stats, &reply.id, reply.parallel);
                if chat {
                    choice["message"] = json!({"role":"assistant","content":output.answer});
                    if !output.reasoning.is_empty() {
                        choice["message"]["reasoning_content"] = json!(output.reasoning);
                    }
                    if !calls.is_empty() {
                        if output.answer.trim().is_empty() {
                            choice["message"]["content"] = Value::Null;
                        }
                        choice["message"]["tool_calls"] = json!(calls);
                        choice["finish_reason"] = json!("tool_calls");
                    }
                } else {
                    choice["text"] = json!(output.answer)
                }
                let mut result = reply.message(json!([choice]), false);
                result["usage"] = usage(&stats, &split);
                if scores {
                    place_scores(&mut result, &stats);
                }
                if reply.details {
                    result["lwie_token_ids"] = json!(tokens);
                    result["lwie_timing"] = stats["timing"].clone();
                }
                return Json(result).into_response();
            }
            Event::Error(e) => return failed(&e),
        }
        item = rx.next().await;
    }
    error(500, "Incomplete generation")
}
