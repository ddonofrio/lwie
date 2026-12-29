//! The Anthropic Messages format over a chat request.
use crate::http::{accept, meaning, SILENCE};
use crate::reasoning::{Piece, Split};
use crate::worker::{Event, Events, Failure, Kind};
use crate::{App, Result, Shared};
use axum::{
    extract::{Request, State},
    http::StatusCode,
    response::{
        sse::{Event as SseEvent, KeepAlive},
        IntoResponse, Response, Sse,
    },
    Json,
};
use serde_json::{json, Value};
use std::time::Instant;

/// Claude Code puts a line of its own accounting before the instructions. It is none, and
/// where it changes between requests no prompt would share its start with the last one.
const ACCOUNTING: &str = "x-anthropic-billing-header:";

/// Clients keep the signature of a thinking block and send it back. Nothing here reads it,
/// and some clients drop a block that has none.
const SIGNATURE: &str = "lwie";

pub(crate) fn problem(code: u16, message: &str) -> Value {
    let kind = match code {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        400..500 => "invalid_request_error",
        503 => "overloaded_error",
        _ => "api_error",
    };
    json!({"type":"error","error":{"type":kind,"message":message}})
}

pub(crate) fn error(code: u16, message: &str) -> Response {
    let status = StatusCode::from_u16(code).unwrap();
    (status, Json(problem(code, message))).into_response()
}

/// The status and the text of a failure. Clients know a prompt that is too long by the
/// words that Anthropic uses, and shorten the conversation.
fn explain(failure: &Failure) -> (u16, String) {
    let mut message = failure.message.clone();
    if failure.kind == Kind::Context {
        let numbers: Vec<&str> = message
            .split(|c: char| !c.is_ascii_digit())
            .filter(|part| !part.is_empty())
            .collect();
        message = match numbers[..] {
            [most, prompt, ..] => format!("prompt is too long: {prompt} tokens > {most} maximum"),
            _ => format!("prompt is too long: {message}"),
        };
    }
    (meaning(failure.kind).0, message)
}

fn failed(failure: &Failure) -> Response {
    let (code, message) = explain(failure);
    error(code, &message)
}

/// The text of a string or of a list of text blocks.
fn text(content: &Value, place: &str) -> Result<String> {
    match content {
        Value::Null => Ok(String::new()),
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => blocks
            .iter()
            .map(|block| match (block["type"].as_str(), &block["text"]) {
                (Some("text"), Value::String(text)) => Ok(text.as_str()),
                (Some("text"), _) => Err("Supply the text of each text block".into()),
                (kind, _) => Err(unsupported(kind, place)),
            })
            .collect(),
        _ => Err(format!("Pass {place} as text or a list of text blocks")),
    }
}

fn unsupported(kind: Option<&str>, place: &str) -> String {
    let kind = kind.unwrap_or("unknown");
    format!("This model reads text only. Remove the block of type {kind} from {place}")
}

fn system(content: &Value) -> Result<String> {
    let mut content = content.clone();
    if let Some(blocks) = content.as_array_mut() {
        blocks.retain(|block| {
            let text = block["text"].as_str();
            text.is_none_or(|text| !text.starts_with(ACCOUNTING))
        });
    }
    text(&content, "system")
}

/// Adds the chat messages of a user turn: its tool results and its text, in their order.
fn user(content: &Value, messages: &mut Vec<Value>) -> Result<()> {
    let Some(blocks) = content.as_array() else {
        let text = text(content, "a user message")?;
        messages.push(json!({"role":"user","content":text}));
        return Ok(());
    };
    let mut said: Option<String> = None;
    for block in blocks {
        if block["type"] == "tool_result" {
            if let Some(text) = said.take() {
                messages.push(json!({"role":"user","content":text}));
            }
            let id = block["tool_use_id"].as_str();
            let id = id.ok_or("Name the tool_use_id of each tool result")?;
            let result = text(&block["content"], "a tool result")?;
            messages.push(json!({"role":"tool","tool_call_id":id,"content":result}));
        } else {
            let more = text(&json!([block]), "a user message")?;
            said.get_or_insert_default().push_str(&more);
        }
    }
    if let Some(text) = said {
        messages.push(json!({"role":"user","content":text}));
    }
    Ok(())
}

fn assistant(content: &Value) -> Result<Value> {
    let Some(blocks) = content.as_array() else {
        let text = text(content, "an assistant message")?;
        return Ok(json!({"role":"assistant","content":text}));
    };
    let (mut said, mut thought, mut calls) = (String::new(), String::new(), Vec::new());
    for block in blocks {
        match block["type"].as_str() {
            Some("thinking") => thought.push_str(block["thinking"].as_str().unwrap_or("")),
            // No other model can read it.
            Some("redacted_thinking") => (),
            Some("tool_use") => calls.push(json!({"id":block["id"],"type":"function",
                "function":{"name":block["name"],"arguments":block["input"]}})),
            _ => said.push_str(&text(&json!([block]), "an assistant message")?),
        }
    }
    let mut message = json!({"role":"assistant","content":said});
    if !thought.is_empty() {
        message["reasoning_content"] = json!(thought);
    }
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    Ok(message)
}

fn tools(list: &Value) -> Result<Value> {
    let list = match list {
        Value::Null => return Ok(Value::Null),
        Value::Array(list) => list,
        _ => return Err("Pass tools as a list".into()),
    };
    list.iter()
        .map(|tool| {
            if !(tool["type"].is_null() || tool["type"] == "custom") {
                return Err(format!(
                    "Declare custom tools. This service does not run {}",
                    tool["type"]
                ));
            }
            let mut function = json!({"name":tool["name"]});
            if !tool["description"].is_null() {
                function["description"] = tool["description"].clone();
            }
            function["parameters"] = tool["input_schema"].clone();
            if tool["strict"] == true {
                function["strict"] = json!(true);
            }
            Ok(json!({"type":"function","function":function}))
        })
        .collect()
}

/// The chat request that a Messages request stands for.
pub(crate) fn translate(body: &Value) -> Result<Value> {
    let mut messages = Vec::new();
    let system = system(&body["system"])?;
    if !system.is_empty() {
        messages.push(json!({"role":"system","content":system}));
    }
    let turns = body["messages"].as_array().filter(|list| !list.is_empty());
    let turns = turns.ok_or("Pass a list of messages")?;
    for turn in turns {
        match turn["role"].as_str() {
            Some("user") => user(&turn["content"], &mut messages)?,
            Some("assistant") => messages.push(assistant(&turn["content"])?),
            // Claude Code tries the role system first, with tools that it declares in part.
            // This refusal makes it declare them in full.
            _ => return Err("Use the roles user and assistant".into()),
        }
    }
    if turns.last().unwrap()["role"] == "assistant" {
        return Err("End the messages with one of the user. This service does not continue a message of the assistant".into());
    }
    let mut chat = json!({"messages":messages,"tools":tools(&body["tools"])?});
    for key in ["max_tokens", "temperature", "top_p", "top_k", "stream"] {
        chat[key] = body[key].clone();
    }
    chat["stop"] = match &body["stop_sequences"] {
        Value::Array(list) if list.is_empty() => Value::Null,
        list @ (Value::Null | Value::Array(_)) => list.clone(),
        _ => return Err("Pass stop_sequences as a list".into()),
    };
    chat["enable_thinking"] = match body["thinking"]["type"].as_str() {
        None if body["thinking"].is_null() => json!(false),
        Some("disabled") => json!(false),
        Some("enabled" | "adaptive") => json!(true),
        _ => return Err("Use thinking of type enabled, adaptive or disabled".into()),
    };
    chat["reasoning_effort"] = body["output_config"]["effort"].clone();
    let format = &body["output_config"]["format"];
    if !format.is_null() {
        chat["response_format"] = json!({"type":format["type"],
            "json_schema":{"name":"output","strict":true,"schema":format["schema"]}});
    }
    let choice = &body["tool_choice"];
    chat["tool_choice"] = match choice["type"].as_str() {
        None if choice.is_null() => Value::Null,
        Some(kind @ ("auto" | "none")) => json!(kind),
        Some("any") => json!("required"),
        Some("tool") => json!({"type":"function","function":{"name":choice["name"]}}),
        _ => return Err("Use tool_choice of type auto, any, tool or none".into()),
    };
    if choice["disable_parallel_tool_use"] == true {
        chat["parallel_tool_calls"] = json!(false);
    }
    Ok(chat)
}

/// Clients add the cached tokens to the others.
fn usage(stats: &Value) -> Value {
    let count = |name: &str| stats[name].as_u64().unwrap_or_default();
    let cached = count("cached_tokens");
    json!({"input_tokens":count("prompt_tokens").saturating_sub(cached),
        "cache_creation_input_tokens":0,"cache_read_input_tokens":cached,
        "output_tokens":count("completion_tokens")})
}

/// Why the reply ended, and the stop sequence that it met.
fn ending(stats: &Value, calls: bool) -> (Value, Value) {
    let met = &stats["stop_sequence"];
    let reason = if calls {
        "tool_use"
    } else if !met.is_null() {
        "stop_sequence"
    } else if stats["finish_reason"] == "length" {
        "max_tokens"
    } else {
        "end_turn"
    };
    let met = if calls { &Value::Null } else { met };
    (json!(reason), met.clone())
}

/// The tool uses of a reply. Only the first is kept when the client wants no more.
fn uses(stats: &Value, id: &str, parallel: bool) -> Vec<Value> {
    let calls = stats["tool_calls"].as_array().into_iter().flatten();
    calls
        .take(if parallel { usize::MAX } else { 1 })
        .enumerate()
        .map(|(i, call)| {
            json!({"type":"tool_use","id":format!("toolu_{id}_{i}"),
                "name":call["name"],"input":call["arguments"]})
        })
        .collect()
}

type Sent = std::result::Result<SseEvent, std::convert::Infallible>;

fn event(data: Value) -> Sent {
    let name = data["type"].as_str().unwrap_or_default().to_owned();
    Ok(SseEvent::default().event(name).data(data.to_string()))
}

/// The content blocks of a stream. One is open at a time.
#[derive(Default)]
struct Blocks {
    /// The number of blocks that were opened.
    count: usize,
    open: Option<&'static str>,
    /// White space at the start of the answer. It is no text if a tool use follows.
    held: String,
}

impl Blocks {
    fn delta(&self, delta: Value) -> Sent {
        event(json!({"type":"content_block_delta","index":self.count - 1,"delta":delta}))
    }
    fn begin(&mut self, block: Value) -> Sent {
        self.count += 1;
        event(json!({"type":"content_block_start","index":self.count - 1,"content_block":block}))
    }
    fn close(&mut self) -> Vec<Sent> {
        let mut events = Vec::new();
        if let Some(kind) = self.open.take() {
            if kind == "thinking" {
                events.push(self.delta(json!({"type":"signature_delta","signature":SIGNATURE})));
            }
            events.push(event(
                json!({"type":"content_block_stop","index":self.count - 1}),
            ));
        }
        events
    }
    fn write(&mut self, kind: &'static str, text: &str) -> Vec<Sent> {
        let mut events = Vec::new();
        if self.open != Some(kind) {
            events.extend(self.close());
            let mut block = json!({"type":kind,kind:""});
            if kind == "thinking" {
                block["signature"] = json!("");
            }
            events.push(self.begin(block));
            self.open = Some(kind);
        }
        events.push(self.delta(json!({"type":format!("{kind}_delta"),kind:text})));
        events
    }
    fn piece(&mut self, piece: Piece) -> Vec<Sent> {
        let mut events = Vec::new();
        if !piece.reasoning.is_empty() {
            events.extend(self.write("thinking", &piece.reasoning));
        }
        self.held.push_str(&piece.answer);
        if self.open == Some("text") && !self.held.is_empty() || !self.held.trim().is_empty() {
            let text = std::mem::take(&mut self.held);
            events.extend(self.write("text", &text));
        }
        events
    }
    fn tool(&mut self, mut block: Value) -> Vec<Sent> {
        let input = block["input"].take();
        block["input"] = json!({});
        let mut events = self.close();
        events.push(self.begin(block));
        events
            .push(self.delta(json!({"type":"input_json_delta","partial_json":input.to_string()})));
        self.open = Some("tool_use");
        events
    }
}

/// `POST /v1/messages`
pub async fn create(State(app): State<App>, req: Request) -> Response {
    let arrival = Instant::now();
    let (body, model) = match accept(&app, req).await {
        Ok(accepted) => accepted,
        Err((code, message)) => return error(code, message),
    };
    if body["max_tokens"].as_u64().unwrap_or_default() == 0 {
        return error(400, "Set max_tokens to a positive integer");
    }
    let asked = translate(&body).and_then(|mut chat| {
        let parallel = chat["parallel_tool_calls"] != false;
        let streams = chat["stream"] == true;
        let (request, _) = crate::http::translate(&mut chat, true)?;
        Ok((request, parallel, streams))
    });
    let (request, parallel, streams) = match asked {
        Ok(asked) => asked,
        Err(e) => return error(400, &e),
    };
    let mut rx = match app.generate(model.clone(), request, vec![], arrival) {
        Ok(rx) => rx,
        Err(e) => return failed(&e),
    };
    let first = match crate::http::first(&mut rx, streams).await {
        Ok(first) => first,
        Err(e) => return failed(&e),
    };
    let id = crate::http::unique();
    if streams {
        stream(model, id, parallel, first, rx)
    } else {
        whole(model, id, parallel, first, rx).await
    }
}

fn message(model: &str, id: &str) -> Value {
    json!({"id":format!("msg_{id}"),"type":"message","role":"assistant","model":model,
        "content":[],"stop_reason":null,"stop_sequence":null,"usage":usage(&Value::Null)})
}

async fn whole(
    model: String,
    id: String,
    parallel: bool,
    first: Option<Event>,
    mut rx: Events,
) -> Response {
    let mut split = Split::default();
    let mut output = Piece::default();
    let mut item = first;
    while let Some(next) = item {
        match next {
            Event::Thinking => split.open(),
            Event::Token(_, text) => output.add(split.token(&text)),
            Event::End(stats) => {
                output.add(split.end(stats["tail"].as_str().unwrap_or("")));
                let uses = uses(&stats, &id, parallel);
                let mut content = Vec::new();
                if !output.reasoning.is_empty() {
                    content.push(json!({"type":"thinking","thinking":output.reasoning,
                        "signature":SIGNATURE}));
                }
                if !output.answer.is_empty()
                    && (uses.is_empty() || !output.answer.trim().is_empty())
                {
                    content.push(json!({"type":"text","text":output.answer}));
                }
                let mut reply = message(&model, &id);
                (reply["stop_reason"], reply["stop_sequence"]) = ending(&stats, !uses.is_empty());
                content.extend(uses);
                reply["content"] = json!(content);
                reply["usage"] = usage(&stats);
                return Json(reply).into_response();
            }
            Event::Error(e) => return failed(&e),
        }
        item = rx.next().await;
    }
    error(500, "Incomplete generation")
}

fn stream(
    model: String,
    id: String,
    parallel: bool,
    first: Option<Event>,
    mut rx: Events,
) -> Response {
    let events = async_stream::stream! {
        yield event(json!({"type":"message_start","message":message(&model,&id)}));
        let mut split=Split::default();
        let mut blocks=Blocks::default();
        let mut item=match first{Some(first)=>Some(first),None=>rx.next().await};
        while let Some(next)=item{
            match next{
                Event::Thinking=>split.open(),
                Event::Token(_,text)=>{
                    for e in blocks.piece(split.token(&text)){yield e;}
                }
                Event::End(stats)=>{
                    for e in blocks.piece(split.end(stats["tail"].as_str().unwrap_or(""))){yield e;}
                    let uses=uses(&stats,&id,parallel);
                    let (reason,met)=ending(&stats,!uses.is_empty());
                    let held=std::mem::take(&mut blocks.held);
                    if uses.is_empty()&&!held.is_empty(){
                        for e in blocks.write("text",&held){yield e;}
                    }
                    for block in uses{
                        for e in blocks.tool(block){yield e;}
                    }
                    for e in blocks.close(){yield e;}
                    yield event(json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_sequence":met},
                        "usage":usage(&stats)}));
                    yield event(json!({"type":"message_stop"}));
                    return;
                }
                Event::Error(e)=>{
                    let (code,message)=explain(&e);
                    yield event(problem(code,&message));
                    return;
                }
            }
            item=rx.next().await;
        }
    };
    let ping = SseEvent::default().event("ping").data(r#"{"type":"ping"}"#);
    Sse::new(events)
        .keep_alive(KeepAlive::new().interval(SILENCE).event(ping))
        .into_response()
}

/// Counts with the tokenizer of the resident model, which it opens at the first request.
fn tokens(shared: &Shared, model: &str, request: &Value) -> std::result::Result<u64, Failure> {
    let mut counter = shared.counter.lock().unwrap();
    // Under the lock, so that no counter outlives its model.
    let config = shared.state.read().unwrap().model.clone();
    let config = config.filter(|config| config["profile"] == model);
    let config = config.ok_or_else(|| {
        Failure::new(
            Kind::Unavailable,
            "The resident model changed before counting",
        )
    })?;
    let invalid = |e: String| Failure::new(Kind::Invalid, e);
    if !counter.as_ref().is_some_and(|open| open.serves(&config)) {
        *counter = None;
        let open = lwie::Counter::open(&config).map_err(|e| {
            let unsupported = e == lwie::COUNTING_UNSUPPORTED;
            let kind = if unsupported {
                Kind::Invalid
            } else {
                Kind::Internal
            };
            Failure::new(kind, e)
        })?;
        *counter = Some(open);
    }
    let open = counter.as_mut().expect("opened above");
    open.count(&config, request).map_err(invalid)
}

/// `POST /v1/messages/count_tokens`. It runs beside a generation and waits for none.
pub async fn count(State(app): State<App>, req: Request) -> Response {
    let (body, model) = match accept(&app, req).await {
        Ok(accepted) => accepted,
        Err((code, message)) => return error(code, message),
    };
    let request = translate(&body)
        .and_then(|mut chat| crate::http::translate(&mut chat, true))
        .map(|(request, _)| request);
    let request = match request {
        Ok(request) => request,
        Err(e) => return error(400, &e),
    };
    let shared = app.shared.clone();
    let counted = tokio::task::spawn_blocking(move || tokens(&shared, &model, &request)).await;
    match counted {
        Ok(Ok(count)) => Json(json!({"input_tokens":count})).into_response(),
        Ok(Err(e)) => failed(&e),
        Err(_) => error(500, "Counting stopped"),
    }
}
