//! Stateless text requests and typed Responses events.
use crate::reasoning::{Piece, Split};
use crate::{
    worker::{Event, Events},
    Result,
};
use axum::{
    response::{
        sse::{Event as SseEvent, KeepAlive},
        IntoResponse, Response, Sse,
    },
    Json,
};
use serde_json::{json, Value};

pub fn translate(body: &mut Value) -> Result<()> {
    for name in [
        "previous_response_id",
        "conversation",
        "background",
        "store",
    ] {
        if !body[name].is_null() && body[name] != false {
            return Err(format!(
                "Send the full text input with store=false and omit {name}"
            ));
        }
    }
    // The chat format keeps the schema and its options one level deeper.
    if !(body["text"].is_null() || body["text"].is_object()) {
        return Err("Pass text as an object".into());
    }
    let format = body["text"]["format"].clone();
    if format["type"] == "json_schema" {
        body["response_format"] = json!({"type":"json_schema","json_schema":{
            "name":format["name"],"strict":format["strict"],"schema":format["schema"]}});
    } else if !format.is_null() {
        body["response_format"] = format;
    }
    if body["tool_choice"]["type"] == "function" {
        body["tool_choice"] =
            json!({"type":"function","function":{"name":body["tool_choice"]["name"]}});
    }
    if !body["tools"].is_null() {
        let tools = body["tools"].as_array().ok_or("Pass tools as a list")?;
        let mut functions = Vec::new();
        for tool in tools {
            if tool["type"] != "function" {
                return Err("Declare each tool with type function".into());
            }
            let mut function = json!({"name":tool["name"]});
            for key in ["description", "parameters"] {
                if !tool[key].is_null() {
                    function[key] = tool[key].clone();
                }
            }
            if tool["strict"] == true {
                function["strict"] = json!(true);
            }
            functions.push(json!({"type":"function","function":function}));
        }
        body["tools"] = json!(functions);
    }
    let mut messages: Vec<Value> = vec![];
    if let Some(instructions) = body["instructions"].as_str() {
        messages.push(json!({"role":"system","content":instructions}));
    }
    match body["input"].take() {
        Value::String(s) => messages.push(json!({"role":"user","content":s})),
        Value::Array(input) => {
            for mut item in input {
                match item["type"].as_str() {
                    Some("function_call") => {
                        let call = json!({"id":item["call_id"],"type":"function","function":{
                            "name":item["name"],"arguments":item["arguments"]}});
                        match messages.last_mut() {
                            Some(last)
                                if last["role"] == "assistant" && last["tool_calls"].is_array() =>
                            {
                                last["tool_calls"].as_array_mut().unwrap().push(call)
                            }
                            Some(last) if last["role"] == "assistant" => {
                                last["tool_calls"] = json!([call])
                            }
                            _ => messages.push(
                                json!({"role":"assistant","content":null,"tool_calls":[call]}),
                            ),
                        }
                    }
                    Some("function_call_output") => {
                        let output = match &item["output"] {
                            Value::String(s) => s.clone(),
                            Value::Array(parts) => {
                                let mut text = String::new();
                                for p in parts {
                                    if p["type"] != "input_text" && p["type"] != "output_text" {
                                        return Err("Use text tool output".into());
                                    }
                                    text.push_str(p["text"].as_str().unwrap_or(""));
                                }
                                text
                            }
                            _ => return Err("Supply text output for each function call".into()),
                        };
                        messages.push(
                            json!({"role":"tool","tool_call_id":item["call_id"],"content":output}),
                        );
                    }
                    // Reasoning items carry no text the template uses.
                    Some("reasoning") => (),
                    None | Some("message") => {
                        if let Some(parts) = item["content"].as_array_mut() {
                            for p in parts {
                                if p["type"] != "input_text" && p["type"] != "output_text" {
                                    return Err("Use text input items".into());
                                }
                                p["type"] = json!("text");
                            }
                        }
                        messages.push(json!({"role":item["role"],"content":item["content"]}))
                    }
                    Some(other) => {
                        return Err(format!("Input items of type {other} are not supported"))
                    }
                }
            }
        }
        _ => return Err("Supply a text input or a list of messages".into()),
    }
    if !body["reasoning"]["effort"].is_null() {
        body["reasoning_effort"] = body["reasoning"]["effort"].take();
    }
    if !body["max_output_tokens"].is_null() {
        body["max_completion_tokens"] = body["max_output_tokens"].take();
    }
    body["messages"] = json!(messages);
    Ok(())
}

type Sent = std::result::Result<SseEvent, std::convert::Infallible>;

fn thought(text: &str) -> Value {
    json!({"type":"reasoning_text","text":text})
}

struct Text {
    response: Value,
    item: Value,
    part: Value,
    /// The item of the reasoning, which stands before the message.
    thought: Value,
    /// The reasoning item was announced to a streaming client.
    thinking: bool,
    /// Its text until its last events, which come before the message.
    reasoned: Option<String>,
    split: Split,
    sequence: u64,
    /// The message item was announced to a streaming client.
    opened: bool,
    calls: Vec<Value>,
}
impl Text {
    fn new(model: &str, id: &str, time: u64, declared: &Value) -> Self {
        let tools = match &declared["tools"] {
            Value::Array(t) => json!(t),
            _ => json!([]),
        };
        let choice = match &declared["tool_choice"] {
            Value::Null if tools.as_array().unwrap().is_empty() => json!("none"),
            Value::Null => json!("auto"),
            v => v.clone(),
        };
        Self {
            response: json!({"id":format!("resp_{id}"),"object":"response","created_at":time,"model":model,
                "status":"in_progress","output":[],"error":null,"incomplete_details":null,
                "parallel_tool_calls":declared["parallel_tool_calls"]!=false,"tools":tools,"tool_choice":choice,
                "store":false,"usage":null}),
            item: json!({"id":format!("msg_{id}"),"type":"message","role":"assistant","content":[],"status":"in_progress"}),
            part: json!({"type":"output_text","text":"","annotations":[],"logprobs":[]}),
            thought: json!({"id":format!("rs_{id}"),"type":"reasoning","summary":[],"content":[],"status":"in_progress"}),
            thinking: false,
            reasoned: None,
            split: Split::default(),
            sequence: 0,
            opened: false,
            calls: Vec::new(),
        }
    }
    fn finish(&mut self, reply: Piece, stats: Value, id: &str) {
        let Piece {
            reasoning,
            answer: text,
        } = reply;
        self.calls = crate::http::generated_calls(&stats, id, self.response["parallel_tool_calls"] != false)
            .into_iter()
            .enumerate()
            .map(|(i, call)| {
                json!({"id":format!("fc_{id}_{i}"),"type":"function_call","status":"completed",
                    "arguments":call["function"]["arguments"],"call_id":call["id"],"name":call["function"]["name"]})
            })
            .collect();
        let message = self.opened || !text.is_empty() || self.calls.is_empty();
        self.part["text"] = json!(text);
        self.item["content"] = json!([self.part]);
        let partial = stats["finish_reason"] == "length" && self.calls.is_empty();
        let status = json!(if partial { "incomplete" } else { "completed" });
        if partial {
            self.response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        }
        self.item["status"] = status.clone();
        self.response["status"] = status;
        let mut output = Vec::new();
        if !reasoning.is_empty() {
            self.thought["content"] = json!([thought(&reasoning)]);
            self.thought["status"] = json!("completed");
            output.push(self.thought.clone());
        }
        if message {
            output.push(self.item.clone());
        }
        output.extend(self.calls.iter().cloned());
        self.response["output"] = json!(output);
        let total = stats["prompt_tokens"].as_u64().unwrap_or(0)
            + stats["completion_tokens"].as_u64().unwrap_or(0);
        self.response["usage"] = json!({"input_tokens":stats["prompt_tokens"],"input_tokens_details":{"cached_tokens":stats["cached_tokens"].as_u64().unwrap_or_default()},
            "output_tokens":stats["completion_tokens"],"output_tokens_details":{"reasoning_tokens":self.split.tokens},"total_tokens":total});
    }
    fn event(&mut self, kind: &str, mut data: Value) -> Sent {
        let name = format!("response.{kind}");
        data["type"] = json!(name);
        data["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        // The events of the other items name their place.
        let own = data.get("output_index").is_none();
        if own && (kind.starts_with("output_") || kind.starts_with("content_part")) {
            data["output_index"] = json!(self.thinking as usize);
            if !kind.starts_with("output_item") {
                data["item_id"] = self.item["id"].clone();
                data["content_index"] = json!(0);
            }
        }
        Ok(SseEvent::default().event(name).data(data.to_string()))
    }
    /// The events of a piece of the reply.
    fn piece(&mut self, piece: &Piece) -> Vec<Sent> {
        let mut events = Vec::new();
        if !piece.reasoning.is_empty() {
            self.reasoned
                .get_or_insert_default()
                .push_str(&piece.reasoning);
            if !std::mem::replace(&mut self.thinking, true) {
                let item = self.thought.clone();
                events.push(self.event("output_item.added", json!({"output_index":0,"item":item})));
                events.push(self.thought_event("content_part.added", json!({"part":thought("")})));
            }
            events
                .push(self.thought_event("reasoning_text.delta", json!({"delta":piece.reasoning})));
        }
        if !piece.answer.is_empty() {
            events.extend(self.open());
            events.push(self.event(
                "output_text.delta",
                json!({"delta":piece.answer,"logprobs":[]}),
            ));
        }
        events
    }
    fn thought_event(&mut self, kind: &str, mut data: Value) -> Sent {
        data["item_id"] = self.thought["id"].clone();
        data["output_index"] = json!(0);
        data["content_index"] = json!(0);
        self.event(kind, data)
    }
    /// The last events of an open reasoning item.
    fn close_thought(&mut self) -> Vec<Sent> {
        let Some(text) = self.reasoned.take() else {
            return Vec::new();
        };
        let part = thought(&text);
        let mut item = self.thought.clone();
        item["content"] = json!([part]);
        item["status"] = json!("completed");
        vec![
            self.thought_event("reasoning_text.done", json!({"text":part["text"]})),
            self.thought_event("content_part.done", json!({"part":part})),
            self.event("output_item.done", json!({"output_index":0,"item":item})),
        ]
    }
    /// Announce the message item before its first text.
    fn open(&mut self) -> Vec<Sent> {
        if self.opened {
            return Vec::new();
        }
        self.opened = true;
        let mut events = self.close_thought();
        events.push(self.event("output_item.added", json!({"item":self.item})));
        events.push(self.event("content_part.added", json!({"part":self.part})));
        events
    }
    /// The events of one generated function call at `index` in the output.
    fn call_events(&mut self, index: usize, call: Value) -> Vec<Sent> {
        let mut added = call.clone();
        added["status"] = json!("in_progress");
        added["arguments"] = json!("");
        let item = |s: &mut Self, kind: &str, data: Value| {
            let mut e = data;
            e["output_index"] = json!(index);
            let name = format!("response.{kind}");
            e["type"] = json!(name);
            e["sequence_number"] = json!(s.sequence);
            s.sequence += 1;
            Ok(SseEvent::default().event(name).data(e.to_string()))
        };
        vec![
            item(self, "output_item.added", json!({"item":added})),
            item(
                self,
                "function_call_arguments.delta",
                json!({"item_id":call["id"],"delta":call["arguments"]}),
            ),
            item(
                self,
                "function_call_arguments.done",
                json!({"item_id":call["id"],"arguments":call["arguments"]}),
            ),
            item(self, "output_item.done", json!({"item":call})),
        ]
    }
}

pub async fn send(
    model: &str,
    id: &str,
    time: u64,
    stream: bool,
    declared: &Value,
    first: Option<Event>,
    mut rx: Events,
) -> Response {
    let mut state = Text::new(model, id, time, declared);
    let id = id.to_owned();
    let mut whole = Piece::default();
    if stream {
        let events = async_stream::stream! {
            yield state.event("created",json!({"response":state.response}));
            yield state.event("in_progress",json!({"response":state.response}));
            let mut current=match first{Some(first)=>Some(first),None=>rx.next().await};
            while let Some(event)=current{
                match event{
                    Event::Thinking=>state.split.open(),
                    Event::Token(_,text)=>{
                        let piece=state.split.token(&text);
                        for e in state.piece(&piece){yield e;}
                        whole.add(piece);
                    }
                    Event::End(stats)=>{
                        let last=state.split.end(stats["tail"].as_str().unwrap_or(""));
                        for e in state.piece(&last){yield e;}
                        whole.add(last);
                        state.finish(whole,stats,&id);
                        for e in state.close_thought(){yield e;}
                        if state.calls.is_empty(){
                            for e in state.open(){yield e;}
                        }
                        if state.opened{
                            yield state.event("output_text.done",json!({"text":state.part["text"],"logprobs":[]}));
                            yield state.event("content_part.done",json!({"part":state.part}));
                            yield state.event("output_item.done",json!({"item":state.item}));
                        }
                        let base=state.thinking as usize+state.opened as usize;
                        for (i,call) in state.calls.clone().into_iter().enumerate(){
                            for e in state.call_events(base+i,call){yield e;}
                        }
                        let kind=if state.response["status"]=="completed"{"completed"}else{"incomplete"};
                        yield state.event(kind,json!({"response":state.response}));
                        return;
                    }
                    Event::Error(e)=>{
                        state.response["status"]=json!("failed");
                        state.response["error"]=json!({"code":crate::http::code(&e),"message":e.message});
                        yield state.event("failed",json!({"response":state.response}));
                        return;
                    }
                }
                current=rx.next().await;
            }
        };
        return Sse::new(events)
            .keep_alive(KeepAlive::new().interval(crate::http::SILENCE))
            .into_response();
    }
    let mut current = first;
    while let Some(event) = current {
        match event {
            Event::Thinking => state.split.open(),
            Event::Token(_, text) => whole.add(state.split.token(&text)),
            Event::End(stats) => {
                whole.add(state.split.end(stats["tail"].as_str().unwrap_or("")));
                state.finish(whole, stats, &id);
                return Json(state.response).into_response();
            }
            Event::Error(e) => return crate::http::failed(&e),
        }
        current = rx.next().await;
    }
    crate::http::error(500, "Incomplete generation")
}
