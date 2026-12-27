//! Stateless text requests and typed Responses events.
use crate::{worker::Event, Result};
use axum::{
    response::{
        sse::{Event as SseEvent, KeepAlive},
        IntoResponse, Response, Sse,
    },
    Json,
};
use serde_json::{json, Value};
use tokio::sync::mpsc::Receiver;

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
    if body["text"]["format"]
        .get("type")
        .is_some_and(|t| t != "text")
    {
        return Err("Select plain text output".into());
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

struct Text {
    response: Value,
    item: Value,
    part: Value,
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
            sequence: 0,
            opened: false,
            calls: Vec::new(),
        }
    }
    fn finish(&mut self, mut text: String, stats: Value, id: &str) {
        text.push_str(stats["tail"].as_str().unwrap_or(""));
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
        if message {
            output.push(self.item.clone());
        }
        output.extend(self.calls.iter().cloned());
        self.response["output"] = json!(output);
        let total = stats["prompt_tokens"].as_u64().unwrap_or(0)
            + stats["completion_tokens"].as_u64().unwrap_or(0);
        self.response["usage"] = json!({"input_tokens":stats["prompt_tokens"],"input_tokens_details":{"cached_tokens":stats["cached_tokens"].as_u64().unwrap_or_default()},
            "output_tokens":stats["completion_tokens"],"output_tokens_details":{"reasoning_tokens":0},"total_tokens":total});
    }
    fn event(
        &mut self,
        kind: &str,
        mut data: Value,
    ) -> std::result::Result<SseEvent, std::convert::Infallible> {
        let name = format!("response.{kind}");
        data["type"] = json!(name);
        data["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        if kind.starts_with("output_") || kind.starts_with("content_part") {
            data["output_index"] = json!(0);
            if !kind.starts_with("output_item") {
                data["item_id"] = self.item["id"].clone();
                data["content_index"] = json!(0);
            }
        }
        Ok(SseEvent::default().event(name).data(data.to_string()))
    }
    /// Announce the message item before its first text.
    fn open(&mut self) -> Vec<std::result::Result<SseEvent, std::convert::Infallible>> {
        if self.opened {
            return Vec::new();
        }
        self.opened = true;
        vec![
            self.event("output_item.added", json!({"item":self.item})),
            self.event("content_part.added", json!({"part":self.part})),
        ]
    }
    /// The events of one generated function call at `index` in the output.
    fn call_events(
        &mut self,
        index: usize,
        call: Value,
    ) -> Vec<std::result::Result<SseEvent, std::convert::Infallible>> {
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
    first: Event,
    mut rx: Receiver<Event>,
) -> Response {
    let mut state = Text::new(model, id, time, declared);
    let id = id.to_owned();
    let mut text = String::new();
    let mut current = Some(first);
    if stream {
        let events = async_stream::stream! {
            yield state.event("created",json!({"response":state.response}));
            yield state.event("in_progress",json!({"response":state.response}));
            while let Some(event)=current{
                match event{
                    Event::Token(_,piece)=>{
                        if !piece.is_empty(){
                            for e in state.open(){yield e;}
                            text.push_str(&piece);
                            yield state.event("output_text.delta",json!({"delta":piece,"logprobs":[]}));
                        }
                    }
                    Event::End(stats)=>{
                        if let Some(tail)=stats["tail"].as_str().filter(|s|!s.is_empty()){
                            for e in state.open(){yield e;}
                            yield state.event("output_text.delta",json!({"delta":tail,"logprobs":[]}));
                        }
                        state.finish(text,stats,&id);
                        if state.calls.is_empty(){
                            for e in state.open(){yield e;}
                        }
                        if state.opened{
                            yield state.event("output_text.done",json!({"text":state.part["text"],"logprobs":[]}));
                            yield state.event("content_part.done",json!({"part":state.part}));
                            yield state.event("output_item.done",json!({"item":state.item}));
                        }
                        let base=state.opened as usize;
                        for (i,call) in state.calls.clone().into_iter().enumerate(){
                            for e in state.call_events(base+i,call){yield e;}
                        }
                        let kind=if state.response["status"]=="completed"{"completed"}else{"incomplete"};
                        yield state.event(kind,json!({"response":state.response}));
                        return;
                    }
                    Event::Error(e)=>{
                        state.response["status"]=json!("failed");
                        state.response["error"]=json!({"code":"server_error","message":e});
                        yield state.event("failed",json!({"response":state.response}));
                        return;
                    }
                }
                current=rx.recv().await;
            }
        };
        return Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    while let Some(event) = current {
        match event {
            Event::Token(_, piece) => text.push_str(&piece),
            Event::End(stats) => {
                state.finish(text, stats, &id);
                return Json(state.response).into_response();
            }
            Event::Error(e) => return crate::http::error(500, &e),
        }
        current = rx.recv().await;
    }
    crate::http::error(500, "Incomplete generation")
}
