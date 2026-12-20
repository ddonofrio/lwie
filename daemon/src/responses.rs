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
    let mut messages = vec![];
    if let Some(instructions) = body["instructions"].as_str() {
        messages.push(json!({"role":"system","content":instructions}));
    }
    match body["input"].take() {
        Value::String(s) => messages.push(json!({"role":"user","content":s})),
        Value::Array(input) => {
            for mut message in input {
                if let Some(parts) = message["content"].as_array_mut() {
                    for p in parts {
                        if p["type"] != "input_text" && p["type"] != "output_text" {
                            return Err("Use text input items".into());
                        }
                        p["type"] = json!("text");
                    }
                }
                messages.push(message)
            }
        }
        _ => return Err("Supply a text input or a list of messages".into()),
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
}
impl Text {
    fn new(model: &str, id: &str, time: u64) -> Self {
        Self {
            response: json!({"id":format!("resp_{id}"),"object":"response","created_at":time,"model":model,
                "status":"in_progress","output":[],"error":null,"incomplete_details":null,
                "parallel_tool_calls":false,"tools":[],"tool_choice":"none","store":false,"usage":null}),
            item: json!({"id":format!("msg_{id}"),"type":"message","role":"assistant","content":[],"status":"in_progress"}),
            part: json!({"type":"output_text","text":"","annotations":[],"logprobs":[]}),
            sequence: 0,
        }
    }
    fn finish(&mut self, mut text: String, stats: Value) {
        text.push_str(stats["tail"].as_str().unwrap_or(""));
        self.part["text"] = json!(text);
        self.item["content"] = json!([self.part]);
        let partial = stats["finish_reason"] == "length";
        let status = json!(if partial { "incomplete" } else { "completed" });
        if partial {
            self.response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        }
        self.item["status"] = status.clone();
        self.response["status"] = status;
        self.response["output"] = json!([self.item]);
        let total = stats["prompt_tokens"].as_u64().unwrap_or(0)
            + stats["completion_tokens"].as_u64().unwrap_or(0);
        self.response["usage"] = json!({"input_tokens":stats["prompt_tokens"],"input_tokens_details":{"cached_tokens":0},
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
}

pub async fn send(
    model: &str,
    id: &str,
    time: u64,
    stream: bool,
    first: Event,
    mut rx: Receiver<Event>,
) -> Response {
    let mut state = Text::new(model, id, time);
    let mut text = String::new();
    let mut current = Some(first);
    if stream {
        let events = async_stream::stream! {
            yield state.event("created",json!({"response":state.response}));
            yield state.event("in_progress",json!({"response":state.response}));
            yield state.event("output_item.added",json!({"item":state.item}));
            yield state.event("content_part.added",json!({"part":state.part}));
            while let Some(event)=current{
                match event{
                    Event::Token(_,piece)=>{
                        if !piece.is_empty(){
                            text.push_str(&piece);
                            yield state.event("output_text.delta",json!({"delta":piece,"logprobs":[]}));
                        }
                    }
                    Event::End(stats)=>{
                        if let Some(tail)=stats["tail"].as_str().filter(|s|!s.is_empty()){
                            yield state.event("output_text.delta",json!({"delta":tail,"logprobs":[]}));
                        }
                        state.finish(text,stats);
                        yield state.event("output_text.done",json!({"text":state.part["text"],"logprobs":[]}));
                        yield state.event("content_part.done",json!({"part":state.part}));
                        yield state.event("output_item.done",json!({"item":state.item}));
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
                state.finish(text, stats);
                return Json(state.response).into_response();
            }
            Event::Error(e) => return crate::http::error(500, &e),
        }
        current = rx.recv().await;
    }
    crate::http::error(500, "Incomplete generation")
}
