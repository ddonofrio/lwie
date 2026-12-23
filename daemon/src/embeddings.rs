//! OpenAI-compatible embeddings from the resident model.
use crate::{
    http::{error, permit, unauthorized, unavailable},
    Access, App, Result,
};
use axum::{
    body::to_bytes,
    extract::{Request, State},
    http::header::CONTENT_TYPE,
    response::{IntoResponse, Response},
};
use serde::Serialize;
use serde_json::{json, Value};

/// Inputs accepted in one request, the OpenAI limit.
const MAX_INPUTS: usize = 2048;

#[derive(Serialize)]
#[serde(untagged)]
enum Encoded {
    Float(Vec<f32>),
    Base64(String),
}
#[derive(Serialize)]
struct Item {
    object: &'static str,
    index: usize,
    embedding: Encoded,
}
#[derive(Serialize)]
struct Usage {
    prompt_tokens: u64,
    total_tokens: u64,
}
#[derive(Serialize)]
struct List {
    object: &'static str,
    data: Vec<Item>,
    model: String,
    usage: Usage,
}

/// Standard base64 with padding.
pub(crate) fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, &b)| n | u32::from(b) << (16 - 8 * i));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(TABLE[(n >> (18 - 6 * i)) as usize & 63] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// The module request for `input`: texts under `input`, or token inputs
/// concatenated with their sizes under `lengths`. Returns the input count.
pub(crate) fn translate(input: &Value) -> Result<(Value, Vec<u32>, usize)> {
    let shape = "Pass input as text, a list of texts, token IDs or a list of token ID lists";
    let token = |v: &Value| -> Result<u32> {
        v.as_u64()
            .and_then(|n| n.try_into().ok())
            .ok_or_else(|| shape.to_owned())
    };
    let text = |v: &Value| -> Result<Value> {
        match v.as_str() {
            Some("") => Err("Supply nonempty input".into()),
            Some(_) => Ok(v.clone()),
            None => Err(shape.into()),
        }
    };
    let list = match input {
        Value::String(_) => return Ok((json!({"input":[text(input)?]}), Vec::new(), 1)),
        Value::Array(list) if !list.is_empty() => list,
        Value::Array(_) => return Err("Supply nonempty input".into()),
        _ => return Err(shape.into()),
    };
    if list[0].is_number() {
        let ids = list.iter().map(token).collect::<Result<Vec<_>>>()?;
        return Ok((json!({"lengths":[ids.len()]}), ids, 1));
    }
    if list.len() > MAX_INPUTS {
        return Err(format!("Send at most {MAX_INPUTS} inputs in a request"));
    }
    if list[0].is_string() {
        let texts = list.iter().map(text).collect::<Result<Vec<_>>>()?;
        return Ok((json!({"input":texts}), Vec::new(), list.len()));
    }
    let (mut ids, mut lengths) = (Vec::new(), Vec::new());
    for entry in list {
        let entry = entry.as_array().filter(|e| !e.is_empty()).ok_or(shape)?;
        for id in entry {
            ids.push(token(id)?);
        }
        lengths.push(entry.len());
    }
    Ok((json!({"lengths":lengths}), ids, list.len()))
}

pub async fn create(State(app): State<App>, req: Request) -> Response {
    if !permit(&app, req.headers(), Access::Inference) {
        return unauthorized();
    }
    if app.embeddings.is_none() {
        return error(
            404,
            "Enable embeddings in config.json and restart the daemon",
        );
    }
    let Ok(data) = to_bytes(req.into_body(), 8 << 20).await else {
        return error(413, "Request exceeds 8 MiB");
    };
    let Ok(body) = serde_json::from_slice::<Value>(&data) else {
        return error(400, "Supply a JSON request");
    };
    let Some(model) = body["model"].as_str().map(str::to_owned) else {
        return error(400, "Supply a model ID");
    };
    let capability = {
        let state = app.shared.state.read().unwrap();
        match state.model.as_ref().filter(|m| m["profile"] == *model) {
            Some(config) => config["embeddings"].clone(),
            None => return unavailable(),
        }
    };
    if capability.is_null() {
        return error(400, lwie::EMBEDDINGS_UNSUPPORTED);
    }
    let base64_output = match &body["encoding_format"] {
        Value::Null => false,
        Value::String(s) if s == "float" => false,
        Value::String(s) if s == "base64" => true,
        _ => return error(400, "Use encoding_format float or base64"),
    };
    if !body["dimensions"].is_null() && body["dimensions"] != capability["dimensions"] {
        return error(
            400,
            &format!(
                "This model returns {} dimensions. Omit dimensions or send that value",
                capability["dimensions"]
            ),
        );
    }
    let (request, ids, count) = match translate(&body["input"]) {
        Ok(v) => v,
        Err(e) => return error(400, &e),
    };
    let rx = match app.embed(model.clone(), request, ids) {
        Ok(rx) => rx,
        Err(e) => return error(429, &e),
    };
    let (vectors, stats) = match rx.await {
        Ok(Ok(v)) => v,
        Ok(Err(e)) if e.starts_with(lwie::CONTEXT_EXCEEDED) => return error(400, &e),
        Ok(Err(e)) => return error(500, &e),
        Err(_) => return error(500, "Embedding stopped"),
    };
    if vectors.len() != count {
        return error(500, "The module returned an incomplete result");
    }
    let tokens = stats["prompt_tokens"].as_u64().unwrap_or_default();
    let data = vectors
        .into_iter()
        .enumerate()
        .map(|(index, values)| Item {
            object: "embedding",
            index,
            embedding: if base64_output {
                let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                Encoded::Base64(base64(&bytes))
            } else {
                Encoded::Float(values)
            },
        })
        .collect();
    let list = List {
        object: "list",
        data,
        model,
        usage: Usage {
            prompt_tokens: tokens,
            total_tokens: tokens,
        },
    };
    match serde_json::to_vec(&list) {
        Ok(bytes) => ([(CONTENT_TYPE, "application/json")], bytes).into_response(),
        Err(_) => error(500, "Could not encode the embeddings"),
    }
}
