//! Hands the tokens of a reply to the host, one at a time in the order generated,
//! whatever the number that a pass of the engine produced.

use compute::tokenizer::{self, Tokenizer, THINK_END, TOOL_CALL, TOOL_CALL_END};
use lwie_grammar::calls::Schema;
use lwie_module_api::{Fault, Result};
use serde_json::{json, Value};

/// The text that a client sees for a token. The reasoning and call markers keep their
/// spelling. Every other control token, and an unused ID, has none.
fn shown(tokenizer: &Tokenizer, id: u32) -> &[u8] {
    let marker = matches!(
        id,
        TOOL_CALL
            | TOOL_CALL_END
            | tokenizer::TOOL_RESPONSE
            | tokenizer::TOOL_RESPONSE_END
            | tokenizer::THINK
            | THINK_END
    );
    if marker || id < tokenizer::END_OF_TEXT {
        tokenizer.bytes(id).unwrap_or_default()
    } else {
        &[]
    }
}

/// The function calls of a reply whose request declares tools.
struct Calls {
    schema: Schema,
    /// A grammar wrote every call.
    held: bool,
    /// Generation is inside the reasoning.
    thinking: bool,
    /// A call ended the reasoning, so a later `</think>` has nothing to close.
    closed: bool,
    /// The text of the call being written, from its `<tool_call>`.
    open: Option<Vec<u8>>,
    complete: Vec<Value>,
}

impl Calls {
    /// The bytes to deliver with token `id`, whose own text is `text`.
    fn token(&mut self, id: u32, text: &[u8]) -> Vec<u8> {
        if let Some(open) = &mut self.open {
            open.extend(text);
            if id != TOOL_CALL_END {
                return Vec::new();
            }
            let whole = self.open.take().unwrap_or_default();
            let inner = String::from_utf8_lossy(&whole);
            let inner = inner
                .strip_prefix("<tool_call>")
                .and_then(|inner| inner.strip_suffix("</tool_call>"));
            let call = inner.and_then(|inner| match self.held {
                true => self.schema.held(inner).map(|(call, _)| call),
                false => self.schema.call(inner),
            });
            return match call {
                Some(call) => {
                    self.complete.push(call);
                    Vec::new()
                }
                // A broken call goes to the client as the text it is.
                None => whole,
            };
        }
        match id {
            TOOL_CALL => {
                self.open = Some(text.to_vec());
                // The model can call from inside its reasoning. The client then gets the
                // end of the reasoning, so that it can tell it from an answer.
                if std::mem::take(&mut self.thinking) {
                    self.closed = true;
                    return b"</think>".to_vec();
                }
                Vec::new()
            }
            THINK_END => {
                self.thinking = false;
                if std::mem::take(&mut self.closed) {
                    return Vec::new();
                }
                text.to_vec()
            }
            _ => text.to_vec(),
        }
    }
}

pub struct Delivery<'a> {
    tokenizer: &'a Tokenizer,
    sink: &'a mut dyn FnMut(u32, &[u8]) -> bool,
    calls: Option<Calls>,
    budget: usize,
    count: usize,
    reason: Option<&'static str>,
}

impl<'a> Delivery<'a> {
    /// `budget` is the largest number of tokens. `sink` returns false to cancel.
    /// `schema` holds the tools of a request that has them, and `thinking` tells whether
    /// the prompt left the reasoning open. `held` says that a grammar holds the calls.
    pub fn new(
        tokenizer: &'a Tokenizer,
        budget: usize,
        schema: Option<Schema>,
        held: bool,
        thinking: bool,
        sink: &'a mut dyn FnMut(u32, &[u8]) -> bool,
    ) -> Self {
        let calls = schema.map(|schema| Calls {
            schema,
            held,
            thinking,
            closed: false,
            open: None,
            complete: Vec::new(),
        });
        Self {
            tokenizer,
            sink,
            calls,
            budget,
            count: 0,
            reason: None,
        }
    }

    /// Delivers a token and tells whether the reply goes on. After the last one it takes
    /// no more, so an engine may stop in the middle of a pass.
    pub fn token(&mut self, id: u32) -> bool {
        if self.reason.is_some() {
            return false;
        }
        self.count += 1;
        let stop = tokenizer::ends_reply(id);
        let text = shown(self.tokenizer, id);
        let taken = match &mut self.calls {
            Some(calls) if !stop => (self.sink)(id, &calls.token(id, text)),
            _ => (self.sink)(id, text),
        };
        self.reason = match (taken, stop) {
            (false, _) => Some("cancelled"),
            (true, true) => Some("stop"),
            _ if self.count >= self.budget => Some("length"),
            _ => None,
        };
        self.reason.is_none()
    }

    /// The fields of the result that describe the reply.
    pub fn finish(self) -> Result<Value> {
        let reason = self
            .reason
            .ok_or_else(|| Fault::internal("The engine stopped before the reply ended"))?;
        let mut result = json!({"completion_tokens":self.count,"finish_reason":reason});
        if let Some(calls) = self.calls {
            result["tool_calls"] = json!(calls.complete);
            // What a call that never ended withheld from the client.
            result["unparsed_text"] =
                json!(String::from_utf8_lossy(&calls.open.unwrap_or_default()));
        }
        Ok(result)
    }
}
