//! Delivery of generated tokens, shared by plain steps and multi-token passes.
use crate::tools::Calls;
use serde_json::{json, Value};

/// Applies the stopping rules, the tool-call parser and the output count to
/// each token in generation order.
pub struct Delivery<'a> {
    sink: &'a mut dyn FnMut(u32, &[u8]) -> bool,
    calls: Option<Calls>,
    max: usize,
    count: usize,
    reason: Option<&'static str>,
}

impl<'a> Delivery<'a> {
    /// `max` is the positive output budget. `sink` returns false to cancel.
    pub fn new(
        max: usize,
        calls: Option<Calls>,
        sink: &'a mut dyn FnMut(u32, &[u8]) -> bool,
    ) -> Self {
        Self {
            sink,
            calls,
            max,
            count: 0,
            reason: None,
        }
    }

    /// Deliver one token. `bytes` is `None` for an end-of-generation token.
    /// Returns whether generation continues.
    pub fn token(&mut self, id: u32, bytes: Option<&[u8]>) -> bool {
        if self.reason.is_some() {
            return false;
        }
        self.count += 1;
        let text = bytes.unwrap_or_default();
        let delivered = match &mut self.calls {
            Some(calls) => (self.sink)(id, &calls.push(text)),
            None => (self.sink)(id, text),
        };
        self.reason = if !delivered {
            Some("cancelled")
        } else if bytes.is_none() {
            Some("stop")
        } else if self.count == self.max {
            Some("length")
        } else {
            None
        };
        self.reason.is_none()
    }

    /// The output fields of the reply.
    pub fn finish(self) -> Value {
        let mut result = json!({"completion_tokens":self.count,
            "finish_reason":self.reason.unwrap_or("length")});
        if let Some(calls) = self.calls {
            let (tool_calls, text) = calls.finish();
            result["tool_calls"] = json!(tool_calls);
            result["unparsed_text"] = json!(String::from_utf8_lossy(&text));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Output = (Vec<(u32, Vec<u8>)>, Value);

    /// Deliver a script in passes of `width` tokens. A pass ends the
    /// generation at the token that `Delivery` refuses to continue after.
    fn run(
        script: &[Option<&str>],
        width: usize,
        max: usize,
        tools: bool,
        cancel: usize,
    ) -> Output {
        let tools = json!([{"type":"function","function":{"name":"f","parameters":{"properties":{"n":{"type":"integer"}}}}}])
            .as_array()
            .filter(|_| tools)
            .map_or(json!([]), |t| json!(t));
        let mut out = Vec::new();
        let mut sink = |id: u32, bytes: &[u8]| {
            out.push((id, bytes.to_vec()));
            out.len() != cancel
        };
        let mut delivery = Delivery::new(max, Calls::new(&tools, true, false), &mut sink);
        'passes: for (p, pass) in script.chunks(width).enumerate() {
            for (i, token) in pass.iter().enumerate() {
                if !delivery.token((p * width + i) as u32, token.map(str::as_bytes)) {
                    break 'passes;
                }
            }
        }
        let result = delivery.finish();
        (out, result)
    }

    const SCRIPT: [Option<&str>; 10] = [
        Some("why <tool_call>"),
        Some("</thi"),
        Some("nk>"),
        Some("Go. <tool"),
        Some("_call>\n<function=f>\n<parameter=n>\n"),
        Some("7"),
        Some("\n</parameter>\n</function>\n"),
        Some("</tool_call>"),
        None,
        Some("past the end"),
    ];

    #[test]
    fn every_pass_width_delivers_the_plain_bytes_and_reason() {
        for tools in [false, true] {
            for (max, cancel) in [(99, 0), (9, 0), (8, 0), (1, 0), (99, 3), (99, 9), (3, 3)] {
                let plain = run(&SCRIPT, 1, max, tools, cancel);
                for width in 2..=8 {
                    assert_eq!(run(&SCRIPT, width, max, tools, cancel), plain);
                }
            }
        }
    }

    #[test]
    fn reasons_and_tool_calls_follow_the_last_delivered_token() {
        let (out, stop) = run(&SCRIPT, 4, 99, true, 0);
        assert_eq!((out.len(), &stop["finish_reason"]), (9, &json!("stop")));
        assert_eq!(
            stop["tool_calls"],
            json!([{"name":"f","arguments":{"n":7}}])
        );
        let shown: Vec<u8> = out.into_iter().flat_map(|t| t.1).collect();
        assert_eq!(shown, b"why <tool_call></think>Go. ");
        let (out, length) = run(&SCRIPT, 4, 6, true, 0);
        assert_eq!((out.len(), &length["finish_reason"]), (6, &json!("length")));
        assert_eq!(length["tool_calls"], json!([]));
        let (out, cancelled) = run(&SCRIPT, 4, 99, true, 2);
        assert_eq!(
            (out.len(), &cancelled["finish_reason"]),
            (2, &json!("cancelled"))
        );
    }
}
