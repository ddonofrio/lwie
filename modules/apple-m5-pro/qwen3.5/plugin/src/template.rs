//! The Qwen3.5 chat template stored in OmniCoder's GGUF
//! (`tokenizer.chat_template`), rendered for complete conversations:
//! system instructions, tool declarations, user turns, assistant turns with
//! reasoning and tool calls, and tool results.
//!
//! The renderer returns the prompt as parts. Template text is tokenized with
//! special parsing. Text taken from the request (roles, message contents, tool
//! JSON, tool names and arguments) is tokenized without it, as llama.cpp does.
use serde_json::Value;

/// A piece of the rendered prompt: the template's own text, or text from the
/// request (`input`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub text: String,
    pub input: bool,
}

struct Parts(Vec<Part>);

/// A rendered prompt and how much of it later prompts are likely to repeat.
#[derive(Debug)]
pub struct Prompt {
    pub parts: Vec<Part>,
    /// Numbers of leading parts, most useful first: through the last user
    /// query, after which a new query drops the reasoning, and through the
    /// system block, which other conversations share.
    pub stable: Vec<usize>,
}

impl Parts {
    fn push(&mut self, text: &str, input: bool) {
        if text.is_empty() {
            return;
        }
        match self.0.last_mut() {
            Some(last) if last.input == input => last.text.push_str(text),
            _ => self.0.push(Part {
                text: text.to_owned(),
                input,
            }),
        }
    }
    /// Leading parts that no later push extends: template text may still grow.
    fn complete(&self) -> usize {
        self.0.len() - usize::from(self.0.last().is_some_and(|p| !p.input))
    }
    fn template(&mut self, text: &str) {
        self.push(text, false);
    }
    fn input(&mut self, text: &str) {
        self.push(text, true);
    }
}

pub const TOOL_INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Python's `str.isspace`, which the template's `trim` strips.
fn python_space(c: char) -> bool {
    matches!(c as u32, 0x09..=0x0d | 0x1c..=0x20 | 0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028 | 0x2029
        | 0x202f | 0x205f | 0x3000)
}

pub fn trim(text: &str) -> &str {
    text.trim_matches(python_space)
}

/// The template's `tojson`: one line, `", "` and `": "` separators, keys in
/// request order, non-ASCII characters as they are.
pub fn to_json(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(items) => {
            out.push('{');
            for (i, (key, item)) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(&Value::String(key.clone()), out);
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

/// llama.cpp hands the template each tool as `{"type": "function",
/// "function": {"name", "description", "parameters"}}`, whatever else the
/// request's tool held.
pub fn canonical_tool(tool: &Value) -> Result<Value, String> {
    let function = &tool["function"];
    let name = function["name"]
        .as_str()
        .filter(|n| !n.is_empty())
        .ok_or("Give each tool a function name")?;
    let description = function["description"].as_str().unwrap_or("");
    let parameters = match &function["parameters"] {
        Value::Null => serde_json::json!({"type":"object","properties":{}}),
        p => p.clone(),
    };
    Ok(serde_json::json!({"type":"function","function":{
        "name":name,"description":description,"parameters":parameters}}))
}

/// A tool argument as the template prints it: objects and arrays as JSON,
/// strings as they are, other values as Python's `str` spells them.
fn argument(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Object(_) | Value::Array(_) => to_json(value),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        Value::Number(n) => n.to_string(),
    }
}

fn text(message: &Value) -> Result<&str, String> {
    match &message["content"] {
        Value::String(s) => Ok(s),
        Value::Null => Ok(""),
        _ => Err("Use text message content".into()),
    }
}

fn role(message: &Value) -> &str {
    message["role"].as_str().unwrap_or("")
}

/// Render a chat request: `messages`, optional `tools`, the profile's
/// `template` and `generation.enable_thinking`.
pub fn render(req: &Value) -> Result<Prompt, String> {
    let messages = req["messages"]
        .as_array()
        .filter(|m| !m.is_empty())
        .ok_or("Supply messages, a prompt or token IDs")?;
    let leading = messages
        .iter()
        .take_while(|m| matches!(role(m), "system" | "developer"))
        .count();
    match req["template"].as_str() {
        Some("qwen35") if leading <= 1 => (),
        Some("qwen35") => return Err("Combine the system instructions into one message".into()),
        Some("qwen35-merged-system") => (),
        _ => return Err("Select a supported Qwen3.5 chat template".into()),
    }
    let system = if leading == 0 {
        None
    } else {
        let mut joined = Vec::new();
        for m in &messages[..leading] {
            joined.push(trim(text(m)?));
        }
        Some(joined.join("\n"))
    };
    let tools = match &req["tools"] {
        Value::Null => Vec::new(),
        Value::Array(tools) => tools.iter().map(canonical_tool).collect::<Result<_, _>>()?,
        _ => return Err("Pass tools as a list".into()),
    };
    let thinking = req["generation"]["enable_thinking"] != false;

    let mut out = Parts(Vec::new());
    if !tools.is_empty() {
        out.template(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>",
        );
        for tool in &tools {
            out.template("\n");
            out.input(&to_json(tool));
        }
        out.template("\n</tools>");
        out.template(TOOL_INSTRUCTIONS);
        if let Some(s) = system.as_deref().map(trim).filter(|s| !s.is_empty()) {
            out.template("\n\n");
            out.input(s);
        }
        out.template("<|im_end|>\n");
    } else if let Some(s) = &system {
        out.template("<|im_start|>system\n");
        out.input(trim(s));
        out.template("<|im_end|>\n");
    }

    let system_end = out.complete();

    // The last user message that is a query rather than wrapped tool output.
    let mut last_query = None;
    for (i, m) in messages.iter().enumerate().rev() {
        if role(m) == "user" {
            let content = trim(text(m)?);
            if !(content.starts_with("<tool_response>") && content.ends_with("</tool_response>")) {
                last_query = Some(i);
                break;
            }
        }
    }
    let last_query = last_query.ok_or("No user query found in messages.")?;
    let mut query_end = 0;

    for (i, message) in messages.iter().enumerate().skip(leading) {
        let content = trim(text(message)?);
        match role(message) {
            "system" | "developer" => return Err("System message must be at the beginning.".into()),
            "user" => {
                out.template("<|im_start|>");
                out.input("user");
                out.template("\n");
                out.input(content);
                if i == last_query {
                    query_end = out.complete();
                }
                out.template("<|im_end|>\n");
            }
            "assistant" => {
                let mut content = content;
                let mut reasoning = "";
                if let Some(r) = message["reasoning_content"].as_str() {
                    reasoning = r;
                } else if content.contains("</think>") {
                    let (thought, _) = content.split_once("</think>").unwrap();
                    reasoning = thought
                        .trim_end_matches('\n')
                        .rsplit("<think>")
                        .next()
                        .unwrap()
                        .trim_start_matches('\n');
                    content = content
                        .rsplit("</think>")
                        .next()
                        .unwrap()
                        .trim_start_matches('\n');
                }
                let reasoning = trim(reasoning);
                out.template("<|im_start|>");
                out.input("assistant");
                if i > last_query {
                    out.template("\n<think>\n");
                    out.input(reasoning);
                    out.template("\n</think>\n\n");
                } else {
                    out.template("\n");
                }
                out.input(content);
                match &message["tool_calls"] {
                    Value::Null => (),
                    Value::Array(calls) => {
                        for (n, call) in calls.iter().enumerate() {
                            let call = if call.get("function").is_some() {
                                &call["function"]
                            } else {
                                call
                            };
                            let name = call["name"]
                                .as_str()
                                .ok_or("Name the function of each tool call")?;
                            out.template(match (n, trim(content).is_empty()) {
                                (0, true) => "<tool_call>\n<function=",
                                (0, false) => "\n\n<tool_call>\n<function=",
                                _ => "\n<tool_call>\n<function=",
                            });
                            out.input(name);
                            out.template(">\n");
                            match &call["arguments"] {
                                Value::Null => (),
                                Value::Object(arguments) => {
                                    for (key, value) in arguments {
                                        out.template("<parameter=");
                                        out.input(key);
                                        out.template(">\n");
                                        out.input(&argument(value));
                                        out.template("\n</parameter>\n");
                                    }
                                }
                                _ => return Err("Pass tool call arguments as a JSON object".into()),
                            }
                            out.template("</function>\n</tool_call>");
                        }
                    }
                    _ => return Err("Pass tool_calls as a list".into()),
                }
                out.template("<|im_end|>\n");
            }
            "tool" => {
                if i > 0 && role(&messages[i - 1]) != "tool" {
                    out.template("<|im_start|>user");
                }
                out.template("\n<tool_response>\n");
                out.input(content);
                out.template("\n</tool_response>");
                if messages.get(i + 1).is_none_or(|next| role(next) != "tool") {
                    out.template("<|im_end|>\n");
                }
            }
            _ => return Err("Unexpected message role.".into()),
        }
    }
    out.template("<|im_start|>assistant\n");
    out.template(if thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    Ok(Prompt {
        parts: out.0,
        stable: vec![query_end, system_end],
    })
}

#[cfg(test)]
mod tests;
