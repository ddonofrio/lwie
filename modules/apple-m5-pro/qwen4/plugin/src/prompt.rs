//! Renders a conversation as Splash gives it to this model. The rules, their sources and
//! the reference prompts are in `../../prompt.md`. What that note does not cover is
//! refused.
//!
//! A prompt is a sequence of control tokens and text. Text of the template and of the
//! request join into one run, which the tokenizer reads whole. A control token that a
//! message spells stays text.

use compute::tokenizer::{
    ends_reply, Tokenizer, IM_END, IM_START, THINK, THINK_END, TOOL_CALL, TOOL_CALL_END,
};
use serde_json::{json, Map, Value};

const TOOLS: &str = "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const FORMAT: &str = "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n";
const EXAMPLE: &str = "\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n";

/// Everything here refuses a request, so its text is enough. `serve::run` adds the kind.
type Result<T> = std::result::Result<T, String>;

/// How much the model is asked to reason. The word goes into the first turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    High,
    XHigh,
}

impl Effort {
    /// `enable_thinking: false` of the generation settings turns reasoning off. Otherwise
    /// the request's `reasoning_effort` decides, and without one it is high.
    pub fn read(request: &Value) -> Result<Self> {
        let named = match &request["reasoning_effort"] {
            Value::Null => Self::High,
            Value::String(name) => match name.as_str() {
                "high" | "medium" => Self::High,
                "xhigh" | "max" => Self::XHigh,
                "low" | "minimal" => Self::Low,
                "none" | "off" => Self::Off,
                _ => return Err(format!("Unknown reasoning_effort {name}. Use none, off, minimal, low, medium, high, xhigh or max")),
            },
            _ => return Err("Pass reasoning_effort as text".into()),
        };
        let off = request["generation"]["enable_thinking"] == false;
        Ok(if off { Self::Off } else { named })
    }

    fn word(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Piece {
    Text(String),
    Control(u32),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Prompt {
    pieces: Vec<Piece>,
    /// Pieces up to the end of the last user query and of the system instructions.
    /// Later prompts of the conversation probably repeat them.
    stable: Vec<usize>,
}

/// Python's `str.isspace`, which the template's `trim` strips.
fn python_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn trim(text: &str) -> &str {
    text.trim_matches(python_space)
}

/// How many tokens of `text`, a prompt of `prompt` tokens with its reply, the next prompt can
/// repeat, without the one that ended the reply. The template trims the reply, so the prompt has no token that
/// holds a part of the white space at its end.
pub fn repeated(tokenizer: &Tokenizer, text: &[u32], prompt: usize) -> usize {
    let mut count = text.len();
    if text.last().is_some_and(|&id| ends_reply(id)) {
        count -= 1;
    }
    while count > prompt {
        // The white space ends at a control token, and at a part of a character.
        let bytes = tokenizer.text(text[count - 1]).unwrap_or_default();
        let Ok(own) = std::str::from_utf8(bytes) else {
            break;
        };
        if !own.ends_with(python_space) {
            break;
        }
        count -= 1;
        if !trim(own).is_empty() {
            break;
        }
    }
    count
}

/// A number as Python's `json` writes it.
fn number(value: &serde_json::Number, out: &mut String) {
    let Some(float) = value.as_f64().filter(|_| value.is_f64()) else {
        return out.push_str(&value.to_string());
    };
    let shortest = format!("{float:e}");
    let (digits, exponent) = shortest.split_once('e').expect("exponent form");
    let exponent: i32 = exponent.parse().expect("exponent form");
    if (-4..16).contains(&exponent) {
        out.push_str(&format!("{float:?}"));
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        out.push_str(&format!("{digits}e{sign}{:02}", exponent.abs()));
    }
}

/// One line of JSON with `, ` and `: `, the caller's key order and characters as they are.
fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Number(value) => number(value, out),
        Value::Array(items) => {
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                out.push_str(if at > 0 { ", " } else { "" });
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(items) => {
            out.push('{');
            for (at, (key, item)) in items.iter().enumerate() {
                out.push_str(if at > 0 { ", " } else { "" });
                write_json(&json!(key), out);
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
        // serde_json escapes the same characters as Python, in the same way. The null
        // character was replaced in the request before.
        Value::String(text) => out.push_str(&json!(text.replace('\0', "\u{fffd}")).to_string()),
        _ => out.push_str(&value.to_string()),
    }
}

/// The text of a message. Text parts join with nothing between them.
fn content(message: &Value) -> Result<String> {
    let mut text = String::new();
    match &message["content"] {
        Value::String(whole) => text.push_str(whole),
        Value::Null if message["role"] == "assistant" => (),
        Value::Array(parts) => {
            for part in parts {
                match (part["type"].as_str(), part["text"].as_str()) {
                    (Some("text"), Some(part)) => text.push_str(part),
                    (Some("text"), None) => return Err("Supply the text of each text part".into()),
                    (kind, _) => {
                        return Err(format!(
                            "This version of the Qwen4 module reads text only. Remove the content part of type {}",
                            kind.unwrap_or("unknown")
                        ))
                    }
                }
            }
        }
        _ => return Err("Supply text for each message".into()),
    }
    Ok(text)
}

/// A call of an earlier turn, with its arguments when they are an object.
struct Call<'a> {
    id: &'a Value,
    name: &'a str,
    arguments: std::result::Result<Map<String, Value>, &'a Value>,
}

fn calls(message: &Value) -> Result<Vec<Call<'_>>> {
    let list = match &message["tool_calls"] {
        Value::Null => return Ok(Vec::new()),
        Value::Array(list) => list,
        _ => return Err("Pass tool_calls as a list".into()),
    };
    list.iter()
        .map(|call| {
            let function = &call["function"];
            let name = function["name"].as_str().filter(|name| !name.is_empty());
            let arguments = match &function["arguments"] {
                Value::Null => Ok(Map::new()),
                Value::Object(arguments) => Ok(arguments.clone()),
                other => other
                    .as_str()
                    .and_then(|text| serde_json::from_str(text).ok())
                    .ok_or(other),
            };
            Ok(Call {
                id: &call["id"],
                name: name.ok_or("Name the function of each tool call")?,
                arguments,
            })
        })
        .collect()
}

/// The reasoning and the answer of an earlier assistant turn. LWIE's own replies carry
/// both in the content with `</think>` between them, so a client that sends one back
/// without a reasoning field gets the prompt that the model wrote.
fn reasoning(message: &Value, content: String) -> Result<(String, String)> {
    for key in ["reasoning_content", "reasoning"] {
        match &message[key] {
            Value::Null => (),
            Value::String(reasoning) => return Ok((reasoning.clone(), content)),
            _ => return Err(format!("Pass {key} as text")),
        }
    }
    Ok(match content.split_once("</think>") {
        Some((before, after)) => {
            let before = trim(before);
            let before = before.strip_prefix("<think>").unwrap_or(before);
            (before.to_owned(), after.to_owned())
        }
        None => (String::new(), content),
    })
}

impl Prompt {
    fn push(&mut self, text: &str) {
        // Splash replaces the null character everywhere in a request.
        let text = text.replace('\0', "\u{fffd}");
        match self.pieces.last_mut() {
            Some(Piece::Text(last)) => last.push_str(&text),
            _ if text.is_empty() => (),
            _ => self.pieces.push(Piece::Text(text)),
        }
    }

    fn control(&mut self, id: u32) {
        self.pieces.push(Piece::Control(id));
    }

    fn open(&mut self, role: &str) {
        self.control(IM_START);
        self.push(role);
        self.push("\n");
    }

    fn close(&mut self) {
        self.control(IM_END);
        self.push("\n");
    }

    /// Pieces up to the control token that ended the last turn. The line break after it
    /// joins no text.
    fn closed(&self) -> usize {
        self.pieces.len() - 1
    }

    fn turn(&mut self, role: &str, text: &str) {
        self.open(role);
        self.push(text);
        self.close();
    }

    fn assistant(&mut self, reasoning: &str, content: &str, calls: &[(&str, Map<String, Value>)]) {
        self.open("assistant");
        self.control(THINK);
        self.push(trim(reasoning));
        self.control(THINK_END);
        self.push(trim(content));
        for (name, arguments) in calls {
            self.control(TOOL_CALL);
            self.push(&format!("\n<function={name}>\n"));
            for (key, value) in arguments {
                self.push(&format!("<parameter={key}>\n"));
                match value {
                    Value::String(text) => self.push(text),
                    other => {
                        let mut text = String::new();
                        write_json(other, &mut text);
                        self.push(&text);
                    }
                }
                self.push("\n</parameter>\n");
            }
            self.push("</function>\n");
            self.control(TOOL_CALL_END);
        }
        self.close();
    }

    fn tools(&mut self, tools: &[Value]) -> Result<()> {
        self.push(TOOLS);
        for tool in tools {
            let name = tool["function"]["name"].as_str();
            if name.is_none_or(str::is_empty) {
                return Err("Give each tool a function name".into());
            }
            let mut line = String::from("\n");
            match &tool["type"] {
                Value::Null => {
                    let mut typed = Map::from_iter([("type".to_owned(), json!("function"))]);
                    let rest = tool.as_object().expect("a tool with a function");
                    typed.extend(
                        rest.iter()
                            .filter(|(key, _)| *key != "type")
                            .map(|(key, value)| (key.clone(), value.clone())),
                    );
                    write_json(&typed.into(), &mut line);
                }
                kind if kind == "function" => write_json(tool, &mut line),
                _ => return Err("Declare each tool with type function".into()),
            }
            self.push(&line);
        }
        self.push(FORMAT);
        self.control(TOOL_CALL);
        self.push(EXAMPLE);
        self.control(TOOL_CALL_END);
        Ok(())
    }

    /// Renders `messages` with `tools`, `reasoning_effort`, `preserve_thinking` and the
    /// generation setting `enable_thinking`.
    pub fn render(request: &Value) -> Result<Self> {
        let messages = request["messages"]
            .as_array()
            .filter(|messages| !messages.is_empty())
            .ok_or("Supply messages, a prompt or token IDs")?;
        let effort = Effort::read(request)?;
        let preserve = match &request["preserve_thinking"] {
            Value::Null => true,
            Value::Bool(preserve) => *preserve,
            _ => return Err("Use true or false for preserve_thinking".into()),
        };
        let role = |message: &Value| message["role"].as_str().map(str::to_owned);
        let mut prompt = Self::default();

        prompt.open("system");
        prompt.push(&format!("Reasoning effort is set to {}.", effort.word()));
        match &request["tools"] {
            Value::Null => (),
            Value::Array(tools) if tools.is_empty() => (),
            Value::Array(tools) => prompt.tools(tools)?,
            _ => return Err("Pass tools as a list".into()),
        }
        prompt.close();

        let instructs =
            |message: &&Value| matches!(role(message).as_deref(), Some("system" | "developer"));
        let leading = messages
            .iter()
            .take_while(instructs)
            .map(content)
            .collect::<Result<Vec<_>>>()?;
        if !leading.is_empty() {
            prompt.turn("system", &leading.join("\n\n"));
        }
        let instructions = prompt.closed();

        let last_user = messages
            .iter()
            .rposition(|message| message["role"] == "user");
        let mut at = leading.len();
        // The IDs of the calls that the next results answer.
        let mut asked: Vec<&Value> = Vec::new();
        while let Some(message) = messages.get(at) {
            let text = content(message)?;
            match role(message).as_deref() {
                Some("system" | "developer") => prompt.turn("system", &text),
                Some("user") => {
                    prompt.turn("user", &text);
                    if last_user == Some(at) {
                        prompt.stable.push(prompt.closed());
                    }
                }
                Some("assistant") => {
                    let (thought, text) = reasoning(message, text)?;
                    let kept = preserve || last_user.is_none_or(|last| at > last);
                    let thought = if kept { &thought[..] } else { "" };
                    let (mut complete, mut broken) = (Vec::new(), Vec::new());
                    asked.clear();
                    for call in calls(message)? {
                        match call.arguments {
                            Ok(arguments) => {
                                asked.push(call.id);
                                complete.push((call.name, arguments));
                            }
                            Err(arguments) => {
                                broken.push(json!({"name":call.name,"arguments":arguments}))
                            }
                        }
                    }
                    // A message that held nothing but broken calls leaves no turn of its own.
                    if broken.is_empty()
                        || !complete.is_empty()
                        || !(trim(&text).is_empty() && trim(thought).is_empty())
                    {
                        prompt.assistant(thought, &text, &complete);
                    }
                    for call in &broken {
                        let mut text = String::from("Incomplete tool call:\n");
                        write_json(call, &mut text);
                        prompt.assistant("", &text, &[]);
                    }
                }
                Some("tool") => {
                    let count = messages[at..]
                        .iter()
                        .take_while(|message| message["role"] == "tool")
                        .count();
                    let results = &messages[at..at + count];
                    let place = |result: &Value| {
                        let id = &result["tool_call_id"];
                        asked.iter().position(|asked| !id.is_null() && *asked == id)
                    };
                    let mut results: Vec<_> = results
                        .iter()
                        .map(|result| (place(result), result))
                        .collect();
                    if results.iter().all(|(place, _)| place.is_some()) {
                        results.sort_by_key(|&(place, _)| place);
                    }
                    for (_, result) in results {
                        prompt.turn("tool", &format!("{}\n", content(result)?));
                    }
                    at += count;
                    continue;
                }
                _ => return Err("Use the roles system, developer, user, assistant and tool".into()),
            }
            at += 1;
        }

        prompt.open("assistant");
        prompt.control(THINK);
        if effort == Effort::Off {
            prompt.control(THINK_END);
        }
        prompt.stable.push(instructions);
        Ok(prompt)
    }

    /// The prompt as text, with the control tokens spelled out.
    pub fn text(&self) -> String {
        let spelled = |id| {
            let named = compute::tokenizer::CONTROLS
                .iter()
                .find(|(control, _)| *control == id);
            named.expect("a control token of the template").1
        };
        self.pieces
            .iter()
            .map(|piece| match piece {
                Piece::Text(text) => text,
                Piece::Control(id) => spelled(*id),
            })
            .collect()
    }

    /// The tokens, and the positions after which other prompts can differ, the last user
    /// query first.
    pub fn encode(&self, tokenizer: &Tokenizer) -> (Vec<u32>, Vec<usize>) {
        let mut ids = Vec::new();
        let mut stable = vec![0; self.stable.len()];
        for (index, piece) in self.pieces.iter().enumerate() {
            match piece {
                Piece::Text(text) => tokenizer.encode(text, &mut ids),
                Piece::Control(id) => ids.push(*id),
            }
            for (position, &end) in stable.iter_mut().zip(&self.stable) {
                if index + 1 == end {
                    *position = ids.len();
                }
            }
        }
        (ids, stable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_written_as_python_writes_them() {
        let found = |text: &str| {
            let mut out = String::new();
            write_json(&serde_json::from_str(text).unwrap(), &mut out);
            out
        };
        // Answers of json.dumps(json.loads(text)) in Python 3.13.
        for (text, expected) in [
            ("1.0", "1.0"),
            ("1e5", "100000.0"),
            ("1e15", "1000000000000000.0"),
            ("1e16", "1e+16"),
            ("1.5e300", "1.5e+300"),
            ("0.0001", "0.0001"),
            ("0.00001", "1e-05"),
            ("-2.5e-7", "-2.5e-07"),
            ("-0.0", "-0.0"),
            ("0.1", "0.1"),
            ("18446744073709551615", "18446744073709551615"),
            ("-3", "-3"),
        ] {
            assert_eq!(found(text), expected);
        }
        assert_eq!(
            found(r#"{"b":"\u0001\n\t\"\\\u007fé","a":[true,null,{}]}"#),
            "{\"b\": \"\\u0001\\n\\t\\\"\\\\\u{7f}é\", \"a\": [true, null, {}]}"
        );
    }

    fn render(request: Value) -> Result<String> {
        Prompt::render(&request).map(|prompt| prompt.text())
    }

    #[test]
    fn a_reply_that_comes_back_whole_is_split_at_its_reasoning() {
        let ask = json!({"role":"user","content":"Hi."});
        let sent = |reply: Value| render(json!({"messages":[ask, reply, ask]})).unwrap();
        let apart = sent(json!({"role":"assistant","reasoning_content":"Why.","content":"Yes."}));
        for reply in [
            json!({"role":"assistant","content":"Why.</think>Yes."}),
            json!({"role":"assistant","content":"<think>\nWhy.\n</think>\n\nYes."}),
            json!({"role":"assistant","reasoning":"Why.","content":"Yes."}),
            json!({"role":"assistant","content":[{"type":"text","text":"Why.</think>"},{"type":"text","text":"Yes."}]}),
        ] {
            assert_eq!(sent(reply), apart);
        }
        let quoted =
            sent(json!({"role":"assistant","reasoning_content":"","content":"a</think>b"}));
        assert!(quoted.contains("<think></think>a</think>b<|im_end|>"));
    }

    #[test]
    fn effort_follows_the_request_and_the_thinking_setting() {
        let word = |request: Value| Effort::read(&request).map(Effort::word);
        assert_eq!(
            word(json!({"generation":{"enable_thinking":true}})),
            Ok("high")
        );
        assert_eq!(word(json!({"reasoning_effort":"max"})), Ok("xhigh"));
        assert_eq!(word(json!({"reasoning_effort":"minimal"})), Ok("low"));
        assert_eq!(
            word(json!({"reasoning_effort":"low","generation":{"enable_thinking":false}})),
            Ok("off")
        );
        assert!(word(json!({"reasoning_effort":"most"}))
            .unwrap_err()
            .contains("most"));
    }

    #[test]
    fn broken_calls_and_null_characters_follow_the_rules() {
        let call = |id: &str, arguments: Value| json!({"id":id,"function":{"name":"f","arguments":arguments}});
        let text = render(json!({"messages":[
            {"role":"user","content":"a\u{0}b"},
            {"role":"assistant","content":null,"tool_calls":[call("1", json!("[1]")), call("2", json!({"x":"\u{0}"}))]},
            {"role":"tool","tool_call_id":"2","content":"ok"}]}))
        .unwrap();
        assert!(text.contains("a\u{fffd}b"));
        assert!(text.contains("<think></think><tool_call>\n<function=f>\n<parameter=x>\n\u{fffd}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>assistant\n<think></think>Incomplete tool call:\n{\"name\": \"f\", \"arguments\": \"[1]\"}<|im_end|>\n<|im_start|>tool\nok\n<|im_end|>"));
        let alone = render(json!({"messages":[{"role":"user","content":"a"},
            {"role":"assistant","content":null,"tool_calls":[call("1", json!("{"))]}]}))
        .unwrap();
        assert_eq!(alone.matches("<|im_start|>assistant").count(), 2);
    }

    #[test]
    fn what_the_rules_do_not_cover_is_refused() {
        for (request, needle) in [
            (json!({"messages":[]}), "Supply messages"),
            (
                json!({"messages":[{"role":"critic","content":"a"}]}),
                "roles",
            ),
            (
                json!({"messages":[{"role":"user","content":null}]}),
                "Supply text",
            ),
            (
                json!({"messages":[{"role":"user","content":[{"type":"input_audio"}]}]}),
                "input_audio",
            ),
            (
                json!({"messages":[{"role":"user","content":"a"}],"tools":{}}),
                "list",
            ),
            (
                json!({"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function"}]}),
                "function name",
            ),
            (
                json!({"messages":[{"role":"user","content":"a"}],"tools":[{"type":"web","function":{"name":"f"}}]}),
                "type function",
            ),
            (
                json!({"messages":[{"role":"user","content":"a"}],"preserve_thinking":1}),
                "preserve_thinking",
            ),
        ] {
            let error = render(request).unwrap_err();
            assert!(error.contains(needle), "{error}");
        }
    }
}
