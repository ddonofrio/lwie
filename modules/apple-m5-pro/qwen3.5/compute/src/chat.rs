//! OmniCoder-9B's chat format: the chat template stored in its GGUF
//! (`tokenizer.chat_template`, Qwen3.5's), written out for the requests the
//! engine serves (an optional system message, one user message, tool
//! declarations and the thinking setting), and the tokenization of the
//! result with its special tokens, as llama.cpp b13368's server renders and
//! tokenizes it.
//!
//! What the template does for those requests:
//! - With tools, a system block declares them (each as JSON on its own line
//!   inside `<tools>`), gives the tool-call format and appends the system
//!   message, if any and not blank, after a blank line. Without tools, a
//!   system message becomes a plain system block.
//! - The user message follows in its block. Message texts are trimmed of
//!   Python whitespace.
//! - The assistant block opens with `<think>\n` (thinking on, the default)
//!   or with an empty thought `<think>\n\n</think>\n\n` (thinking off).
//!
//! Tokenization follows llama-server's `tokenize_chat_prompt`: the rendered
//! prompt is a sequence of parts, the template's own text and the request's
//! text (message contents, the user role's name, each tool's JSON), and each
//! part is tokenized alone. Both split at special-token spellings, longest
//! first; the template's parts at every special token, the request's only at
//! user-defined ones (`<think>`, `<tool_call>` and the like), so a message
//! that spells `<|im_end|>` keeps it as text while one that spells `<think>`
//! gets the token, as in the reference engine. The text between goes through
//! the ordinary byte-level BPE.
use std::io;

use crate::{bpe::ByteBpe, gguf::TokenizerData};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// A JSON value that keeps the order of object keys.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    /// The number as written.
    Number(String),
    String(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    pub fn parse(text: &str) -> io::Result<Self> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
        };
        let value = parser.value(0)?;
        parser.space();
        if parser.at != parser.bytes.len() {
            return Err(invalid("Trailing text after JSON"));
        }
        Ok(value)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        if let Json::String(s) = self {
            Some(s)
        } else {
            None
        }
    }

    /// The template's `tojson`: one line, `", "` and `": "` separators, keys
    /// in their order, non-ASCII characters as they are.
    pub fn to_template_json(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Number(n) => out.push_str(n),
            Json::String(s) => {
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
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Object(items) => {
                out.push('{');
                for (i, (key, item)) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    Json::String(key.clone()).write(out);
                    out.push_str(": ");
                    item.write(out);
                }
                out.push('}');
            }
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.at < self.bytes.len() && b" \t\r\n".contains(&self.bytes[self.at]) {
            self.at += 1;
        }
    }

    fn eat(&mut self, byte: u8) -> io::Result<()> {
        self.space();
        if self.bytes.get(self.at) != Some(&byte) {
            return Err(invalid(format!("Expected '{}' in JSON", byte as char)));
        }
        self.at += 1;
        Ok(())
    }

    fn value(&mut self, depth: usize) -> io::Result<Json> {
        if depth > 64 {
            return Err(invalid("JSON nested too deeply"));
        }
        self.space();
        let rest = &self.bytes[self.at..];
        for (word, value) in [
            ("null", Json::Null),
            ("true", Json::Bool(true)),
            ("false", Json::Bool(false)),
        ] {
            if rest.starts_with(word.as_bytes()) {
                self.at += word.len();
                return Ok(value);
            }
        }
        match rest.first() {
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'[') => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.bytes.get(self.at) == Some(&b']') {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    items.push(self.value(depth + 1)?);
                    self.space();
                    match self.bytes.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b']') => {
                            self.at += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(invalid("Expected ',' or ']' in JSON")),
                    }
                }
            }
            Some(b'{') => {
                self.at += 1;
                let mut items = Vec::new();
                self.space();
                if self.bytes.get(self.at) == Some(&b'}') {
                    self.at += 1;
                    return Ok(Json::Object(items));
                }
                loop {
                    self.space();
                    let key = self.string()?;
                    self.eat(b':')?;
                    items.push((key, self.value(depth + 1)?));
                    self.space();
                    match self.bytes.get(self.at) {
                        Some(b',') => self.at += 1,
                        Some(b'}') => {
                            self.at += 1;
                            return Ok(Json::Object(items));
                        }
                        _ => return Err(invalid("Expected ',' or '}' in JSON")),
                    }
                }
            }
            Some(c) if *c == b'-' || c.is_ascii_digit() => {
                let start = self.at;
                while self.at < self.bytes.len()
                    && b"+-.eE0123456789".contains(&self.bytes[self.at])
                {
                    self.at += 1;
                }
                let text = std::str::from_utf8(&self.bytes[start..self.at]).unwrap();
                text.parse::<f64>()
                    .map_err(|_| invalid("Bad JSON number"))?;
                Ok(Json::Number(text.to_owned()))
            }
            _ => Err(invalid("Bad JSON value")),
        }
    }

    fn string(&mut self) -> io::Result<String> {
        if self.bytes.get(self.at) != Some(&b'"') {
            return Err(invalid("Expected a JSON string"));
        }
        self.at += 1;
        let mut out = String::new();
        loop {
            let start = self.at;
            while self.at < self.bytes.len() && !matches!(self.bytes[self.at], b'"' | b'\\') {
                self.at += 1;
            }
            out.push_str(
                std::str::from_utf8(&self.bytes[start..self.at])
                    .map_err(|_| invalid("Bad UTF-8 in JSON"))?,
            );
            match self.bytes.get(self.at) {
                Some(b'"') => {
                    self.at += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    let escape = *self
                        .bytes
                        .get(self.at + 1)
                        .ok_or_else(|| invalid("Bad JSON escape"))?;
                    self.at += 2;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut unit = self.hex4()?;
                            if (0xd800..0xdc00).contains(&unit)
                                && self.bytes[self.at..].starts_with(b"\\u")
                            {
                                self.at += 2;
                                let low = self.hex4()?;
                                unit = 0x10000
                                    + ((unit - 0xd800) << 10)
                                    + (low.wrapping_sub(0xdc00) & 0x3ff);
                            }
                            out.push(
                                char::from_u32(unit).ok_or_else(|| invalid("Bad JSON escape"))?,
                            );
                        }
                        _ => return Err(invalid("Bad JSON escape")),
                    }
                }
                _ => return Err(invalid("Unterminated JSON string")),
            }
        }
    }

    fn hex4(&mut self) -> io::Result<u32> {
        let digits = self
            .bytes
            .get(self.at..self.at + 4)
            .ok_or_else(|| invalid("Bad JSON escape"))?;
        self.at += 4;
        u32::from_str_radix(
            std::str::from_utf8(digits).map_err(|_| invalid("Bad JSON escape"))?,
            16,
        )
        .map_err(|_| invalid("Bad JSON escape"))
    }
}

/// Python's `str.isspace`, which the template's `trim` strips.
fn python_space(c: char) -> bool {
    matches!(c as u32, 0x09..=0x0d | 0x1c..=0x20 | 0x85 | 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028 | 0x2029
        | 0x202f | 0x205f | 0x3000)
}

fn trim(text: &str) -> &str {
    text.trim_matches(python_space)
}

/// A request in the shape of an OpenAI chat request, the shape llama.cpp's
/// `/apply-template` and `/v1/chat/completions` take.
#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub system: Option<String>,
    pub user: String,
    /// Each `{"type": "function", "function": {"name", "description", "parameters"}}`.
    pub tools: Vec<Json>,
    pub thinking: bool,
}

const TOOL_INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

impl Request {
    /// `{"messages": [{"role": "system", "content": ...}?, {"role": "user",
    /// "content": ...}], "tools": [...]?, "chat_template_kwargs":
    /// {"enable_thinking": false}?}`; a top-level `enable_thinking` is
    /// accepted too. Message contents are strings.
    pub fn from_json(text: &str) -> io::Result<Self> {
        let json = Json::parse(text)?;
        let Some(Json::Array(messages)) = json.get("messages") else {
            return Err(invalid("A request needs messages"));
        };
        let content = |m: &Json| {
            m.get("content")
                .and_then(Json::as_str)
                .map(str::to_owned)
                .ok_or_else(|| invalid("Message contents must be strings"))
        };
        let (system, user) = match messages.as_slice() {
            [u] if u.get("role").and_then(Json::as_str) == Some("user") => (None, content(u)?),
            [s, u]
                if s.get("role").and_then(Json::as_str) == Some("system")
                    && u.get("role").and_then(Json::as_str) == Some("user") =>
            {
                (Some(content(s)?), content(u)?)
            }
            _ => {
                return Err(invalid(
                    "A request holds an optional system message and one user message",
                ))
            }
        };
        let tools = match json.get("tools") {
            None | Some(Json::Null) => Vec::new(),
            Some(Json::Array(tools)) => tools
                .iter()
                .map(canonical_tool)
                .collect::<io::Result<_>>()?,
            Some(_) => return Err(invalid("tools must be an array")),
        };
        let flag = |v: Option<&Json>| match v {
            Some(Json::Bool(b)) => Some(*b),
            _ => None,
        };
        let thinking = flag(
            json.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking")),
        )
        .or(flag(json.get("enable_thinking")))
        .unwrap_or(true);
        Ok(Self {
            system,
            user,
            tools,
            thinking,
        })
    }

    /// The prompt text the template renders, generation prompt included.
    pub fn render(&self) -> io::Result<String> {
        Ok(self.parts()?.into_iter().map(|p| p.text).collect())
    }

    /// The rendered prompt as the template's parts and the request's parts.
    pub fn parts(&self) -> io::Result<Vec<Part>> {
        let user = trim(&self.user);
        if user.starts_with("<tool_response>") && user.ends_with("</tool_response>") {
            return Err(invalid("No user query found in messages."));
        }
        let system = self.system.as_deref().map(trim);
        let mut out = Parts(Vec::new());
        if !self.tools.is_empty() {
            out.template("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for tool in &self.tools {
                out.template("\n");
                out.input(&tool.to_template_json());
            }
            out.template("\n</tools>");
            out.template(TOOL_INSTRUCTIONS);
            if let Some(s) = system.filter(|s| !s.is_empty()) {
                out.template("\n\n");
                out.input(s);
            }
            out.template("<|im_end|>\n");
        } else if let Some(s) = system {
            out.template("<|im_start|>system\n");
            out.input(s);
            out.template("<|im_end|>\n");
        }
        out.template("<|im_start|>");
        out.input("user");
        out.template("\n");
        out.input(user);
        out.template("<|im_end|>\n<|im_start|>assistant\n");
        out.template(if self.thinking {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        });
        Ok(out.0)
    }
}

/// A piece of the rendered prompt: the template's own text, or text from
/// the request (`input`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub text: String,
    pub input: bool,
}

struct Parts(Vec<Part>);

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
    fn template(&mut self, text: &str) {
        self.push(text, false);
    }
    fn input(&mut self, text: &str) {
        self.push(text, true);
    }
}

/// llama.cpp hands the template each tool as `{"type": "function",
/// "function": {"name", "description", "parameters"}}`, whatever else the
/// request's tool held.
fn canonical_tool(tool: &Json) -> io::Result<Json> {
    let function = tool
        .get("function")
        .ok_or_else(|| invalid("A tool needs a function"))?;
    let name = function
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| invalid("A tool needs a name"))?;
    let description = function
        .get("description")
        .and_then(Json::as_str)
        .unwrap_or("");
    let parameters = function.get("parameters").cloned().unwrap_or_else(|| {
        Json::Object(vec![
            ("type".into(), Json::String("object".into())),
            ("properties".into(), Json::Object(Vec::new())),
        ])
    });
    Ok(Json::Object(vec![
        ("type".into(), Json::String("function".into())),
        (
            "function".into(),
            Json::Object(vec![
                ("name".into(), Json::String(name.into())),
                ("description".into(), Json::String(description.into())),
                ("parameters".into(), parameters),
            ]),
        ),
    ]))
}

/// The vocabulary's special tokens (control, user-defined and unknown, the
/// ones llama.cpp splits text at), longest spelling first, each with whether
/// it is user-defined (split at even without special parsing).
pub struct Specials {
    tokens: Vec<(String, u32, bool)>,
}

impl Specials {
    pub fn from_gguf(data: &TokenizerData) -> Self {
        let mut tokens: Vec<(String, u32, bool)> = data
            .tokens
            .iter()
            .zip(&data.token_types)
            .enumerate()
            .filter(|(_, (_, &kind))| matches!(kind, 2..=4))
            .map(|(id, (text, &kind))| (text.clone(), id as u32, kind == 4))
            .filter(|(text, ..)| !text.is_empty())
            .collect();
        tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        Self { tokens }
    }

    /// The spelling of a special token.
    pub fn spelling(&self, id: u32) -> Option<&str> {
        self.tokens
            .iter()
            .find(|(_, t, _)| *t == id)
            .map(|(s, ..)| s.as_str())
    }

    /// Tokenize `text` as llama.cpp does: split at every special spelling
    /// (only the user-defined ones unless `parse_special`), each spelling in
    /// turn, longest first, then encode the text between.
    pub fn encode(&self, bpe: &ByteBpe, text: &str, parse_special: bool) -> io::Result<Vec<u32>> {
        enum Part<'a> {
            Text(&'a str),
            Special(u32),
        }
        let mut parts = vec![Part::Text(text)];
        for (spelling, id, user_defined) in &self.tokens {
            if !parse_special && !user_defined {
                continue;
            }
            let mut next = Vec::with_capacity(parts.len());
            for part in parts {
                let Part::Text(mut rest) = part else {
                    next.push(part);
                    continue;
                };
                while let Some(at) = rest.find(spelling.as_str()) {
                    if at > 0 {
                        next.push(Part::Text(&rest[..at]));
                    }
                    next.push(Part::Special(*id));
                    rest = &rest[at + spelling.len()..];
                }
                if !rest.is_empty() {
                    next.push(Part::Text(rest));
                }
            }
            parts = next;
        }
        let mut ids = Vec::new();
        for part in parts {
            match part {
                Part::Special(id) => ids.push(id),
                Part::Text(t) => ids.extend(segment(bpe, t)?),
            }
        }
        Ok(ids)
    }

    /// The bytes of a generated token: its spelling if special.
    pub fn decode(&self, bpe: &ByteBpe, id: u32) -> io::Result<Vec<u8>> {
        match self.spelling(id) {
            Some(s) => Ok(s.as_bytes().to_vec()),
            None => bpe.decode_bytes(id),
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn segment(bpe: &ByteBpe, text: &str) -> io::Result<Vec<u32>> {
    crate::text::encode(bpe, text)
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn segment(_: &ByteBpe, _: &str) -> io::Result<Vec<u32>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Qwen text segmentation needs the platform's ICU",
    ))
}

/// Render and tokenize a request: each part alone, the template's with
/// special parsing, the request's without.
pub fn prompt(request: &Request, specials: &Specials, bpe: &ByteBpe) -> io::Result<Vec<u32>> {
    let mut ids = Vec::new();
    for part in request.parts()? {
        ids.extend(specials.encode(bpe, &part.text, !part.input)?);
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_keeps_key_order_and_writes_the_template_spacing() {
        let text = r#"{"b": [1, 2.5, -3e2, true, null], "a": {"z": "x\"y\\né🐋\n"}, "c": {}}"#;
        let json = Json::parse(text).unwrap();
        assert_eq!(
            json.to_template_json(),
            "{\"b\": [1, 2.5, -3e2, true, null], \"a\": {\"z\": \"x\\\"y\\\\né🐋\\n\"}, \"c\": {}}"
        );
        assert!(Json::parse("{\"a\": 1,}").is_err());
        assert!(Json::parse("[1] x").is_err());
    }

    #[test]
    fn trimming_follows_python_whitespace() {
        assert_eq!(trim("\u{a0}\n\t x y \u{3000}\u{1c}"), "x y");
        assert_eq!(trim("\u{200b}x"), "\u{200b}x");
    }

    #[test]
    fn the_template_text_for_each_setting() {
        let mut r = Request {
            system: None,
            user: " hi\n".into(),
            tools: Vec::new(),
            thinking: true,
        };
        assert_eq!(
            r.render().unwrap(),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
        r.thinking = false;
        r.system = Some("  ".into());
        assert_eq!(r.render().unwrap(),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let tool = Json::parse(
            r#"{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}"#,
        )
        .unwrap();
        r.tools = vec![canonical_tool(&tool).unwrap()];
        let text = r.render().unwrap();
        assert!(text.starts_with("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"\", \"parameters\": {\"type\": \"object\"}}}\n</tools>"));
        // A blank system message adds nothing to the tools block.
        assert!(text.contains("</IMPORTANT><|im_end|>\n<|im_start|>user\nhi"));
        r.user = "<tool_response>x</tool_response>".into();
        assert!(r.render().is_err());
    }

    #[test]
    fn requests_parse_from_the_openai_shape() {
        let r = Request::from_json(
            r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}],
            "chat_template_kwargs":{"enable_thinking":false}}"#,
        )
        .unwrap();
        assert_eq!(
            (r.system.as_deref(), r.user.as_str(), r.thinking),
            (Some("s"), "u", false)
        );
        assert!(
            Request::from_json(r#"{"messages":[{"role":"assistant","content":"a"}]}"#).is_err()
        );
        assert!(
            Request::from_json(r#"{"messages":[{"role":"user","content":"u"}]}"#)
                .unwrap()
                .thinking
        );
    }
}
