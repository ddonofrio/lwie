//! Reads what a request declares about its reply, and writes the grammar for it.

use crate::calls::{convert, VALUE_END};
use crate::schema::{compiled, kinds, plain};
use crate::text::{literal, Text};
use crate::{Marks, Result};
use serde_json::{json, Value};

/// Line breaks between the parts of a reply. The model writes two after its reasoning.
const BREAKS: &str = r"/\n{0,2}/";

/// What a reply has to look like.
#[derive(Debug, Clone, PartialEq)]
pub struct Outline {
    /// The schema of an answer in JSON, and whether every keyword of it has to hold.
    format: Option<(Value, bool)>,
    /// The functions that the reply can call.
    tools: Vec<Value>,
    /// The reply calls a function, and has no other answer.
    must_call: bool,
    /// More than one call is welcome.
    parallel: bool,
}

/// A name between `=` and `>` that the reader of calls gives back unchanged.
fn is_name(name: &str) -> bool {
    !name.is_empty() && name.trim() == name && !name.contains(['>', '\n'])
}

impl Outline {
    /// `None` when the request leaves the reply free. The fields are those of the
    /// [chat completions format](https://platform.openai.com/docs/api-reference/chat).
    pub fn read(request: &Value) -> Result<Option<Self>> {
        let format = &request["response_format"];
        let format = match format["type"].as_str() {
            _ if format.is_null() => None,
            Some("text") => None,
            Some("json_object") => Some((json!({"type":"object"}), false)),
            Some("json_schema") => {
                let schema = &format["json_schema"]["schema"];
                if !schema.is_object() {
                    return Err("Give response_format.json_schema.schema as an object".into());
                }
                let strict = &format["json_schema"]["strict"];
                Some((schema.clone(), strict == true))
            }
            _ => return Err("Use response_format of type text, json_object or json_schema".into()),
        };
        let mut tools = request["tools"].as_array().cloned().unwrap_or_default();
        let choice = &request["tool_choice"];
        let must_call = match choice.as_str() {
            _ if choice.is_null() => false,
            Some("auto") => false,
            Some("none") => {
                tools.clear();
                false
            }
            Some("required") => true,
            _ => {
                let name = choice["function"]["name"]
                    .as_str()
                    .filter(|_| choice["type"] == "function")
                    .ok_or("Use tool_choice auto, none, required or a function by its name")?;
                tools.retain(|tool| tool["function"]["name"] == name);
                if tools.is_empty() {
                    return Err(format!(
                        "tool_choice names {name}, which tools does not declare"
                    ));
                }
                true
            }
        };
        if must_call && tools.is_empty() {
            return Err("Declare the tools that tool_choice requires a call of".into());
        }
        let parallel = request["parallel_tool_calls"] != false && !choice.is_object();
        let outline = Self {
            format: format.filter(|_| !must_call),
            tools,
            must_call,
            parallel,
        };
        Ok((outline.holds_all() || outline.is_strict()).then_some(outline))
    }

    /// The whole answer follows the grammar. Otherwise only the calls in it do.
    pub(crate) fn holds_all(&self) -> bool {
        self.format.is_some() || self.must_call
    }

    fn is_strict(&self) -> bool {
        self.tools
            .iter()
            .any(|tool| tool["function"]["strict"] == true)
    }

    /// The grammar of the answer after the reasoning, or of one call after its first token.
    pub(crate) fn grammar(&self, marks: &Marks) -> Result<String> {
        let mut text = Text::default();
        if !self.holds_all() {
            let call = self.call(&mut text)?;
            return Ok(text.finish(&format!("{call} <[{}]>", marks.tool_call_end)));
        }
        let mut choices = Vec::new();
        if let Some((schema, strict)) = &self.format {
            choices.push(format!("%json {}", compiled(schema, schema, *strict)?));
        }
        if !self.tools.is_empty() {
            let call = self.call(&mut text)?;
            let call = text.rule(&format!(
                "<[{}]> {call} <[{}]>",
                marks.tool_call, marks.tool_call_end
            ));
            choices.push(if self.parallel {
                format!("{call} (\"\\n\" {call})*")
            } else {
                call
            });
        }
        let choices: Vec<_> = choices.iter().map(|body| text.rule(body)).collect();
        let choice = text.choice(&choices);
        Ok(text.finish(&format!("{BREAKS} {choice}")))
    }

    /// A call of any of the functions, between its two control tokens.
    fn call(&self, text: &mut Text) -> Result<String> {
        let functions: Vec<_> = self
            .tools
            .iter()
            .map(|tool| function(&tool["function"], text))
            .collect::<Result<_>>()?;
        Ok(text.choice(&functions))
    }
}

fn function(function: &Value, text: &mut Text) -> Result<String> {
    let name = function["name"].as_str().filter(|name| is_name(name));
    let name = name.ok_or("Give each function a name without > or line breaks")?;
    let strict = function["strict"] == true;
    let root = &function["parameters"];
    let mut body = literal(&format!("\n<function={name}>\n"));
    let declared = root["properties"].as_object();
    let declared = declared.filter(|declared| !declared.is_empty());
    let required: Vec<_> = root["required"].as_array().into_iter().flatten().collect();
    for (key, schema) in declared.into_iter().flatten() {
        let failed = |error| format!("Parameter {key} of {name}: {error}");
        if !is_name(key) {
            return Err(failed("Name it without > or line breaks".into()));
        }
        let value = value(&plain(schema, root), root, strict, text).map_err(failed)?;
        let start = literal(&format!("<parameter={key}>\n"));
        body += &if required.iter().any(|one| *one == key) {
            format!(" {start} {value}")
        } else {
            format!(" ({start} {value})?")
        };
    }
    if let Some(key) = required.iter().find(|key| {
        declared.is_none_or(|all| !key.as_str().is_some_and(|key| all.contains_key(key)))
    }) {
        return Err(format!(
            "{name} requires {key}, which its properties do not describe"
        ));
    }
    // An object without properties can still take any.
    if declared.is_none() && !root.is_null() && root["additionalProperties"] != false {
        let value = text.up_to(VALUE_END);
        body += &format!(" (\"<parameter=\" /[^>\\s]+/ \">\\n\" {value})*");
    }
    body += &format!(" {}", literal("</function>\n"));
    Ok(text.rule(&body))
}

/// The value of a parameter, and the end after it. Strings stand as they are and other
/// values as JSON.
fn value(schema: &Value, root: &Value, strict: bool, text: &mut Text) -> Result<String> {
    let mut found = Vec::new();
    kinds(schema, &mut found);
    let end = literal(VALUE_END);
    if !found.is_empty() && !found.contains(&"string") {
        let json = compiled(schema, root, strict)?;
        return Ok(text.rule(&format!("%json {json}\n")).to_string() + " " + &end);
    }
    let mut choices = Vec::new();
    raw(schema, schema, strict, text, &mut choices)?;
    if choices.is_empty() {
        return Err("No text is a value of its schema".into());
    }
    if found.contains(&"null") {
        choices.push(literal(&format!("null{VALUE_END}")));
    }
    Ok(text.choice(&choices))
}

/// Adds the forms of a value that the reader of calls takes for a string, or for a value of
/// any type. `whole` is the schema that the reader converts by.
fn raw(
    schema: &Value,
    whole: &Value,
    strict: bool,
    text: &mut Text,
    choices: &mut Vec<String>,
) -> Result<()> {
    let named = schema.get("const").map(std::slice::from_ref);
    let listed = schema["enum"].as_array().map(Vec::as_slice);
    if let Some(values) = named.or(listed) {
        choices.extend(values.iter().filter_map(|value| {
            let written = match value {
                Value::String(own) => own.clone(),
                other => other.to_string(),
            };
            let exact = convert(&written, whole) == *value
                && !format!("{written}{VALUE_END}")[..written.len() + 1].contains(VALUE_END);
            exact.then(|| literal(&format!("{written}{VALUE_END}")))
        }));
        return Ok(());
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(inner) = schema[key].as_array() {
            for choice in inner {
                let mut own = Vec::new();
                kinds(choice, &mut own);
                if own.is_empty() || own.contains(&"string") {
                    raw(choice, whole, strict, text, choices)?;
                }
            }
            return Ok(());
        }
    }
    if strict {
        if let Some(key) = ["allOf", "$ref", "not", "if", "format"]
            .into_iter()
            .find(|key| schema.get(key).is_some())
        {
            return Err(format!(
                "strict does not support {key} for a string argument"
            ));
        }
    }
    let count = |key: &str| schema[key].as_u64();
    let (least, most) = (count("minLength"), count("maxLength"));
    let pattern = match schema["pattern"].as_str().map(whole_text) {
        Some(Err(error)) if strict => return Err(error),
        found => found.and_then(Result::ok),
    };
    if least.unwrap_or(0) == 0 && most.is_none() && pattern.is_none() {
        choices.push(text.up_to(VALUE_END));
        return Ok(());
    }
    let most = most.map_or(String::new(), |most| most.to_string());
    if least.unwrap_or(0) == 0 && pattern.is_none() {
        choices.push(text.lazy(&format!("/(?s:.{{0,{most}}})/"), VALUE_END));
        return Ok(());
    }
    let mut parts = vec![
        format!("/(?s:.{{{},{most}}})/", least.unwrap_or(0)),
        // The end of a value is the first one that its text contains.
        r"~/(?s:.*)\n<\/parameter>(\n(?s:.*))?/".to_owned(),
    ];
    parts.extend(pattern.map(|pattern| format!("/{pattern}/")));
    choices.push(text.terminal(&format!("({}) {}", parts.join(" & "), literal(VALUE_END))));
    Ok(())
}

/// A pattern of a JSON schema, which can match anywhere in a string, as an expression for
/// the whole of it.
fn whole_text(pattern: &str) -> Result<String> {
    let unsupported = |_| format!("The pattern {pattern} is not supported");
    let (mut depth, mut class, mut escaped, mut choices) = (0, false, false, false);
    let mut last = false;
    for c in pattern.chars() {
        last = c == '$' && !escaped && !class;
        match c {
            _ if escaped => {}
            '[' => class = true,
            ']' => class = false,
            '(' if !class => depth += 1,
            ')' if !class => depth -= 1,
            '|' if !class && depth == 0 => choices = true,
            _ => (),
        }
        escaped = c == '\\' && !escaped;
    }
    let mut inner = pattern;
    let (mut before, mut after) = ("(?s:.*)", "(?s:.*)");
    if let (false, Some(rest)) = (choices, inner.strip_prefix('^')) {
        (inner, before) = (rest, "");
    }
    if last && !choices {
        (inner, after) = (&inner[..inner.len() - 1], "");
    }
    regex_syntax::parse(inner).map_err(|e| unsupported(e.to_string()))?;
    let inner = inner
        .replace('\n', "\\n")
        .replace("\\/", "/")
        .replace('/', "\\/");
    Ok(format!("{before}({inner}){after}"))
}
