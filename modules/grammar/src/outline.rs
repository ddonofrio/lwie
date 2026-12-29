//! Reads what a request declares about its reply, and writes the grammar for it.

use crate::calls::{convert, VALUE_END};
use crate::schema::{compiled, is_note, kind, kinds, parameters, Hold};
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
    /// The functions that the reply can call, with their references written out.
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
        let strict = |tool: &Value| tool["function"]["strict"] == true;
        if !matches!(choice.as_str(), Some("none")) {
            // The reader of the calls sees the references of all tools in this order too.
            let (found, whole) = parameters(&tools);
            if !whole && tools.iter().any(strict) {
                return Err("The references in the schemas of the tools are too large".into());
            }
            for (tool, found) in tools.iter_mut().zip(found) {
                if tool["function"].is_object() {
                    tool["function"]["parameters"] = found;
                }
            }
        }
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
    /// `softest` is for the schemas that are not strict.
    pub(crate) fn grammar(&self, marks: &Marks, softest: Hold) -> Result<String> {
        let mut text = Text::default();
        if !self.holds_all() {
            let call = self.call(softest, &mut text)?;
            return Ok(text.finish(&format!("{call} <[{}]>", marks.tool_call_end)));
        }
        let mut choices = Vec::new();
        if let Some((schema, strict)) = &self.format {
            let hold = if *strict { Hold::Strict } else { softest };
            choices.push(format!("%json {}", compiled(schema, schema, hold)?));
        }
        if !self.tools.is_empty() {
            let call = self.call(softest, &mut text)?;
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
    fn call(&self, softest: Hold, text: &mut Text) -> Result<String> {
        let functions: Vec<_> = self
            .tools
            .iter()
            .map(|tool| function(&tool["function"], softest, text))
            .collect::<Result<_>>()?;
        Ok(text.choice(&functions))
    }
}

/// The most that the grammar of a request can take, in bytes.
const MOST_WRITTEN: usize = 4 << 20;

fn function(function: &Value, softest: Hold, text: &mut Text) -> Result<String> {
    let name = function["name"].as_str().filter(|name| is_name(name));
    let name = name.ok_or("Give each function a name without > or line breaks")?;
    let hold = match function["strict"] == true {
        true => Hold::Strict,
        false => softest,
    };
    let strict = hold == Hold::Strict;
    let root = &function["parameters"];
    if strict {
        held_only(root, OBJECT).map_err(|error| format!("Parameters of {name}: {error}"))?;
    }
    let mut body = literal(&format!("\n<function={name}>\n"));
    let declared = root["properties"].as_object();
    let declared = declared.filter(|declared| !declared.is_empty());
    let required: Vec<_> = root["required"].as_array().into_iter().flatten().collect();
    for (key, schema) in declared.into_iter().flatten() {
        let failed = |error| format!("Parameter {key} of {name}: {error}");
        if !is_name(key) {
            return Err(failed("Name it without > or line breaks".into()));
        }
        let needed = required.iter().any(|one| *one == key);
        if *schema == false && !needed {
            continue;
        }
        let value = value(schema, root, hold, text).map_err(failed)?;
        if text.len() > MOST_WRITTEN {
            return Err("The declared schemas are too large".into());
        }
        let start = literal(&format!("<parameter={key}>\n"));
        body += &if needed {
            format!(" {start} {value}")
        } else {
            format!(" ({start} {value})?")
        };
    }
    let missing = |key: &&&Value| {
        declared.is_none_or(|all| !key.as_str().is_some_and(|key| all.contains_key(key)))
    };
    if let (true, Some(key)) = (strict, required.iter().find(missing)) {
        return Err(format!(
            "{name} requires {key}, which its properties do not describe"
        ));
    }
    // An object without properties can still take any.
    let others = &root["additionalProperties"];
    if declared.is_none() && !root.is_null() && *others != false {
        if strict && others.as_object().is_some_and(|own| !own.is_empty()) {
            return Err(format!("{name} is strict, so describe its properties"));
        }
        let value = text.up_to(VALUE_END);
        body += &format!(" (\"<parameter=\" /[^>\\s]+/ \">\\n\" {value})*");
    }
    body += &format!(" {}", literal("</function>\n"));
    Ok(text.rule(&body))
}

/// What the rule of a call holds of its parameters as a whole.
const OBJECT: &[&str] = &["type", "properties", "required", "additionalProperties"];

/// What it holds of a string, and what limits only values of other types.
const STRING: &[&str] = &[
    "type",
    "minLength",
    "maxLength",
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "properties",
    "required",
    "additionalProperties",
    "patternProperties",
    "minProperties",
    "maxProperties",
];

/// An error with the first keyword of `schema` that is none of `known`.
fn held_only(schema: &Value, known: &[&str]) -> Result<()> {
    let keys = schema.as_object().into_iter().flat_map(|own| own.keys());
    match keys
        .map(String::as_str)
        .find(|key| !is_note(key) && !known.contains(key))
    {
        Some(key) => Err(format!("strict does not support {key} here")),
        None => Ok(()),
    }
}

/// The value of a parameter, and the end after it. Strings stand as they are and other
/// values as JSON.
fn value(schema: &Value, root: &Value, hold: Hold, text: &mut Text) -> Result<String> {
    if !schema.is_object() && *schema != true {
        return Err("Describe each value with a JSON schema object".into());
    }
    let mut found = Vec::new();
    kinds(schema, &mut found);
    let end = literal(VALUE_END);
    if !found.is_empty() && !found.contains(&"string") {
        let json = compiled(schema, root, hold)?;
        return Ok(text.rule(&format!("%json {json}\n")).to_string() + " " + &end);
    }
    let mut choices = Vec::new();
    raw(schema, schema, hold, text, &mut choices)?;
    if choices.is_empty() {
        return Err("No text is a value of its schema".into());
    }
    Ok(text.choice(&choices))
}

/// Whether `schema` admits a value of one of `names`, as far as its types say.
fn admits(schema: &Value, names: &[&str]) -> bool {
    let mut own = Vec::new();
    kinds(schema, &mut own);
    own.is_empty() || own.iter().any(|kind| names.contains(kind))
}

/// Adds the forms of a value that the reader of calls takes for a string, for null, or for a
/// value of any type. `whole` is the schema that the reader converts by.
fn raw(
    schema: &Value,
    whole: &Value,
    hold: Hold,
    text: &mut Text,
    choices: &mut Vec<String>,
) -> Result<()> {
    let strict = hold == Hold::Strict;
    let named = schema.get("const").map(std::slice::from_ref);
    let listed = schema["enum"].as_array().map(Vec::as_slice);
    if let Some(values) = named.or(listed) {
        if strict {
            held_only(
                schema,
                &[if named.is_some() { "const" } else { "enum" }, "type"],
            )?;
        }
        choices.extend(values.iter().filter_map(|value| {
            let written = match value {
                Value::String(own) => own.clone(),
                other => other.to_string(),
            };
            let kinds: &[_] = match kind(value) {
                "integer" => &["integer", "number"],
                other => &[other],
            };
            let exact = admits(schema, kinds)
                && convert(&written, whole) == *value
                && !format!("{written}{VALUE_END}")[..written.len() + 1].contains(VALUE_END);
            exact.then(|| literal(&format!("{written}{VALUE_END}")))
        }));
        return Ok(());
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(inner) = schema[key].as_array() {
            if strict {
                held_only(schema, &[key])?;
                let strings = inner.iter().filter(|choice| admits(choice, &["string"]));
                if key == "oneOf" && strings.count() > 1 {
                    return Err("strict needs anyOf where several choices are strings".into());
                }
            }
            for choice in inner.iter().filter(|one| admits(one, &["string", "null"])) {
                raw(choice, whole, hold, text, choices)?;
            }
            return Ok(());
        }
    }
    if strict {
        // Without a type the value can have any, so no keyword of one type is enough.
        let typed = schema.get("type").is_some();
        held_only(schema, if typed { STRING } else { &[] })?;
    }
    if schema.get("type").is_some() {
        if admits(schema, &["null"]) {
            choices.push(literal(&format!("null{VALUE_END}")));
        }
        if !admits(schema, &["string"]) {
            return Ok(());
        }
    }
    let count = |key: &str| schema[key].as_u64().filter(|_| hold != Hold::Shape);
    let (least, most) = (count("minLength"), count("maxLength"));
    let pattern = schema["pattern"].as_str().filter(|_| hold != Hold::Shape);
    let pattern = match pattern.map(whole_text) {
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
/// the whole of it. Its `\d` and `\w` are those of JavaScript, for ASCII alone.
fn whole_text(pattern: &str) -> Result<String> {
    let (mut depth, mut class, mut choices) = (0, false, false);
    let mut inner = String::new();
    let mut last = false;
    let mut letters = pattern.chars();
    while let Some(c) = letters.next() {
        last = c == '$' && !class;
        match c {
            '\\' => {
                match (letters.next(), class) {
                    (Some('d'), false) => inner += "[0-9]",
                    (Some('d'), true) => inner += "0-9",
                    (Some('D'), false) => inner += "[^0-9]",
                    (Some('w'), false) => inner += "[A-Za-z0-9_]",
                    (Some('w'), true) => inner += "A-Za-z0-9_",
                    (Some('W'), false) => inner += "[^A-Za-z0-9_]",
                    (Some(other), _) => inner.extend(['\\', other]),
                    (None, _) => inner.push('\\'),
                }
                continue;
            }
            '[' => class = true,
            ']' => class = false,
            '(' if !class => depth += 1,
            ')' if !class => depth -= 1,
            '|' if !class && depth == 0 => choices = true,
            _ => (),
        }
        match c {
            '\n' => inner += "\\n",
            '/' => inner += "\\/",
            _ => inner.push(c),
        }
    }
    let mut inner = inner.as_str();
    let (mut before, mut after) = ("(?s:.*)", "(?s:.*)");
    if let (false, Some(rest)) = (choices, inner.strip_prefix('^')) {
        (inner, before) = (rest, "");
    }
    if last && !choices {
        (inner, after) = (&inner[..inner.len() - 1], "");
    }
    regex_syntax::parse(&inner.replace("\\/", "/"))
        .map_err(|_| format!("The pattern {pattern} is not supported"))?;
    Ok(format!("{before}({inner}){after}"))
}
