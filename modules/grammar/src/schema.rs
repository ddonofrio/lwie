//! The schemas of a request, in the form that the grammar and the reader of calls share.

use crate::Result;
use serde_json::{json, Map, Value};

/// References that lead to one another end here.
const DEEPEST: usize = 16;

/// Spaces and line breaks between two parts of a JSON value. Without a limit, a model that
/// repeats itself can fill the reply with them.
const SPACE: &str = r"[\x20\x0A\x0D\x09]{1,80}";

/// The bytes that the references of a request can add. Those that meet again and again
/// would otherwise fill the memory.
const MOST_COPIED: usize = 4 << 20;

/// The parameters of each function of `tools`, as the grammar and the reader of the calls
/// both see them, and whether there was room for all of their references. The local
/// reference of the parameters and that of each property are written out, with an only
/// `allOf` and those of their choices. The types of an `enum` or `const` that names none
/// are added.
pub fn parameters(tools: &[Value]) -> (Vec<Value>, bool) {
    let mut room = Some(MOST_COPIED);
    let each = tools.iter().map(|tool| {
        let root = &tool["function"]["parameters"];
        let mut own = resolve(root, root, 0, &mut room);
        if let Some(properties) = own.get_mut("properties").and_then(Value::as_object_mut) {
            for schema in properties.values_mut() {
                *schema = resolve(schema, root, 0, &mut room);
            }
        }
        own
    });
    let each = each.collect();
    (each, room.is_some())
}

/// About the bytes of a value, counted up to `most`.
fn size(value: &Value, most: usize) -> usize {
    let mut count = 64;
    match value {
        Value::Object(own) => {
            for (key, inner) in own {
                if count > most {
                    break;
                }
                count += key.len() + size(inner, most - count);
            }
        }
        Value::Array(list) => {
            for inner in list {
                if count > most {
                    break;
                }
                count += size(inner, most - count);
            }
        }
        Value::String(text) => count += text.len(),
        _ => (),
    }
    count
}

fn resolve(schema: &Value, root: &Value, depth: usize, room: &mut Option<usize>) -> Value {
    let Value::Object(own) = schema else {
        return schema.clone();
    };
    let mut own = own.clone();
    if depth == DEEPEST {
        return own.into();
    }
    let target = own
        .get("$ref")
        .and_then(Value::as_str)
        .and_then(|name| name.strip_prefix('#'))
        .and_then(|place| root.pointer(place))
        .filter(|target| {
            *room = room.and_then(|left| left.checked_sub(size(target, left)));
            room.is_some()
        })
        .cloned();
    let only = match own
        .get("allOf")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
    {
        Some([only]) => Some(only.clone()),
        _ => None,
    };
    for (key, found) in [("$ref", target), ("allOf", only)] {
        let Some(Value::Object(mut inner)) =
            found.map(|found| resolve(&found, root, depth + 1, room))
        else {
            continue;
        };
        // A keyword on both sides needs both, which only the reference itself says.
        if inner
            .keys()
            .any(|key| own.contains_key(key) && !is_note(key))
        {
            continue;
        }
        own.shift_remove(key);
        for (key, value) in own {
            inner.insert(key, value);
        }
        own = inner;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = own.get_mut(key) {
            for choice in choices {
                *choice = resolve(choice, root, depth + 1, room);
            }
        }
    }
    if !own.contains_key("type") {
        let named = own.get("const").map(std::slice::from_ref);
        if let Some(values) = named.or(own.get("enum").and_then(Value::as_array).map(Vec::as_slice))
        {
            let mut found: Vec<&str> = values.iter().map(kind).collect();
            found.sort_unstable();
            found.dedup();
            let found = json!(found);
            own.insert("type".into(), found);
        }
    }
    own.into()
}

/// Keywords that describe a value and limit nothing.
pub fn is_note(key: &str) -> bool {
    matches!(
        key,
        "title"
            | "description"
            | "default"
            | "examples"
            | "deprecated"
            | "readOnly"
            | "writeOnly"
            | "$comment"
            | "$schema"
            | "$id"
            | "$defs"
            | "definitions"
    )
}

pub fn kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_f64() => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The types that a schema allows, also through `anyOf` and `oneOf`.
pub fn kinds<'a>(schema: &'a Value, found: &mut Vec<&'a str>) {
    match &schema["type"] {
        Value::String(kind) => found.push(kind),
        Value::Array(list) => found.extend(list.iter().filter_map(Value::as_str)),
        _ => (),
    }
    for key in ["anyOf", "oneOf"] {
        for choice in schema[key].as_array().into_iter().flatten() {
            kinds(choice, found);
        }
    }
}

/// How much of a schema has to hold.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Hold {
    /// Every keyword, or it is an error.
    Strict,
    /// What the library knows.
    Known,
    /// That without the patterns, for a schema with one that the library cannot read.
    Shape,
}

/// `schema` as the library compiles it, with the definitions of `root`.
pub fn compiled(schema: &Value, root: &Value, hold: Hold) -> Result<Value> {
    let mut own = match schema {
        Value::Object(own) => own.clone(),
        // `true` admits any value.
        Value::Bool(true) => Map::new(),
        _ => return Err("Describe each value with a JSON schema object".into()),
    };
    if refers(schema) {
        for key in ["$defs", "definitions"] {
            if let (false, Some(found)) = (own.contains_key(key), root.get(key)) {
                own.insert(key.into(), found.clone());
            }
        }
    }
    let mut own = Value::Object(own);
    if hold != Hold::Strict {
        let whole = own.clone();
        soften(&mut own, &whole, hold);
    }
    own["x-guidance"] = json!({"whitespace_pattern":SPACE,"lenient":hold != Hold::Strict});
    Ok(own)
}

fn refers(schema: &Value) -> bool {
    match schema {
        Value::Object(own) => own.contains_key("$ref") || own.values().any(refers),
        Value::Array(list) => list.iter().any(refers),
        _ => false,
    }
}

/// Removes the references that lead nowhere, and the patterns that no regular expression
/// can state, or all of them.
fn soften(schema: &mut Value, root: &Value, hold: Hold) {
    match schema {
        Value::Object(own) => {
            let lost = |name: &Value| {
                let place = name.as_str().and_then(|name| name.strip_prefix('#'));
                place.is_none_or(|place| root.pointer(place).is_none())
            };
            let broken = |pattern: &Value| {
                hold == Hold::Shape
                    || pattern
                        .as_str()
                        .is_none_or(|text| regex_syntax::parse(text).is_err())
            };
            // A property can have the name of a keyword, but then its value is a schema.
            if own
                .get("$ref")
                .is_some_and(|name| name.is_string() && lost(name))
            {
                own.shift_remove("$ref");
            }
            if own
                .get("pattern")
                .is_some_and(|text| text.is_string() && broken(text))
            {
                own.shift_remove("pattern");
            }
            if hold == Hold::Shape {
                own.shift_remove("patternProperties");
            }
            for inner in own.values_mut() {
                soften(inner, root, hold);
            }
        }
        Value::Array(list) => list.iter_mut().for_each(|inner| soften(inner, root, hold)),
        _ => (),
    }
}
