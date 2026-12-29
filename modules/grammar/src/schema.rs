//! The schemas of a request, in the form that the grammar and the reader of calls share.

use crate::Result;
use serde_json::{json, Map, Value};

/// References that lead to one another end here.
const DEEPEST: usize = 16;

/// Spaces and line breaks between two parts of a JSON value. Without a limit, a model that
/// repeats itself can fill the reply with them.
const SPACE: &str = r"[\x20\x0A\x0D\x09]{1,80}";

/// `schema` with its local reference, its only `allOf` and those of its choices written out.
/// The types of an `enum` or `const` that names none are added.
pub fn plain(schema: &Value, root: &Value) -> Value {
    resolve(schema, root, 0)
}

fn resolve(schema: &Value, root: &Value, depth: usize) -> Value {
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
        let Some(Value::Object(mut inner)) = found.map(|found| resolve(&found, root, depth + 1))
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
                *choice = resolve(choice, root, depth + 1);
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
fn is_note(key: &str) -> bool {
    matches!(
        key,
        "title" | "description" | "default" | "examples" | "deprecated" | "$comment"
    )
}

fn kind(value: &Value) -> &'static str {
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

/// `schema` as the library compiles it, with the definitions of `root`. A `strict` one has
/// only keywords that hold, and another loses those that cannot.
pub fn compiled(schema: &Value, root: &Value, strict: bool) -> Result<Value> {
    let mut own = match schema {
        Value::Object(own) => own.clone(),
        // `true` admits any value.
        Value::Bool(true) => Map::new(),
        _ => return Err("Describe each value with a JSON schema object".into()),
    };
    for key in ["$defs", "definitions"] {
        if let (false, Some(found)) = (own.contains_key(key), root.get(key)) {
            own.insert(key.into(), found.clone());
        }
    }
    let mut own = Value::Object(own);
    if !strict {
        soften(&mut own);
    }
    own["x-guidance"] = json!({"whitespace_pattern":SPACE,"lenient":!strict});
    Ok(own)
}

/// Removes the patterns that no regular expression without a look around can state.
fn soften(schema: &mut Value) {
    match schema {
        Value::Object(own) => {
            let broken = |pattern: &Value| {
                pattern
                    .as_str()
                    .is_some_and(|text| regex_syntax::parse(text).is_err())
            };
            if own.get("pattern").is_some_and(broken) {
                own.shift_remove("pattern");
            }
            own.values_mut().for_each(soften);
        }
        Value::Array(list) => list.iter_mut().for_each(soften),
        _ => (),
    }
}
