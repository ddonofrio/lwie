//! Reads the function calls that the model writes between `<tool_call>` and
//! `</tool_call>`, in the format that the prompt gives it:
//!
//! ```text
//! <function=name>
//! <parameter=key>
//! value
//! </parameter>
//! </function>
//! ```

use serde_json::{json, Map, Value};

/// The declared type of each parameter of each function.
#[derive(Debug, Default)]
pub struct Schema(Map<String, Value>);

impl Schema {
    /// `None` when the request declares no tools.
    pub fn new(tools: &Value) -> Option<Self> {
        let tools = tools.as_array().filter(|tools| !tools.is_empty())?;
        let functions = tools.iter().filter_map(|tool| {
            let function = &tool["function"];
            let properties = function["parameters"]["properties"].clone();
            Some((function["name"].as_str()?.to_owned(), properties))
        });
        Some(Self(functions.collect()))
    }

    /// The call in the text between its two control tokens, or `None` when it is broken.
    pub fn call(&self, text: &str) -> Option<Value> {
        let text = text.trim().strip_prefix("<function=")?;
        let (name, body) = text.split_once('>')?;
        let (name, mut body) = (name.trim(), body.strip_suffix("</function>")?.trim_start());
        if name.is_empty() {
            return None;
        }
        let properties = self.0.get(name).unwrap_or(&Value::Null);
        let mut arguments = Map::new();
        while !body.is_empty() {
            let (key, rest) = body.strip_prefix("<parameter=")?.split_once('>')?;
            let (value, rest) = rest.split_once("</parameter>")?;
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let key = key.trim();
            arguments.insert(key.to_owned(), convert(value, &properties[key]));
            body = rest.trim_start();
        }
        Some(json!({"name":name,"arguments":arguments}))
    }
}

/// The types that a parameter's schema allows, also through `anyOf` and `oneOf`.
fn kinds<'a>(schema: &'a Value, found: &mut Vec<&'a str>) {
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

/// The value of a parameter. The prompt shows the model strings as they are and other
/// values as JSON, so the declared type tells the string `7` from the number.
fn convert(text: &str, schema: &Value) -> Value {
    let mut allowed = Vec::new();
    kinds(schema, &mut allowed);
    let plain = text.trim();
    if allowed.contains(&"null") && matches!(plain, "null" | "None") {
        return Value::Null;
    }
    if allowed.contains(&"string") {
        return text.into();
    }
    if allowed.contains(&"boolean") {
        match plain {
            "true" | "True" => return true.into(),
            "false" | "False" => return false.into(),
            _ => (),
        }
    }
    match serde_json::from_str::<Value>(plain) {
        Ok(value) if !allowed.is_empty() || !value.is_string() => value,
        _ => text.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema() -> Schema {
        Schema::new(&json!([{"type":"function","function":{"name":"f","parameters":{"properties":{
            "text":{"type":"string"}, "count":{"type":"integer"}, "on":{"type":"boolean"},
            "maybe":{"anyOf":[{"type":"string"},{"type":"null"}]}, "list":{"type":["array","null"]}}}}}]))
        .unwrap()
    }

    #[test]
    fn values_follow_their_declared_types() {
        let call = schema()
            .call("\n<function=f>\n<parameter=text>\n7\n\n</parameter>\n<parameter=count>\n7\n</parameter>\n<parameter=on>\nTrue\n</parameter>\n<parameter=maybe>\n12\n</parameter>\n<parameter=list>\n[1, \"é\"]\n</parameter>\n<parameter=other>\n{\"k\": 1}\n</parameter>\n</function>\n")
            .unwrap();
        assert_eq!(
            call,
            json!({"name":"f","arguments":{"text":"7\n","count":7,"on":true,"maybe":"12","list":[1,"é"],"other":{"k":1}}})
        );
        let call = schema()
            .call("<function=f><parameter=maybe>null</parameter></function>")
            .unwrap();
        assert_eq!(call["arguments"], json!({"maybe":null}));
        let call = schema()
            .call("<function=g>\n<parameter=x>\nplain\n</parameter>\n</function>")
            .unwrap();
        assert_eq!(call, json!({"name":"g","arguments":{"x":"plain"}}));
    }

    #[test]
    fn broken_calls_are_none() {
        for text in [
            "",
            "{\"name\": \"f\"}",
            "<function=f>",
            "<function=>\n</function>",
            "<function=f>\n<parameter=x>\n1\n</function>",
            "<function=f>\nloose\n</function>",
        ] {
            assert_eq!(schema().call(text), None, "{text}");
        }
        assert!(Schema::new(&json!([])).is_none());
        assert!(Schema::new(&Value::Null).is_none());
    }
}
