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

use crate::schema::{kinds, plain};
use serde_json::{json, Map, Value};

/// What ends a value in a call that a grammar holds. No value contains it.
pub const VALUE_END: &str = "\n</parameter>\n";

/// The declared type of each parameter of each function.
#[derive(Debug, Default)]
pub struct Schema(Map<String, Value>);

impl Schema {
    /// `None` when the request declares no tools.
    pub fn new(tools: &Value) -> Option<Self> {
        let tools = tools.as_array().filter(|tools| !tools.is_empty())?;
        let functions = tools.iter().filter_map(|tool| {
            let function = &tool["function"];
            let parameters = &function["parameters"];
            let mut properties = parameters["properties"].clone();
            for schema in properties
                .as_object_mut()
                .into_iter()
                .flat_map(Map::values_mut)
            {
                *schema = plain(schema, parameters);
            }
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

    /// The call at the start of `text`, after its `<tool_call>`, and what follows its last
    /// line. Only a grammar writes calls so exactly, and there a value can contain any other
    /// text, such as `</parameter>` inside a line.
    pub fn held<'a>(&self, text: &'a str) -> Option<(Value, &'a str)> {
        let (name, mut text) = text.strip_prefix("\n<function=")?.split_once(">\n")?;
        let properties = self.0.get(name).unwrap_or(&Value::Null);
        let mut arguments = Map::new();
        loop {
            if let Some(rest) = text.strip_prefix("</function>\n") {
                return Some((json!({"name":name,"arguments":arguments}), rest));
            }
            let (key, rest) = text.strip_prefix("<parameter=")?.split_once(">\n")?;
            let (value, rest) = rest.split_once(VALUE_END)?;
            arguments.insert(key.to_owned(), convert(value, &properties[key]));
            text = rest;
        }
    }
}

/// The value of a parameter. The prompt shows the model strings as they are and other
/// values as JSON, so the declared type tells the string `7` from the number.
pub(crate) fn convert(text: &str, schema: &Value) -> Value {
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
