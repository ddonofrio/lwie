//! Writes replies at random under a rule and reads them back.

use lwie_grammar::{calls::Schema, Marks, Outline, Rule, Vocabulary};
use serde_json::{json, Value};

const THINK_END: u32 = 256;
const CALL: u32 = 257;
const CALL_END: u32 = 258;
const END: u32 = 259;
const OTHER_END: u32 = 260;
/// A control token that no reply uses.
const OTHER: u32 = 261;
const FIRST_WORD: u32 = 262;

/// Tokens of several bytes, many of which cross the parts of a grammar.
const WORDS: [&str; 44] = [
    "{\"",
    "\"}",
    "\":",
    "\", \"",
    "\":\"",
    "\"}}",
    "[]",
    "[{",
    "}]",
    "{}",
    "\n\n",
    ">\n",
    "\n</",
    "</",
    "<function",
    "=",
    "<parameter",
    "=city",
    "parameter>",
    "function>",
    "\n</parameter>\n",
    ">\n<",
    "city",
    "count",
    "null",
    "true",
    "false",
    "12",
    "0.5",
    ", ",
    "\n  ",
    "Madrid",
    "é",
    "a\"",
    "\\n",
    "\\\"",
    "days",
    "weather",
    "=get",
    "_weather",
    "\n{",
    "\"\n",
    "7\n",
    " ",
];

fn text(id: u32) -> Result<Vec<u8>, Vec<u8>> {
    match id {
        0..=255 => Ok(vec![id as u8]),
        THINK_END => Err(b"</think>".into()),
        CALL => Err(b"<tool_call>".into()),
        CALL_END => Err(b"</tool_call>".into()),
        END => Err(b"<|im_end|>".into()),
        OTHER_END => Err(b"<|endoftext|>".into()),
        OTHER => Err(b"<|im_start|>".into()),
        _ => match WORDS.get((id - FIRST_WORD) as usize) {
            Some(word) => Ok(word.as_bytes().into()),
            // An ID without a token.
            None => Err(Vec::new()),
        },
    }
}

const COUNT: u32 = FIRST_WORD + WORDS.len() as u32 + 3;

fn vocabulary() -> Vocabulary {
    let marks = Marks {
        think_end: THINK_END,
        tool_call: CALL,
        tool_call_end: CALL_END,
        ends: vec![END, OTHER_END],
        calls_in_reasoning: true,
    };
    Vocabulary::new(COUNT as usize, marks, text).unwrap()
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn below(&mut self, count: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let value = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let value = (value ^ value >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((value ^ value >> 31) % count as u64) as usize
    }
}

fn admits(mask: &[u32], id: u32) -> bool {
    mask[id as usize / 32] >> (id % 32) & 1 == 1
}

fn listed(mask: &[u32]) -> Vec<u32> {
    (0..COUNT).filter(|&id| admits(mask, id)).collect()
}

/// A reply that ends, or `None` after `most` tokens. `wanted` prefers some of the tokens.
fn write(rule: &mut Rule, random: &mut Random, most: usize) -> Option<Vec<u32>> {
    let mut reply = Vec::new();
    while reply.len() < most {
        let mask = rule.admitted(&reply).unwrap().expect("the rule holds");
        let ids = listed(&mask);
        assert!(!ids.is_empty(), "stuck after {:?}", shown(&reply));
        let closing: Vec<_> = ids
            .iter()
            .copied()
            .filter(|&id| {
                let own = text(id).unwrap_or_else(|name| name);
                id > 255 && (own.contains(&b'>') || own.contains(&b'"') || own.contains(&b'}'))
            })
            .collect();
        let from = if closing.is_empty() || random.below(3) == 0 {
            &ids
        } else {
            &closing
        };
        let id = from[random.below(from.len())];
        if id == END {
            return Some(reply);
        }
        reply.push(id);
    }
    None
}

fn shown(reply: &[u32]) -> String {
    let bytes = reply
        .iter()
        .flat_map(|&id| text(id).unwrap_or_else(|name| name));
    String::from_utf8(bytes.collect()).expect("a rule admits whole characters")
}

/// The value of a reply. A number can be too large for this reader and still be JSON.
fn parse(reply: &str) -> Option<Value> {
    match serde_json::from_str(reply) {
        Err(e) if e.to_string().contains("out of range") => None,
        value => Some(value.unwrap_or_else(|e| panic!("{e}: {reply}"))),
    }
}

/// Complete replies to `request`.
fn replies(request: &Value, count: usize) -> Vec<String> {
    let outline = Outline::read(request).unwrap().unwrap();
    let mut rule = vocabulary().rule(&outline, false).unwrap();
    let mut random = Random(7);
    let mut found = Vec::new();
    for _ in 0..count * 40 {
        found.extend(write(&mut rule, &mut random, 400).map(|reply| shown(&reply)));
        if found.len() == count {
            return found;
        }
    }
    panic!("only {} of {count} replies ended", found.len());
}

fn answer(schema: Value) -> Value {
    json!({"response_format":{"type":"json_schema","json_schema":{"name":"a","strict":true,"schema":schema}}})
}

#[test]
fn a_reply_is_json_of_its_schema() {
    let schema = json!({"type":"object","additionalProperties":false,"required":["city","days"],"properties":{
        "city":{"type":"string"},"days":{"type":"array","items":{"$ref":"#/$defs/day"},"maxItems":3},
        "unit":{"enum":["c","f",null]}},
        "$defs":{"day":{"type":"object","additionalProperties":false,"required":["count"],"properties":{"count":{"type":"integer"}}}}});
    for reply in replies(&answer(schema), 60) {
        let Some(value) = parse(&reply) else { continue };
        assert!(value["city"].is_string(), "{reply}");
        let days = value["days"].as_array().unwrap();
        assert!(
            days.len() <= 3
                && days.iter().all(|day| day["count"].is_i64()
                    || day["count"].is_u64()
                    || day["count"].is_f64()),
            "{reply}"
        );
        assert!(value
            .as_object()
            .unwrap()
            .keys()
            .all(|key| ["city", "days", "unit"].contains(&key.as_str())));
        assert!(
            matches!(value.get("unit"), None | Some(Value::Null))
                || ["c", "f"].contains(&value["unit"].as_str().unwrap())
        );
    }
}

#[test]
fn a_json_object_is_any_object() {
    for reply in replies(&json!({"response_format":{"type":"json_object"}}), 60) {
        let Some(value) = parse(&reply) else { continue };
        assert!(value.is_object());
    }
}

fn tool(name: &str, parameters: Value, strict: bool) -> Value {
    json!({"type":"function","function":{"name":name,"strict":strict,"parameters":parameters}})
}

fn weather() -> Value {
    tool(
        "get_weather",
        json!({"type":"object","additionalProperties":false,"required":["city","count"],"properties":{
            "city":{"type":"string"},
            "unit":{"anyOf":[{"$ref":"#/$defs/unit"},{"type":"null"}]},
            "count":{"type":"integer"},
            "short":{"type":"string","maxLength":4,"pattern":"^[a-d\n<>/]*$"},
            "days":{"type":"array","items":{"type":"string"}}},
            "$defs":{"unit":{"enum":["celsius","7"]}}}),
        true,
    )
}

/// The calls of a reply, which holds nothing else.
fn calls(reply: &str, tools: &Value) -> Vec<Value> {
    let schema = Schema::new(tools).unwrap();
    let mut rest = reply.trim_start_matches('\n');
    let mut found = Vec::new();
    loop {
        let own = rest
            .strip_prefix("<tool_call>")
            .unwrap_or_else(|| panic!("{rest:?} in {reply:?}"));
        let (call, after) = schema
            .held(own)
            .unwrap_or_else(|| panic!("broken: {reply:?}"));
        found.push(call);
        rest = after.strip_prefix("</tool_call>").unwrap();
        if rest.is_empty() {
            return found;
        }
        rest = rest.strip_prefix('\n').unwrap();
    }
}

#[test]
fn a_required_call_has_arguments_of_its_schema() {
    let tools = json!([weather(), tool("now", Value::Null, false)]);
    let request = json!({"tools":tools,"tool_choice":"required"});
    let (mut several, mut names) = (0, [0, 0]);
    for reply in replies(&request, 80) {
        let calls = calls(&reply, &tools);
        several += usize::from(calls.len() > 1);
        for call in calls {
            let arguments = call["arguments"].as_object().unwrap();
            if call["name"] == "now" {
                names[0] += 1;
                assert!(arguments.is_empty());
                continue;
            }
            names[1] += 1;
            assert_eq!(call["name"], "get_weather");
            assert!(
                arguments["city"].is_string() && arguments["count"].is_number(),
                "{reply:?}"
            );
            assert!(arguments
                .keys()
                .all(|key| ["city", "unit", "count", "short", "days"].contains(&key.as_str())));
            if let Some(unit) = arguments.get("unit") {
                assert!(
                    [json!("celsius"), json!("7"), Value::Null].contains(unit),
                    "{reply:?}"
                );
            }
            if let Some(short) = arguments.get("short") {
                let short = short.as_str().unwrap();
                assert!(
                    short.chars().count() <= 4 && short.chars().all(|c| "abcd\n<>/".contains(c)),
                    "{reply:?}"
                );
            }
            if let Some(days) = arguments.get("days") {
                assert!(
                    days.as_array().unwrap().iter().all(Value::is_string),
                    "{reply:?}"
                );
            }
        }
    }
    assert!(several > 0 && names[0] > 0 && names[1] > 0);
}

#[test]
fn one_call_is_enough_when_one_is_asked() {
    let tools = json!([weather(), tool("now", Value::Null, false)]);
    let named = json!({"type":"function","function":{"name":"now"}});
    for (choice, parallel) in [(json!("required"), false), (named.clone(), true)] {
        let request = json!({"tools":tools,"tool_choice":choice,"parallel_tool_calls":parallel});
        for reply in replies(&request, 30) {
            let calls = calls(&reply, &tools);
            assert_eq!(calls.len(), 1);
            assert!(choice == "required" || calls[0]["name"] == "now");
        }
    }
}

/// The admitted tokens after each beginning are those of a rule that reads it alone.
#[test]
fn the_order_of_the_questions_changes_nothing() {
    let vocabulary = vocabulary();
    let request = json!({"tools":[weather()],"tool_choice":"required","response_format":{"type":"json_object"}});
    let outline = Outline::read(&request).unwrap().unwrap();
    let mut rule = vocabulary.rule(&outline, false).unwrap();
    let mut random = Random(3);
    let replies: Vec<_> = (0..200)
        .filter_map(|_| write(&mut rule, &mut random, 300))
        .take(6)
        .collect();
    assert!(replies.len() > 3);
    for _ in 0..300 {
        let reply = &replies[random.below(replies.len())];
        let mut path = reply[..random.below(reply.len() + 1)].to_vec();
        // A guess of the draft that can break the rule, and one after it.
        if random.below(2) == 0 {
            path.extend([
                random.below(COUNT as usize) as u32,
                random.below(256) as u32,
            ]);
        }
        let alone = vocabulary
            .rule(&outline, false)
            .unwrap()
            .admitted(&path)
            .unwrap();
        assert_eq!(rule.admitted(&path).unwrap(), alone, "{path:?}");
    }
}

#[test]
fn a_reply_that_breaks_the_rule_admits_nothing() {
    let outline = Outline::read(&json!({"response_format":{"type":"json_object"}}))
        .unwrap()
        .unwrap();
    let mut rule = vocabulary().rule(&outline, false).unwrap();
    let sum = |mask: Option<Vec<u32>>| listed(&mask.unwrap()).len();
    assert_eq!(sum(rule.admitted(&[b'x'.into()]).unwrap()), 0);
    assert_eq!(
        sum(rule.admitted(&[b'{'.into(), b'}'.into(), END]).unwrap()),
        0
    );
    let whole = rule.admitted(&[b'{'.into(), b'}'.into()]).unwrap().unwrap();
    assert_eq!(listed(&whole), [END]);
}

#[test]
fn the_reasoning_is_free_but_leads_to_the_answer() {
    let request = json!({"response_format":{"type":"json_object"},"tools":[weather()]});
    let outline = Outline::read(&request).unwrap().unwrap();
    let mut rule = vocabulary().rule(&outline, true).unwrap();
    let mask = rule.admitted(&[b'x'.into()]).unwrap().unwrap();
    assert!(admits(&mask, b'y'.into()) && admits(&mask, THINK_END) && admits(&mask, FIRST_WORD));
    assert!([CALL, END, OTHER_END].iter().all(|&id| !admits(&mask, id)));
    let mask = rule.admitted(&[b'x'.into(), THINK_END]).unwrap().unwrap();
    assert!(admits(&mask, b'{'.into()) && admits(&mask, b'\n'.into()) && admits(&mask, CALL));
    assert!([b'x'.into(), END, THINK_END]
        .iter()
        .all(|&id| !admits(&mask, id)));
}

#[test]
fn strict_functions_hold_only_the_calls_of_a_free_reply() {
    let request =
        json!({"tools":[weather(), tool("now", Value::Null, false)],"tool_choice":"auto"});
    let outline = Outline::read(&request).unwrap().unwrap();
    let mut rule = vocabulary().rule(&outline, true).unwrap();
    let mut reply = vec![b'x'.into()];
    assert_eq!(rule.admitted(&reply).unwrap(), None);
    reply.push(CALL);
    let mask = rule.admitted(&reply).unwrap().unwrap();
    assert!(admits(&mask, b'\n'.into()) && !admits(&mask, b'x'.into()) && !admits(&mask, END));
    reply.extend(b"\n<function=now>\n</function>\n".map(u32::from));
    let mask = rule.admitted(&reply).unwrap().unwrap();
    assert_eq!(listed(&mask), [CALL_END]);
    reply.push(CALL_END);
    assert_eq!(rule.admitted(&reply).unwrap(), None);
    // The next call starts the grammar again.
    reply.extend([b'\n'.into(), CALL, b'\n'.into()]);
    let mask = rule.admitted(&reply).unwrap().unwrap();
    assert!(admits(&mask, b'<'.into()) && !admits(&mask, b'x'.into()));
}

#[test]
fn free_requests_have_no_rule() {
    for request in [
        json!({}),
        json!({"response_format":{"type":"text"},"tools":[]}),
        json!({"tools":[tool("now", Value::Null, false)],"tool_choice":"auto"}),
        json!({"tools":[weather()],"tool_choice":"none"}),
    ] {
        assert_eq!(Outline::read(&request).unwrap(), None, "{request}");
    }
}

#[test]
fn what_no_grammar_holds_is_refused_only_when_it_is_strict() {
    let vocabulary = vocabulary();
    let ask = |request: &Value| {
        let outline = Outline::read(request)?;
        vocabulary.rule(&outline.unwrap(), false).map(drop)
    };
    let format = |strict: bool, schema: &Value| json!({"response_format":{"type":"json_schema","json_schema":{"strict":strict,"schema":schema}}});
    for schema in [
        json!({"type":"string","pattern":"(?=a)b"}),
        json!({"type":"array","uniqueItems":true}),
        json!({"type":"string","format":"made-up"}),
    ] {
        assert!(ask(&format(true, &schema)).is_err(), "{schema}");
        ask(&format(false, &schema)).unwrap();
        let call = |strict| json!({"tools":[tool("f", json!({"properties":{"x":schema}}), strict)],"tool_choice":"required"});
        assert!(ask(&call(true)).is_err(), "{schema}");
        ask(&call(false)).unwrap();
    }
    for request in [
        json!({"response_format":{"type":"grammar"}}),
        json!({"response_format":"text"}),
        json!({"response_format":{"type":"json_schema"}}),
        json!({"tool_choice":"required"}),
        json!({"tool_choice":"some","tools":[weather()]}),
        json!({"tool_choice":{"type":"function","function":{"name":"missing"}},"tools":[weather()]}),
        json!({"tool_choice":"required","tools":[tool("a>b", Value::Null, false)]}),
    ] {
        assert!(ask(&request).is_err(), "{request}");
    }
}

fn function_call(parameters: Value, strict: bool) -> Value {
    json!({"tools":[tool("f", parameters, strict)],"tool_choice":"required"})
}

/// What a strict schema says holds, or it is an error.
#[test]
fn strict_arguments_follow_the_whole_schema() {
    let defs =
        json!({"A":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}});
    for (parameters, allowed) in [
        (
            json!({"properties":{"x":{"type":["string","null"],"enum":["a","b"]}},"required":["x"]}),
            json!(["a", "b"]),
        ),
        (
            json!({"properties":{"x":{"enum":["a",null,3]}},"required":["x"]}),
            json!(["a", null]),
        ),
        (
            json!({"properties":{"x":{"type":["string","null"],"maxLength":0}},"required":["x"]}),
            json!(["", null]),
        ),
        (
            json!({"properties":{"x":{"oneOf":[{"const":"a"},{"type":"null"}]}},"required":["x"]}),
            json!(["a", null]),
        ),
    ] {
        let request = function_call(parameters, true);
        for reply in replies(&request, 20) {
            let value = &calls(&reply, &request["tools"])[0]["arguments"]["x"];
            assert!(allowed.as_array().unwrap().contains(value), "{reply:?}");
        }
    }
    let request = function_call(json!({"$ref":"#/$defs/A","$defs":defs}), true);
    for reply in replies(&request, 20) {
        assert!(calls(&reply, &request["tools"])[0]["arguments"]["x"].is_number());
    }
    let vocabulary = vocabulary();
    let refused = |parameters: Value| {
        let ask = |strict| {
            vocabulary.rule(
                &Outline::read(&function_call(parameters.clone(), strict))
                    .unwrap()
                    .unwrap(),
                false,
            )
        };
        ask(false).unwrap();
        assert!(ask(true).is_err(), "{parameters}");
    };
    for schema in [
        json!({"properties":{"a":{"type":"integer"}},"required":["a"]}),
        json!({"minimum":5}),
        json!({"anyOf":[{"type":"string"},{"type":"null"}],"maxLength":2}),
        json!({"oneOf":[{"type":"string"},{"type":"string","maxLength":2}]}),
        json!({"enum":["abc","a"],"maxLength":1}),
        json!({"type":"string","contentEncoding":"base64"}),
        json!({"type":"string","pattern":"\\bfoo"}),
        json!({"type":"string","pattern":"^a|b$"}),
        json!({"$ref":"https://example.com/a"}),
    ] {
        refused(json!({"properties":{"x":schema}}));
    }
    for parameters in [
        json!({"type":"object","properties":{"x":{"type":"string"}},"minProperties":1}),
        json!({"type":"object","additionalProperties":{"type":"string"}}),
        json!({"type":"object","properties":{},"required":["y"]}),
    ] {
        refused(parameters);
    }
}

#[test]
fn a_format_that_is_not_strict_leaves_out_what_it_cannot_hold() {
    let vocabulary = vocabulary();
    for schema in [
        json!({"type":"string","pattern":"\\bfoo"}),
        json!({"type":"object","patternProperties":{"(":{"type":"string"}}}),
        json!({"$ref":"https://example.com/a"}),
        json!({"type":"array","items":{"$ref":"#/$defs/missing"}}),
    ] {
        let format = |strict| json!({"response_format":{"type":"json_schema","json_schema":{"strict":strict,"schema":schema}}});
        let ask =
            |strict| vocabulary.rule(&Outline::read(&format(strict)).unwrap().unwrap(), false);
        assert!(ask(true).is_err(), "{schema}");
        ask(false).unwrap();
    }
}

#[test]
fn patterns_are_those_of_javascript() {
    let schema = |pattern: &str| json!({"properties":{"x":{"type":"string","pattern":pattern}},"required":["x"]});
    let vocabulary = vocabulary();
    let admits_text = |pattern: &str, value: &str| {
        let outline = Outline::read(&function_call(schema(pattern), true))
            .unwrap()
            .unwrap();
        let mut rule = vocabulary.rule(&outline, false).unwrap();
        let mut reply = vec![CALL];
        let text = format!("\n<function=f>\n<parameter=x>\n{value}\n</parameter>\n</function>\n");
        reply.extend(text.bytes().map(u32::from));
        !listed(&rule.admitted(&reply).unwrap().unwrap()).is_empty()
    };
    for (pattern, value, fits) in [
        ("^\\d+$", "12", true),
        ("^\\d+$", "\u{663}", false),
        ("^[\\d-]+$", "1-2", true),
        ("^\\w$", "é", false),
        ("^\\\\/x$", "\\/x", true),
        ("^\\/x$", "/x", true),
        ("a/b", "1a/b2", true),
        ("[$/]$", "a$", true),
    ] {
        assert_eq!(admits_text(pattern, value), fits, "{pattern} {value}");
    }
}

/// References that multiply end before they fill the memory.
#[test]
fn a_schema_that_refers_to_itself_stays_small() {
    let own = json!({"$ref":"#/$defs/a"});
    let parameters = json!({"type":"object","properties":{"x":own},"$defs":{"a":{"anyOf":[own,own,own,{"type":"string"}]}}});
    let started = std::time::Instant::now();
    for strict in [true, false] {
        let request = function_call(parameters.clone(), strict);
        Schema::new(&request["tools"]).unwrap();
        let outline = Outline::read(&request);
        assert_eq!(outline.is_err(), strict);
        if let Ok(outline) = outline {
            vocabulary().rule(&outline.unwrap(), false).unwrap();
        }
    }
    assert!(started.elapsed().as_secs() < 20);
}

/// Many references to one definition are fine, but not a copy of a large text for each.
#[test]
fn references_are_written_out_within_a_limit() {
    let names: Vec<_> = (0..250).map(|i| format!("choice-{i}")).collect();
    let many = |count: usize, definition: Value| {
        let one = json!({"$ref":"#/$defs/a"});
        let all: serde_json::Map<_, _> =
            (0..count).map(|i| (format!("p{i}"), one.clone())).collect();
        function_call(
            json!({"type":"object","properties":all,"$defs":{"a":definition}}),
            true,
        )
    };
    let request = many(40, json!({"enum":names}));
    let outline = Outline::read(&request).unwrap().unwrap();
    vocabulary().rule(&outline, false).unwrap();
    let request = many(
        400,
        json!({"type":"string","description":"x".repeat(1 << 20)}),
    );
    let error = Outline::read(&request).unwrap_err();
    assert!(error.contains("too large"), "{error}");
}

/// A request cannot change how the library reads its schema.
#[test]
fn the_options_of_the_library_stay_ours() {
    let mut schema = json!({"type":"object","additionalProperties":false,"properties":{}});
    schema["x-guidance"] = json!({"whitespace_pattern":"x+"});
    for reply in replies(&answer(schema), 10) {
        assert_eq!(serde_json::from_str::<Value>(&reply).unwrap(), json!({}));
    }
}
