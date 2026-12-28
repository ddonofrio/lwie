use lwie_module_api::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use std::hash::{BuildHasher, Hasher, RandomState};

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub id: String,
    pub model: String,
    pub architecture: String,
    pub header_sha256: String,
    pub template: String,
    pub source: String,
    pub settings: Value,
}

pub fn profiles() -> Vec<Profile> {
    [
        include_str!("../../profiles/omnicoder-9b.json"),
        include_str!("../../profiles/qwen3.5-9b.json"),
        include_str!("../../profiles/qwen4-35b-a3b.json"),
    ]
    .map(|s| serde_json::from_str(s).expect("bundled model profile"))
    .into()
}

fn generation_help(name: &str) -> Result<&'static str> {
    Ok(match name {
        "enable_thinking" => "Use the reasoning template (true or false)",
        "temperature" => "Sampling temperature, 0 selects greedy generation",
        "top_k" => "Candidate count, 1 to 128 including the penalty window. A module with the feature any-top-k takes any number, and 0 or -1 for the whole vocabulary",
        "top_p" => "Cumulative probability cutoff, 0 to 1",
        "min_p" => "Minimum relative probability, 0 to 1",
        "presence_penalty" => "Penalty per distinct token. 0 or more, or -2 to 2 with the feature text-penalties",
        "frequency_penalty" => "Penalty per prior occurrence. 0 or more, or -2 to 2 with the feature text-penalties",
        "repeat_penalty" => "Repetition factor. 1 or greater, or above 0 with the feature text-penalties",
        "penalty_last_n" => "Penalty window, 0 to 64 tokens. A module with the feature text-penalties has none",
        "seed" => "Sampling seed. -1 draws a new one for each request, and other negative numbers count modulo 2^64. Without one each request draws its own, where the profile sets none",
        "max_tokens" => "Maximum output length in tokens",
        _ => return Err(format!("Unknown generation setting {name}")),
    })
}

pub(crate) fn configuration(manifest: &Value, profile: &Profile) -> Result<Value> {
    let mut options = manifest["options"].clone();
    let mut values = json!({});
    let mut sources = json!({});
    for (name, def) in options
        .as_object_mut()
        .ok_or("Expected a module option map")?
    {
        if def.get("default").is_none() {
            return Err(format!("Missing default for {name}"));
        }
        def["owner"] = json!("module");
        if def.get("type").is_none() {
            def["type"] = json!(match &def["default"] {
                Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
                Value::Number(_) => "number",
                Value::Bool(_) => "boolean",
                Value::String(_) => "string",
                Value::Object(_) => "object",
                Value::Array(_) => "array",
                Value::Null => return Err(format!("Supply a type for {name}")),
            });
        }
        values[name] = def["default"].clone();
        sources[name] = json!("module");
    }
    let mut own = profile
        .settings
        .as_object()
        .ok_or("Expected profile options")?
        .clone();
    // A profile that names no seed leaves the choice to the module, for each request.
    own.entry("seed").or_insert(Value::Null);
    for (name, value) in &own {
        if options.get(name).is_some() {
            return Err(format!("Duplicate setting {name}"));
        }
        options[name] = json!({"owner":"profile","scope":"request","default":value,"help":generation_help(name)?});
        let constraints = match name.as_str() {
            "enable_thinking" => json!({"type":"boolean"}),
            "top_k" => json!({"type":"integer","minimum":1,"maximum":128}),
            "penalty_last_n" => json!({"type":"integer","minimum":0,"maximum":64}),
            "seed" => json!({"type":"integer","minimum":0,"maximum":u64::MAX}),
            "max_tokens" => json!({"type":"integer","minimum":1,"maximum":u32::MAX}),
            "top_p" | "min_p" => json!({"type":"number","minimum":0,"maximum":1}),
            "repeat_penalty" => json!({"type":"number","minimum":1,"maximum":f32::MAX}),
            _ => json!({"type":"number","minimum":0,"maximum":f32::MAX}),
        };
        for (k, v) in constraints.as_object().unwrap() {
            options[name][k] = v.clone();
        }
        values[name] = value.clone();
        sources[name] = json!("profile");
    }
    let limits = Limits::of(own["seed"].is_null(), &manifest["features"]);
    if limits.any_top_k {
        options["top_k"]["minimum"] = json!(0);
        options["top_k"]["maximum"] = json!(u32::MAX);
    }
    if limits.text_penalties {
        for name in ["presence_penalty", "frequency_penalty"] {
            (options[name]["minimum"], options[name]["maximum"]) = (json!(-2), json!(2));
        }
        options["repeat_penalty"]["minimum"] = json!(0);
    }
    validate(&values, &limits)?;
    Ok(
        json!({"settings":values,"options":options,"sources":sources,
        "profile":profile.id,"model":profile.model,"template":profile.template,"documentation":profile.source,
        "module":manifest["id"],"version":manifest["version"],"hardware":manifest["hardware"],"features":manifest["features"],
        "embeddings":manifest["embeddings"]}),
    )
}

/// What the settings of a request may say, beside what every module takes.
struct Limits {
    /// No seed is needed, because the profile names none.
    open: bool,
    /// The sampler can keep any number of tokens.
    any_top_k: bool,
    /// The penalties count the whole text without a window, and can favor a token too.
    text_penalties: bool,
}

impl Limits {
    fn of(open: bool, features: &Value) -> Self {
        let has = |feature: &str| {
            let list = features.as_array();
            list.is_some_and(|list| list.iter().any(|name| name == feature))
        };
        Self {
            open,
            any_top_k: has("any-top-k"),
            text_penalties: has("text-penalties"),
        }
    }
}

/// The value that a setting keeps for what an application may write: -1 for the whole
/// vocabulary, and negative seeds. `open` allows settings without a seed.
fn normal(name: &str, value: &Value, open: bool) -> Value {
    match (name, value.as_i64()) {
        ("top_k", Some(-1)) => json!(0),
        ("seed", Some(-1)) if open => Value::Null,
        // A hasher of the standard library starts from random keys.
        ("seed", Some(-1)) => json!(RandomState::new().build_hasher().finish()),
        ("seed", Some(seed @ ..0)) => json!(seed as u64),
        _ => value.clone(),
    }
}

pub(crate) fn apply(config: &mut Value, changes: &Value, scope: &str) -> Result<()> {
    let open = config["options"]["seed"]["default"].is_null();
    for (name, value) in changes.as_object().ok_or("Expected a settings object")? {
        let value = &normal(name, value, open);
        let opt = config["options"]
            .get(name)
            .ok_or_else(|| format!("Unknown setting {name}"))?;
        if scope != "load" && opt["scope"] == "load" && config["settings"][name] != *value {
            return Err(format!("{name} requires a new load"));
        }
        if scope == "request" && opt["scope"] != "request" {
            return Err(format!("Set {name} at session level"));
        }
        config["settings"][name] = value.clone();
        config["sources"][name] = json!(scope);
    }
    validate(&config["settings"], &Limits::of(open, &config["features"]))
}

fn validate(v: &Value, limits: &Limits) -> Result<()> {
    for name in [
        "temperature",
        "top_p",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "repeat_penalty",
    ] {
        let n = v[name]
            .as_f64()
            .ok_or_else(|| format!("{name} expects a number"))?;
        let allowed = match name {
            "top_p" | "min_p" => (0. ..=1.).contains(&n),
            "presence_penalty" | "frequency_penalty" if limits.text_penalties => {
                (-2. ..=2.).contains(&n)
            }
            "repeat_penalty" if limits.text_penalties => n > 0. && n <= f32::MAX as f64,
            "repeat_penalty" => (1. ..=f32::MAX as f64).contains(&n),
            _ => (0. ..=f32::MAX as f64).contains(&n),
        };
        if !allowed {
            return Err(format!("Invalid {name}. {}", generation_help(name)?));
        }
    }
    let (least, most) = if limits.any_top_k {
        (0, u32::MAX.into())
    } else {
        (1, 128)
    };
    for (k, min, max) in [
        ("max_tokens", 1, u32::MAX as u64),
        ("seed", 0, u64::MAX),
        ("top_k", least, most),
        ("penalty_last_n", 0, 64),
    ] {
        if v[k].is_null()
            && (k == "seed" && limits.open || k == "penalty_last_n" && limits.text_penalties)
        {
            continue;
        }
        if !v[k].as_u64().is_some_and(|n| (min..=max).contains(&n)) {
            return Err(format!("Set {k} between {min} and {max}"));
        }
    }
    let penalized = v["presence_penalty"].as_f64().unwrap() > 0.0
        || v["frequency_penalty"].as_f64().unwrap() > 0.0
        || v["repeat_penalty"].as_f64().unwrap() > 1.0;
    if penalized
        && !limits.text_penalties
        && v["top_k"].as_u64().unwrap() + v["penalty_last_n"].as_u64().unwrap() > 128
    {
        return Err("Use top_k plus penalty_last_n of at most 128 with penalties".into());
    }
    if !v["enable_thinking"].is_boolean() {
        return Err("Use true or false for enable_thinking".into());
    }
    Ok(())
}

pub(crate) fn select(config: &Value, owner: &str) -> Value {
    let mut out = json!({});
    for (k, option) in config["options"].as_object().unwrap() {
        if option["owner"] == owner {
            out[k] = config["settings"][k].clone();
        }
    }
    out
}
