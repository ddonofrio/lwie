use lwie_module_api::Result;
use serde::Deserialize;
use serde_json::{json, Value};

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
    ]
    .map(|s| serde_json::from_str(s).expect("bundled model profile"))
    .into()
}

fn generation_help(name: &str) -> Result<&'static str> {
    Ok(match name {
        "enable_thinking" => "Use the reasoning template (true or false)",
        "temperature" => "Sampling temperature, 0 selects greedy generation",
        "top_k" => "Candidate count, 1 to 128 including the penalty window",
        "top_p" => "Cumulative probability cutoff, 0 to 1",
        "min_p" => "Minimum relative probability, 0 to 1",
        "presence_penalty" => "Nonnegative penalty per distinct token",
        "frequency_penalty" => "Nonnegative penalty per prior occurrence",
        "repeat_penalty" => "Repetition factor, 1 or greater",
        "penalty_last_n" => "Penalty window, 0 to 64 tokens",
        "seed" => "Unsigned sampling seed",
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
        values[name] = def["default"].clone();
        sources[name] = json!("module");
    }
    for (name, value) in profile
        .settings
        .as_object()
        .ok_or("Expected profile options")?
    {
        if options.get(name).is_some() {
            return Err(format!("Duplicate setting {name}"));
        }
        options[name] = json!({"owner":"profile","scope":"request","default":value,"help":generation_help(name)?});
        values[name] = value.clone();
        sources[name] = json!("profile");
    }
    validate(&values)?;
    Ok(
        json!({"settings":values,"options":options,"sources":sources,
        "profile":profile.id,"model":profile.model,"template":profile.template,"documentation":profile.source,
        "module":manifest["id"],"version":manifest["version"],"hardware":manifest["hardware"],"features":manifest["features"]}),
    )
}

pub(crate) fn apply(config: &mut Value, changes: &Value, scope: &str) -> Result<()> {
    for (name, value) in changes.as_object().ok_or("Expected a settings object")? {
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
    validate(&config["settings"])
}

fn validate(v: &Value) -> Result<()> {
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
        if n < 0.
            || n > f32::MAX as f64
            || (matches!(name, "top_p" | "min_p") && n > 1.)
            || (name == "repeat_penalty" && n < 1.)
        {
            return Err(format!("Invalid {name}. {}", generation_help(name)?));
        }
    }
    for (k, min, max) in [
        ("max_tokens", 1, u32::MAX as u64),
        ("seed", 0, u64::MAX),
        ("top_k", 1, 128),
        ("penalty_last_n", 0, 64),
    ] {
        if !v[k].as_u64().is_some_and(|n| (min..=max).contains(&n)) {
            return Err(format!("Set {k} between {min} and {max}"));
        }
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
