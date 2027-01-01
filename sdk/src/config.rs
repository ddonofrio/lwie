use lwie_module_api::{Domain, Range};
use serde::Deserialize;
use serde_json::{json, Value};

/// Everything here refuses a setting, so its text is enough. `Engine` adds the kind.
type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub id: String,
    pub model: String,
    pub architecture: String,
    pub header_sha256: String,
    /// Fingerprints of the same model in other formats.
    #[serde(default)]
    pub checkpoints: Vec<String>,
    pub template: String,
    pub source: String,
    pub settings: Value,
}

impl Profile {
    /// Whether the profile is for the model with this fingerprint.
    pub(crate) fn matches(&self, fingerprint: &Value) -> bool {
        *fingerprint == self.header_sha256 || self.checkpoints.iter().any(|f| fingerprint == f)
    }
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
        "seed" => "Sampling seed. -1 or null draws a new one for each request, and other negative numbers count modulo 2^64",
        "max_tokens" => "Maximum output length in tokens, 1 or more",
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
    // A profile that names no seed leaves the draw to the module, for each request.
    own.entry("seed").or_insert(Value::Null);
    let limits = Limits::of(&manifest["features"]);
    let domains = domains(&limits);
    for (name, value) in &own {
        if options.get(name).is_some() {
            return Err(format!("Duplicate setting {name}"));
        }
        options[name] = json!({"owner":"profile","scope":"request","default":value,"help":generation_help(name)?});
        let option = options[name].as_object_mut().unwrap();
        match domains.iter().find(|(known, _)| known == name) {
            Some((_, domain)) => option.extend(domain.describe()),
            None => option.extend([("type".into(), json!("boolean"))]),
        }
        values[name] = value.clone();
        sources[name] = json!("profile");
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
    /// The sampler can keep any number of tokens.
    any_top_k: bool,
    /// The penalties count the whole text without a window, and can favor a token too.
    text_penalties: bool,
}

impl Limits {
    fn of(features: &Value) -> Self {
        let has = |feature: &str| {
            let list = features.as_array();
            list.is_some_and(|list| list.iter().any(|name| name == feature))
        };
        Self {
            any_top_k: has("any-top-k"),
            text_penalties: has("text-penalties"),
        }
    }
}

/// The value that a setting keeps for what an application may write: -1 for the whole
/// vocabulary, and negative seeds. Null stands for a new seed in each request: a setting
/// keeps that choice, and only a generation draws the number.
fn normal(name: &str, value: &Value) -> Value {
    match (name, value.as_i64()) {
        ("top_k", Some(-1)) => json!(0),
        ("seed", Some(-1)) => Value::Null,
        ("seed", Some(seed @ ..0)) => json!(seed as u64),
        _ => value.clone(),
    }
}

pub(crate) fn apply(config: &mut Value, changes: &Value, scope: &str) -> Result<()> {
    for (name, value) in changes.as_object().ok_or("Expected a settings object")? {
        let value = &normal(name, value);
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
    validate(&config["settings"], &Limits::of(&config["features"]))
}

/// Every generation setting that is a number.
fn domains(limits: &Limits) -> [(&'static str, Domain); 10] {
    let whole = |low, high| Domain::new(Range::Whole(low, high));
    let real = |low, high| Domain::new(Range::Real(low, high));
    let most = f64::from(f32::MAX);
    let (penalty, repeat) = if limits.text_penalties {
        let above_zero = Domain {
            exclusive_minimum: true,
            ..real(0., most)
        };
        (real(-2., 2.), above_zero)
    } else {
        (real(0., most), real(1., most))
    };
    let top_k = if limits.any_top_k {
        whole(0, u32::MAX.into())
    } else {
        whole(1, 128)
    };
    [
        ("temperature", real(0., most)),
        ("top_p", real(0., 1.)),
        ("min_p", real(0., 1.)),
        ("presence_penalty", penalty),
        ("frequency_penalty", penalty),
        ("repeat_penalty", repeat),
        ("max_tokens", whole(1, u32::MAX.into())),
        (
            "seed",
            Domain {
                nullable: true,
                ..whole(0, u64::MAX)
            },
        ),
        ("top_k", top_k),
        (
            "penalty_last_n",
            Domain {
                nullable: limits.text_penalties,
                ..whole(0, 64)
            },
        ),
    ]
}

fn validate(v: &Value, limits: &Limits) -> Result<()> {
    for (name, domain) in domains(limits) {
        if !domain.admits(&v[name]) {
            return Err(format!("Invalid {name}. {}", generation_help(name)?));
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

/// Whether each generation needs a new seed from the SDK. Where the profile names none,
/// the module draws it.
pub(crate) fn draws_seed(config: &Value) -> bool {
    config["settings"]["seed"].is_null() && !config["options"]["seed"]["default"].is_null()
}

/// The generation settings for a module. `drawn` is the seed of a generation that needs a
/// new one. A check has none and shows the seed of the profile in its place.
pub(crate) fn generation(config: &Value, drawn: Option<u64>) -> Value {
    let mut settings = select(config, "profile");
    if draws_seed(config) {
        settings["seed"] = match drawn {
            Some(seed) => json!(seed),
            None => config["options"]["seed"]["default"].clone(),
        };
    }
    settings
}
