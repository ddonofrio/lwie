use lwie_module_api::{Counter, Domain, Emit, Fault, Module, Range, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};

/// The standalone head's file name beside the model.
const HEAD_FILE: &str = "nextn-only.gguf";

#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
mod delivery;
pub mod embeddings;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
mod source;
pub mod template;
pub mod tools;

#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    mtp_head: String,
    context: usize,
    prefill: String,
    prefill_attention: String,
    prefill_width: usize,
    prefill_shared_blocks: usize,
    chunked_reader: String,
    attention: String,
    attention_matrix: String,
    kv_sharing: String,
    prefix_snapshots: usize,
}

/// The numeric settings. Their help names the same numbers.
const NUMBERS: [(&str, Domain); 3] = [
    ("context", Domain::new(Range::Whole(2, 262_144))),
    ("prefill_shared_blocks", Domain::new(Range::Whole(0, 16))),
    ("prefix_snapshots", Domain::new(Range::Whole(0, 8))),
];

fn options() -> Value {
    let mut options = json!({
        "context":{"default":102400,"scope":"load","help":"Context capacity in tokens (2 to 262144)"},
        "mtp_head":{"default":"auto","choices":["auto","off","PATH"],"scope":"load","help":"Prediction head: auto (nextn-only.gguf beside the model), off, or a GGUF path"},
        "prefill":{"default":"fp16","enum":["fp16","hybrid","blocked","scalar"],"scope":"load","help":"Prompt processing: fp16, hybrid, blocked or scalar"},
        "prefill_width":{"default":0,"enum":[0,1024,2048,4096],"scope":"load","help":"Wide prompt block in tokens: 0 selects automatically, or 1024, 2048, 4096"},
        "prefill_shared_blocks":{"default":0,"scope":"load","help":"FP16 prompt blocks per weight expansion: 0 selects automatically, 1 turns sharing off, up to 16. More blocks save time and use more memory while a prompt runs"},
        "chunked_reader":{"default":"auto","enum":["auto","split","serial"],"scope":"session","help":"Chunked attention reader: auto, split or serial"},
        "prefill_attention":{"default":"auto","choices":["auto","auto:N","query","block"],"threshold_minimum":1,"scope":"session","help":"Prompt attention: auto, auto:N, query or block"},
        "attention":{"default":"chunked","enum":["chunked","legacy"],"scope":"session","help":"Decode attention: chunked or legacy"},
        "attention_matrix":{"default":"auto","choices":["auto","lanes:N","from:N","always","off"],"threshold_minimum":1,"scope":"session","help":"Matrix reader: auto, lanes:N, from:N, always or off"},
        "kv_sharing":{"default":"auto","choices":["auto","auto:N","always","off"],"threshold_minimum":1,"scope":"session","help":"Legacy K/V reader: auto, auto:N, always or off"},
        "prefix_snapshots":{"default":3,"scope":"session","help":"Copies of the recurrent state (about 53 MB each) kept so that the next prompt resumes after a shared prefix: 0 to 8, 0 processes every prompt in full"}
    });
    for (name, domain) in NUMBERS {
        options[name]
            .as_object_mut()
            .unwrap()
            .extend(domain.describe());
    }
    options
}

fn settings(v: &Value) -> std::result::Result<Settings, String> {
    let mut defaults = options();
    for x in defaults.as_object_mut().unwrap().values_mut() {
        *x = x["default"].take();
    }
    for (key, value) in v.as_object().ok_or("Expected module settings")? {
        defaults[key] = value.clone();
    }
    let invalid = |name: &str| {
        let help = &options()[name]["help"];
        Err(format!(
            "Invalid {name}. {}",
            help.as_str().unwrap_or_default()
        ))
    };
    for (name, domain) in NUMBERS {
        if !domain.admits(&defaults[name]) {
            return invalid(name);
        }
    }
    let s: Settings = serde_json::from_value(defaults).map_err(|e| e.to_string())?;
    if s.mtp_head.is_empty() {
        return Err("Use auto, off or a GGUF path for mtp_head".into());
    }
    if !matches!(s.prefill.as_str(), "fp16" | "hybrid" | "blocked" | "scalar") {
        return Err("Choose fp16, hybrid, blocked or scalar prefill".into());
    }
    if !matches!(s.attention.as_str(), "chunked" | "legacy") {
        return Err("Choose chunked or legacy attention".into());
    }
    if !matches!(s.chunked_reader.as_str(), "auto" | "serial" | "split") {
        return Err("Use auto, serial or split for chunked_reader".into());
    }
    if !matches!(s.prefill_width, 0 | 1024 | 2048 | 4096) {
        return Err("Use 0, 1024, 2048 or 4096 for prefill_width".into());
    }
    let threshold = |s: &str, prefix: &str| {
        s.strip_prefix(prefix)
            .and_then(|n| n.parse::<std::num::NonZeroU32>().ok())
            .is_some()
    };
    for (name, v, choices, prefixes) in [
        (
            "kv_sharing",
            s.kv_sharing.as_str(),
            &["auto", "always", "off"][..],
            &["auto:"][..],
        ),
        (
            "attention_matrix",
            &s.attention_matrix,
            &["auto", "always", "off"],
            &["lanes:", "from:"],
        ),
        (
            "prefill_attention",
            &s.prefill_attention,
            &["auto", "block", "query"],
            &["auto:"],
        ),
    ] {
        if !(choices.contains(&v) || prefixes.iter().any(|p| threshold(v, p))) {
            return invalid(name);
        }
    }
    Ok(s)
}

/// The head beside the model, as named or behind a symbolic link, or inside its folder.
fn neighbor(model: &Path) -> Option<PathBuf> {
    if model.is_dir() {
        return Some(model.join(HEAD_FILE)).filter(|p| p.is_file());
    }
    [Some(model.to_owned()), model.canonicalize().ok()]
        .into_iter()
        .flatten()
        .filter_map(|p| Some(p.parent()?.join(HEAD_FILE)))
        .find(|p| p.is_file())
}

/// Follows the `mtp_head` setting: the head's file, or why there is none.
/// A named file has to open.
fn find_head(model: &Path, setting: &str) -> io::Result<std::result::Result<PathBuf, String>> {
    Ok(match setting {
        "off" => Err("Disabled by mtp_head=off".into()),
        "auto" => neighbor(model).ok_or_else(|| format!("Place {HEAD_FILE} beside the model")),
        named => {
            File::open(named)
                .map_err(|e| io::Error::new(e.kind(), format!("Prediction head {named}: {e}")))?;
            Ok(named.into())
        }
    })
}

fn check_template(template: &str) -> Result<()> {
    if !matches!(template, "qwen35" | "qwen35-merged-system") {
        return Err(Fault::invalid("Select a supported Qwen3.5 chat template"));
    }
    Ok(())
}

struct Qwen {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    state: metal::State,
}

impl Module for Qwen {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    type Prepared = metal::Prepared;
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    type Prepared = ();
    fn describe() -> Value {
        json!({"id":"apple-m5-pro/qwen3.5","hardware":"Apple M5 Pro","architecture":"qwen35",
            "version":env!("CARGO_PKG_VERSION"),"options":options(),
            "embeddings":{"dimensions":embeddings::DIMENSIONS,"pooling":[embeddings::POOLING]},
            "features":["kv-fp16","vocab-prune","split-ffn","ffn-down-tile","recurrent-gates-fused","attention-matrix","kv-shared","prefill-fp16","prefix-reuse","declared-output"]})
    }
    fn probe(path: &str) -> Result<Value> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            metal::probe(path).map_err(Fault::invalid)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            Err(Fault::invalid(format!(
                "{path} requires Apple M5 Pro on macOS"
            )))
        }
    }
    fn prepare(
        path: &str,
        options: &Value,
        template: &str,
        generation: &Value,
    ) -> Result<Self::Prepared> {
        check_template(template)?;
        let s = settings(options).map_err(Fault::invalid)?;
        let head = find_head(Path::new(path), &s.mtp_head).map_err(Fault::invalid)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            metal::sampling(generation)?;
            // The caller named the files and the sizes, so what is wrong with them is a refusal.
            metal::Prepared::new(path, s, head).map_err(Fault::invalid)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (head, generation);
            Err(Fault::invalid(format!(
                "{path} requires Apple M5 Pro on macOS"
            )))
        }
    }
    fn load(prepared: Self::Prepared) -> Result<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let state = metal::State::open(prepared)?;
            Ok(Self { state })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let () = prepared;
            Err(Fault::internal("Run this module on Apple M5 Pro"))
        }
    }
    fn status(&self) -> Value {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.state.status()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            Value::Null
        }
    }
    fn check(&self, req: &Value) -> Result<()> {
        settings(&req["module"]).map_err(Fault::invalid)?;
        // The sampler is in the compute library, which only the device builds.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        metal::sampling(&req["generation"])?;
        Ok(())
    }
    fn run(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        let s = settings(&req["module"]).map_err(Fault::invalid)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.state.run(&s, req, ids, emit)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (s, ids, emit);
            Err(Fault::internal("Run this module on Apple M5 Pro"))
        }
    }
    fn embed(&mut self, req: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        let s = settings(&req["module"]).map_err(Fault::invalid)?;
        let inputs = embeddings::inputs(req, ids)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.state.embed(&s, &inputs, emit)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            let _ = (s, inputs, emit);
            Err(Fault::internal("Run this module on Apple M5 Pro"))
        }
    }
    fn counter(path: &str, template: &str) -> Result<Counter> {
        check_template(template)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let text = metal::Text::open(path).map_err(Fault::invalid)?;
            Ok(Box::new(move |request| {
                let (ids, _) = text.tokenize(request)?;
                Ok(ids.len())
            }))
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            Err(Fault::internal(format!(
                "{path} requires Apple M5 Pro on macOS"
            )))
        }
    }
}
lwie_module_api::export_module!(Qwen);
#[cfg(test)]
mod tests {
    use super::*;
    use lwie_module_api::Module;
    use serde_json::json;

    #[test]
    fn each_model_selects_its_own_reader_and_width() {
        let defaults = settings(&json!({})).unwrap();
        assert_eq!(defaults.chunked_reader, "auto");
        assert_eq!(defaults.prefill_width, 0);
        assert_eq!(defaults.prefill_shared_blocks, 0);
        assert!(settings(&json!({"prefill_shared_blocks":17})).is_err());
        assert_eq!(defaults.mtp_head, "auto");
        assert!(settings(&json!({"mtp_head":""})).is_err());
        for n in [1024, 2048, 4096] {
            let fixed = settings(&json!({"chunked_reader":"serial","prefill_width":n})).unwrap();
            assert_eq!(fixed.prefill_width, n);
        }
        assert!(settings(&json!({"prefill_width":1100})).is_err());
        assert!(settings(&json!({"chunked_reader":"unknown"})).is_err());
    }
    // Windows lets only some accounts create a link.
    #[cfg(unix)]
    #[test]
    fn the_head_is_found_beside_the_model_and_behind_a_link() {
        let dir = std::env::temp_dir().join(format!("lwie-head-{}", std::process::id()));
        let (store, links) = (dir.join("store"), dir.join("links"));
        std::fs::create_dir_all(&store).unwrap();
        std::fs::create_dir_all(&links).unwrap();
        std::fs::write(store.join("model.gguf"), b"").unwrap();
        let link = links.join("model.gguf");
        std::os::unix::fs::symlink(store.join("model.gguf"), &link).unwrap();
        assert_eq!(neighbor(&link), None);
        std::fs::write(store.join(HEAD_FILE), b"").unwrap();
        let real = store.canonicalize().unwrap().join(HEAD_FILE);
        assert_eq!(neighbor(&link), Some(real));
        std::fs::write(links.join(HEAD_FILE), b"").unwrap();
        assert_eq!(neighbor(&link), Some(links.join(HEAD_FILE)));
        // A folder of safetensors holds its own head.
        std::fs::remove_file(store.join(HEAD_FILE)).unwrap();
        assert_eq!(neighbor(&links), Some(links.join(HEAD_FILE)));
        assert_eq!(neighbor(&store), None);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn the_setting_chooses_the_head() {
        let folder = std::env::temp_dir().join(format!("lwie-qwen35-head-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (model, head) = (folder.join("model.gguf"), folder.join(HEAD_FILE));
        let find = |setting: &str| find_head(&model, setting).unwrap();
        assert_eq!(find("off"), Err("Disabled by mtp_head=off".into()));
        assert_eq!(
            find("auto"),
            Err("Place nextn-only.gguf beside the model".into())
        );
        std::fs::write(&head, "").unwrap();
        assert_eq!(find("auto"), Ok(head.clone()));
        assert_eq!(find(head.to_str().unwrap()), Ok(head));
        std::fs::remove_dir_all(&folder).unwrap();
    }
    /// The host still holds its current model when it sends this operation.
    #[test]
    fn a_named_head_that_is_missing_is_refused_by_the_validation() {
        // SAFETY: the entry is linked into this test and outlives the instance.
        let mut module = unsafe { lwie_module_api::Instance::new(lwie_module_v1) };
        let request = json!({"op":"validate","path":"model.gguf","template":"qwen35",
            "settings":{"mtp_head":"missing-head.gguf"}});
        let error = module.control(&request).unwrap_err();
        assert!(error.message.contains("missing-head.gguf"), "{error}");
        assert_eq!(error.kind, lwie_module_api::FaultKind::Invalid);
        assert!(module.control(&json!({"op":"load"})).is_err());
    }
    #[test]
    fn every_number_is_accepted_as_described() {
        let mut count = 0;
        for (name, option) in Qwen::describe()["options"].as_object().unwrap() {
            let bound = |key: &str| option[key].as_u64();
            let (Some(least), Some(most)) = (bound("minimum"), bound("maximum")) else {
                continue;
            };
            count += 1;
            // Both ends, one step outside, what turns the setting off and the gap after it.
            let off = bound("disabled");
            let mut tried = vec![json!(-1), json!(0.5), json!(0)];
            tried.extend(
                [least.saturating_sub(1), least, least + 1, most, most + 1].map(|n| json!(n)),
            );
            tried.extend(off.into_iter().flat_map(|n| [json!(n), json!(n + 1)]));
            for value in tried {
                let number = value.as_u64();
                let inside = number.is_some_and(|n| (least..=most).contains(&n));
                let stated = inside || off.is_some() && number == off;
                assert_eq!(
                    settings(&json!({name:value})).is_ok(),
                    stated,
                    "{name} {value}"
                );
            }
        }
        assert_eq!(count, 3);
    }
    #[test]
    fn only_execution_defaults_live_here() {
        let d = Qwen::describe();
        assert_eq!(d["hardware"], "Apple M5 Pro");
        assert_eq!(d["options"]["context"]["default"], 102400);
        assert!(d["options"].get("temperature").is_none());
        assert_eq!(
            d["embeddings"],
            json!({"dimensions":4096,"pooling":["last"]})
        );
    }
    #[test]
    fn tuning_ranges_and_unsupported_combinations_are_checked_before_load() {
        assert!(settings(&json!({"context":0})).is_err());
        assert!(settings(&json!({"attention_matrix":"from:0"})).is_err());
        assert!(settings(
            &json!({"kv_sharing":"auto:2048","attention":"legacy","attention_matrix":"off"})
        )
        .is_ok());
        assert!(settings(&json!({"typo":1})).is_err());
        assert_eq!(settings(&json!({})).unwrap().prefix_snapshots, 3);
        assert!(settings(&json!({"prefix_snapshots":0})).is_ok());
        assert!(settings(&json!({"prefix_snapshots":9})).is_err());
    }
}
