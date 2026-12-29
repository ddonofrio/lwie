use compute::{
    dense, draft,
    gguf::{self, Directory, ARCHITECTURE},
    memory::{self, Limits, Parts, Plan},
    prefix, qwen4,
    speculation::{LONGEST, SHORTEST},
    tokenizer::Tokenizer,
};
use generate::Loaded;
use lwie_module_api::{Counter, Domain, Emit, Fault, Module, Range, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use serve::{Grammars, Sampling};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

pub mod delivery;
pub mod generate;
pub mod prompt;
pub mod serve;

/// The only conversation format of the module (`../../prompt.md`).
const TEMPLATE: &str = "qwen4";

/// The folder that `auto` loads from the directory of the model.
const DRAFT_FOLDER: &str = "dflash2";
/// Copied guesses gain on a reply that repeats its text, and leave others as they are
/// (QWEN4-53).
const LOOKUP: usize = 3;
/// No Mac has more memory than this, and no sum of the plan's sizes overflows.
const LARGEST: u64 = 1 << 40;

/// The numeric settings. Their help names the same numbers.
const NUMBERS: [(&str, Domain); 6] = [
    ("context", Domain::new(Range::Whole(2, 1_048_576))),
    ("memory_ceiling", Domain::new(Range::Whole(1, LARGEST))),
    ("short_saving", Domain::new(Range::Whole(0, LARGEST))),
    ("image_reserve", Domain::new(Range::Whole(0, LARGEST))),
    (
        "prefix_snapshots",
        Domain::new(Range::Whole(0, prefix::MOST_COPIES as u64)),
    ),
    (
        "lookup",
        Domain {
            disabled: Some(0),
            ..Domain::new(Range::Whole(SHORTEST as u64, LONGEST as u64))
        },
    ),
];

fn options() -> Value {
    let mut options = json!({
        "context":{"default":memory::CONTEXT,"scope":"load","help":"Context capacity in tokens (2 to 1048576)"},
        "memory_ceiling":{"default":memory::CEILING,"scope":"load","help":"Bytes that the process stays under (1 to 1099511627776). Experts take what the other parts leave"},
        "short_saving":{"default":memory::SHORT_SAVING,"scope":"load","help":"Bytes under memory_ceiling that stay unused on contexts of up to 12288 tokens (0 to 1099511627776). Longer ones take them for keys and values"},
        "stream_embedding":{"default":true,"scope":"load","help":"Read the rows of the token embedding from the file, and so hold 0.34 GB less"},
        "stream_draft":{"default":true,"scope":"load","help":"Read the rows of the draft's two tables from their file, and so hold 0.24 GB less"},
        "image_reserve":{"default":memory::IMAGE_RESERVE,"scope":"load","help":"Bytes left empty for an image model (0 to 1099511627776)"},
        "draft":{"default":"auto","choices":["auto","off","PATH"],"scope":"load","help":"Draft model: auto (the folder dflash2 beside the model), off, or a folder"},
        "prefix_snapshots":{"default":prefix::COPIES,"scope":"load","help":"Copies of the recurrent state (66 MB each) that let a prompt start after the part it shares with the last one: 0 to 8. 0 reads every prompt from its start"},
        "expert_uses":{"default":"auto","choices":["auto","off","PATH"],"scope":"load","help":"File that remembers which experts earlier replies used, to load those first: auto (in the directory of the service), off, or a path"},
        "lookup":{"default":LOOKUP,"scope":"load","help":"Tokens that have to repeat before their continuation in the text is a guess too (3 to 64). 0 copies none"}
    });
    for (name, domain) in NUMBERS {
        options[name]
            .as_object_mut()
            .unwrap()
            .extend(domain.describe());
    }
    options
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Settings {
    context: u64,
    memory_ceiling: u64,
    short_saving: u64,
    stream_embedding: bool,
    stream_draft: bool,
    image_reserve: u64,
    draft: String,
    prefix_snapshots: usize,
    expert_uses: String,
    lookup: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            context: memory::CONTEXT,
            memory_ceiling: memory::CEILING,
            short_saving: memory::SHORT_SAVING,
            stream_embedding: true,
            stream_draft: true,
            image_reserve: memory::IMAGE_RESERVE,
            draft: "auto".into(),
            prefix_snapshots: prefix::COPIES,
            expert_uses: "auto".into(),
            lookup: LOOKUP,
        }
    }
}

impl Settings {
    fn read(settings: &Value) -> std::result::Result<Self, String> {
        if !settings.is_object() {
            return Err("Expected module settings".into());
        }
        for (name, domain) in NUMBERS {
            if settings
                .get(name)
                .is_some_and(|value| !domain.admits(value))
            {
                let options = options();
                let help = options[name]["help"].as_str().unwrap_or_default();
                return Err(format!("Invalid {name}. {help}"));
            }
        }
        let read: Self = serde_json::from_value(settings.clone())
            .map_err(|e| format!("Module settings: {e}"))?;
        if read.draft.is_empty() {
            return Err("Use auto, off or a folder for draft".into());
        }
        if read.expert_uses.is_empty() {
            return Err("Use auto, off or a file for expert_uses".into());
        }
        Ok(read)
    }

    fn limits(&self) -> Limits {
        Limits {
            ceiling: self.memory_ceiling,
            short_saving: self.short_saving,
            stream_embedding: self.stream_embedding,
            stream_draft: self.stream_draft,
            image_reserve: self.image_reserve,
            context: self.context,
            ..Limits::default()
        }
    }
}

/// The draft of a load: its folder, or why there is none.
pub type Found = std::result::Result<(PathBuf, draft::Folder), String>;

/// Follows the `draft` setting. Only a missing folder of `auto` gives a load
/// without a draft. A damaged or a named folder fails it.
pub fn find_draft(model: &Path, setting: &str) -> io::Result<Found> {
    let path = match setting {
        "off" => return Ok(Err("Disabled by draft=off".into())),
        "auto" => {
            // Beside the link of the first file, or beside its target.
            let beside =
                |file: &Path| Some(file.with_file_name(DRAFT_FOLDER)).filter(|path| path.is_dir());
            match beside(model).or_else(|| beside(&model.canonicalize().ok()?)) {
                Some(path) => path,
                None => return Ok(Err(format!("Place {DRAFT_FOLDER} beside the model"))),
            }
        }
        named => PathBuf::from(named),
    };
    let folder = draft::Folder::open(&path)?;
    Ok(Ok((path, folder)))
}

/// The private directory of the service, if there is one.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn service_folder() -> Option<PathBuf> {
    std::env::var_os("LWIE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".lwie")))
}

/// Follows the `expert_uses` setting. `auto` keeps one file for each model in the directory
/// of the service, and none if that does not exist. `header` is the model's fingerprint.
pub fn uses_file(setting: &str, service: Option<&Path>, header: &str) -> Option<PathBuf> {
    match setting {
        "off" => None,
        "auto" => {
            let folder = service.filter(|folder| folder.is_absolute() && folder.is_dir())?;
            Some(folder.join(format!("qwen4-{}.uses", &header[..16])))
        }
        named => Some(PathBuf::from(named)),
    }
}

/// A load whose settings, files and memory are checked. It holds no weight.
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
struct Prepared {
    settings: Settings,
    directory: Directory,
    plan: Plan,
    found: Found,
    tokenizer: Tokenizer,
}

/// Reads the model's directory and its tokenizer, and plans its memory.
fn prepare(path: &str, settings: Settings) -> io::Result<Prepared> {
    let directory = gguf::open(Path::new(path))?;
    let model = qwen4::bind(&directory).map_err(io::Error::other)?;
    let found = find_draft(Path::new(path), &settings.draft)?;
    let parts = Parts {
        draft: found.as_ref().map_or(0, |(_, folder)| {
            draft::Sizes::of_plan(folder, settings.stream_draft)
        }),
        ..Parts::planned(dense::Layout::with(&model.trunk, settings.stream_embedding).total())
    };
    let plan = Plan::new(settings.limits(), parts)?;
    let tokenizer = Tokenizer::load(&directory)?;
    Ok(Prepared {
        settings,
        directory,
        plan,
        found,
        tokenizer,
    })
}

/// The bytes of each part, and the expert slots at an empty and at a full context.
pub fn report(plan: &Plan) -> Value {
    let parts: serde_json::Map<_, _> = plan
        .parts
        .named()
        .into_iter()
        .map(|(name, bytes)| (name.to_owned(), json!(bytes)))
        .collect();
    let Limits {
        ceiling,
        short_saving,
        stream_embedding,
        stream_draft,
        image_reserve,
        context,
        ..
    } = plan.limits;
    json!({"memory_ceiling":ceiling,"short_saving":short_saving,"stream_embedding":stream_embedding,"stream_draft":stream_draft,"image_reserve":image_reserve,"parts":parts,
        "key_value_extent_tokens":memory::EXTENT_TOKENS,"key_value_extent_bytes":memory::extent_bytes(),
        "expert_bytes":memory::EXPERT_BYTES,"expert_slots":{"empty_context":plan.slots(0),"full_context":plan.slots(context)}})
}

/// The SHA-256 of the header region of the first file.
fn fingerprint(directory: &Directory) -> io::Result<String> {
    let first = &directory.parts[0];
    let mut hash = Sha256::new();
    let bytes = io::copy(
        &mut File::open(&first.path)?.take(first.data_offset),
        &mut hash,
    )?;
    if bytes != first.data_offset {
        return Err(io::Error::other("Truncated tensor directory"));
    }
    Ok(format!("{:x}", hash.finalize()))
}

/// Binds the model and fingerprints it.
fn inspect(path: &str) -> io::Result<Value> {
    let directory = gguf::open(Path::new(path))?;
    qwen4::bind(&directory).map_err(io::Error::other)?;
    Ok(json!({
        "header_sha256":fingerprint(&directory)?,
        "tensor_count":directory.tensors.len(),
        "bytes":directory.parts.iter().map(|part| part.bytes).sum::<u64>(),
        // The binder accepts this export and no other.
        "quantization":"UD-IQ4_XS"
    }))
}

/// The resident model. Only Apple silicon can hold one.
struct Qwen4 {
    engine: Loaded,
    tokenizer: Tokenizer,
    grammars: Grammars,
}

impl Module for Qwen4 {
    type Prepared = Prepared;
    fn describe() -> Value {
        json!({"id":"apple-m5-pro/qwen4","hardware":"Apple M5 Pro","architecture":ARCHITECTURE,
            "version":env!("CARGO_PKG_VERSION"),"options":options(),"features":["any-top-k","text-penalties","declared-output"]})
    }
    fn probe(path: &str) -> Result<Value> {
        inspect(path).map_err(Fault::invalid)
    }
    fn prepare(
        path: &str,
        settings: &Value,
        template: &str,
        generation: &Value,
    ) -> Result<Prepared> {
        if template != TEMPLATE {
            return Err(Fault::invalid(format!(
                "Select the chat template {TEMPLATE}"
            )));
        }
        let settings = Settings::read(settings).map_err(Fault::invalid)?;
        Sampling::check(generation)?;
        // The caller named the files and the sizes, so what is wrong with them is a refusal.
        prepare(path, settings).map_err(Fault::invalid)
    }
    fn load(prepared: Prepared) -> Result<Self> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let Prepared {
                settings,
                directory,
                plan,
                found,
                tokenizer,
            } = prepared;
            let load = || {
                let uses = uses_file(
                    &settings.expert_uses,
                    service_folder().as_deref(),
                    &fingerprint(&directory)?,
                );
                let (snapshots, lookup) = (settings.prefix_snapshots, settings.lookup);
                let engine = Loaded::load(directory, plan, found, snapshots, uses, lookup)?;
                io::Result::Ok(Self {
                    engine,
                    tokenizer,
                    grammars: Grammars::default(),
                })
            };
            Ok(load()?)
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            drop(prepared);
            Err(Fault::internal("This module needs Apple M5 Pro"))
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn status(&self) -> Value {
        let mut status = self.engine.status();
        status["tokenizer_bytes"] = json!(self.tokenizer.resident_bytes());
        status
    }
    fn check(&self, request: &Value) -> Result<()> {
        Sampling::check(&request["generation"])
    }
    fn run(&mut self, request: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        serve::run(
            &mut self.engine,
            &self.tokenizer,
            &self.grammars,
            request,
            ids,
            &mut |id, bytes| emit.token(id, bytes),
        )
    }
    fn counter(path: &str, template: &str) -> Result<Counter> {
        if template != TEMPLATE {
            return Err(Fault::invalid(format!(
                "Select the chat template {TEMPLATE}"
            )));
        }
        let tokenizer = gguf::open(Path::new(path))
            .and_then(|directory| Tokenizer::load(&directory))
            .map_err(Fault::invalid)?;
        Ok(Box::new(move |request| serve::count(&tokenizer, request)))
    }
}
lwie_module_api::export_module!(Qwen4);
