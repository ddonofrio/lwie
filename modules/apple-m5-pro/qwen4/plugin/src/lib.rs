use compute::{
    dense,
    gguf::{self, Directory, ARCHITECTURE},
    memory::{self, Limits, Parts, Plan},
    qwen4,
    tokenizer::Tokenizer,
};
use lwie_module_api::{Emit, Module, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use serve::{Engine, Sampling};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::ops::RangeInclusive;
use std::path::Path;

mod calls;
pub mod delivery;
pub mod prompt;
pub mod serve;

/// The answer of a request that needs an execution path.
pub const UNAVAILABLE: &str = "Qwen4 execution is not available in this version";

/// The only conversation format of the module (`../../prompt.md`).
const TEMPLATE: &str = "qwen4";

const CONTEXT: RangeInclusive<u64> = 2..=1_048_576;
/// No Mac has more memory than this, and no sum of the plan's sizes overflows.
const LARGEST: u64 = 1 << 40;

fn options() -> Value {
    json!({
        "context":{"default":memory::CONTEXT,"minimum":CONTEXT.start(),"maximum":CONTEXT.end(),"scope":"load","help":"Context capacity in tokens (2 to 1048576)"},
        "memory_ceiling":{"default":memory::CEILING,"minimum":1,"maximum":LARGEST,"scope":"load","help":"Bytes that the process stays under. Experts take what the other parts leave"},
        "image_reserve":{"default":memory::IMAGE_RESERVE,"minimum":0,"maximum":LARGEST,"scope":"load","help":"Bytes left empty for an image model"},
        "draft":{"default":"auto","choices":["auto","off","PATH"],"scope":"load","help":"Draft model: auto, off, or a folder. No draft loads in this version"}
    })
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Settings {
    context: u64,
    memory_ceiling: u64,
    image_reserve: u64,
    draft: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            context: memory::CONTEXT,
            memory_ceiling: memory::CEILING,
            image_reserve: memory::IMAGE_RESERVE,
            draft: "auto".into(),
        }
    }
}

impl Settings {
    fn read(settings: &Value) -> Result<Self> {
        if !settings.is_object() {
            return Err("Expected module settings".into());
        }
        let read: Self = serde_json::from_value(settings.clone())
            .map_err(|e| format!("Module settings: {e}"))?;
        for (name, value, range) in [
            ("context", read.context, CONTEXT),
            ("memory_ceiling", read.memory_ceiling, 1..=LARGEST),
            ("image_reserve", read.image_reserve, 0..=LARGEST),
        ] {
            if !range.contains(&value) {
                return Err(format!(
                    "Use a {name} between {} and {}",
                    range.start(),
                    range.end()
                ));
            }
        }
        if read.draft.is_empty() {
            return Err("Use auto, off or a folder for draft".into());
        }
        Ok(read)
    }

    fn limits(&self) -> Limits {
        Limits {
            ceiling: self.memory_ceiling,
            image_reserve: self.image_reserve,
            context: self.context,
        }
    }

    /// The parts of the plan beside dense weights of `dense` bytes.
    fn parts(&self, dense: u64) -> Parts {
        let planned = Parts::planned(dense);
        match self.draft.as_str() {
            "off" => Parts {
                draft: 0,
                ..planned
            },
            _ => planned,
        }
    }
}

/// Reads the model's directory and plans its memory, before any weight is read.
fn prepare(path: &str, settings: &Settings) -> io::Result<(Directory, Plan)> {
    let directory = gguf::open(Path::new(path))?;
    let model = qwen4::bind(&directory).map_err(io::Error::other)?;
    let dense = dense::Layout::new(&model.trunk).total();
    let plan = Plan::new(settings.limits(), settings.parts(dense))?;
    Ok((directory, plan))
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
        image_reserve,
        context,
    } = plan.limits;
    json!({"memory_ceiling":ceiling,"image_reserve":image_reserve,"parts":parts,
        "key_value_extent_tokens":memory::EXTENT_TOKENS,"key_value_extent_bytes":memory::extent_bytes(),
        "expert_bytes":memory::EXPERT_BYTES,"expert_slots":{"empty_context":plan.slots(0),"full_context":plan.slots(context)}})
}

/// Binds the model and fingerprints the header region of its first file.
fn inspect(path: &str) -> io::Result<Value> {
    let directory = gguf::open(Path::new(path))?;
    qwen4::bind(&directory).map_err(io::Error::other)?;
    let first = &directory.parts[0];
    let mut hash = Sha256::new();
    let bytes = io::copy(
        &mut File::open(&first.path)?.take(first.data_offset),
        &mut hash,
    )?;
    if bytes != first.data_offset {
        return Err(io::Error::other("Truncated tensor directory"));
    }
    Ok(json!({
        "header_sha256":format!("{:x}", hash.finalize()),
        "tensor_count":directory.tensors.len(),
        "bytes":directory.parts.iter().map(|part| part.bytes).sum::<u64>(),
        // The binder accepts this export and no other.
        "quantization":"UD-IQ4_XS"
    }))
}

/// Stands where the engine of issue #90 will. A request reaches it once its settings and
/// its prompt are accepted.
struct Pending {
    capacity: usize,
}

impl Engine for Pending {
    fn capacity(&self) -> usize {
        self.capacity
    }
    fn generate(
        &mut self,
        _prompt: &[u32],
        _sampling: &Sampling,
        _budget: usize,
        _deliver: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Value> {
        Err(UNAVAILABLE.into())
    }
}

/// The resident model. Only Apple silicon can hold one.
struct Qwen4 {
    engine: Pending,
    tokenizer: Tokenizer,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    model: compute::model::Model,
}

impl Module for Qwen4 {
    fn describe() -> Value {
        json!({"id":"apple-m5-pro/qwen4","hardware":"Apple M5 Pro","architecture":ARCHITECTURE,
            "version":env!("CARGO_PKG_VERSION"),"options":options()})
    }
    fn probe(path: &str) -> Result<Value> {
        inspect(path).map_err(|e| e.to_string())
    }
    fn validate(settings: &Value, template: &str) -> Result<()> {
        if template != TEMPLATE {
            return Err(format!("Select the chat template {TEMPLATE}"));
        }
        Settings::read(settings).map(drop)
    }
    fn load(path: &str, settings: &Value) -> Result<Self> {
        let settings = Settings::read(settings)?;
        let (directory, plan) = prepare(path, &settings).map_err(|e| e.to_string())?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let tokenizer = Tokenizer::load(&directory).map_err(|e| e.to_string())?;
            let capacity = plan.limits.context as usize;
            let model = compute::model::Model::load(directory, plan).map_err(|e| e.to_string())?;
            Ok(Self {
                engine: Pending { capacity },
                tokenizer,
                model,
            })
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            drop((directory, plan));
            Err("This module needs Apple M5 Pro".into())
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn status(&self) -> Value {
        json!({"context":self.model.plan.limits.context,"metal_bytes":self.model.device.allocated(),
            "tokenizer_bytes":self.tokenizer.resident_bytes(),
            "plan":report(&self.model.plan)})
    }
    fn run(&mut self, request: &Value, ids: &[u32], emit: &mut Emit<'_>) -> Result<Value> {
        serve::run(
            &mut self.engine,
            &self.tokenizer,
            request,
            ids,
            &mut |id, bytes| emit.token(id, bytes),
        )
    }
}
lwie_module_api::export_module!(Qwen4);
