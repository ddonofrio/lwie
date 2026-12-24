use compute::{
    gguf::{self, ARCHITECTURE},
    qwen4,
};
use lwie_module_api::{Emit, Module, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// The answer of every operation that needs an execution path.
pub const UNAVAILABLE: &str = "Qwen4 execution is not available in this version";

const CONTEXT: std::ops::RangeInclusive<u64> = 2..=1_048_576;

fn options() -> Value {
    json!({
        "context":{"default":131072,"minimum":CONTEXT.start(),"maximum":CONTEXT.end(),"scope":"load","help":"Context capacity in tokens (2 to 1048576)"}
    })
}

fn check(settings: &Value) -> Result<()> {
    for (key, value) in settings.as_object().ok_or("Expected module settings")? {
        if key != "context" {
            return Err(format!("Unknown module setting {key}"));
        }
        if !value.as_u64().is_some_and(|n| CONTEXT.contains(&n)) {
            return Err("Use a context between 2 and 1048576 tokens".into());
        }
    }
    Ok(())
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

struct Qwen4;

impl Module for Qwen4 {
    fn describe() -> Value {
        json!({"id":"apple-m5-pro/qwen4","hardware":"Apple M5 Pro","architecture":ARCHITECTURE,
            "version":env!("CARGO_PKG_VERSION"),"options":options()})
    }
    fn probe(path: &str) -> Result<Value> {
        inspect(path).map_err(|e| e.to_string())
    }
    /// The host calls this before it retires the resident model, so the refusal
    /// here keeps that model loaded.
    fn validate(settings: &Value, _template: &str) -> Result<()> {
        check(settings)?;
        Err(UNAVAILABLE.into())
    }
    fn load(_path: &str, settings: &Value) -> Result<Self> {
        check(settings)?;
        Err(UNAVAILABLE.into())
    }
    fn run(&mut self, _request: &Value, _ids: &[u32], _emit: &mut Emit<'_>) -> Result<Value> {
        Err(UNAVAILABLE.into())
    }
}
lwie_module_api::export_module!(Qwen4);
