//! Loads a folder of safetensors, as Hugging Face and MLX publish models, without a file of its
//! own. The folder is read as if it were the GGUF that the engine loads: [`Checkpoint`] holds the
//! directory of that file in memory and makes the bytes of each tensor when they are read.

mod layout;
mod position;
pub mod qwen35;
mod safetensors;
mod tokenizer;
mod values;

pub use layout::Checkpoint;

use std::{fs, io, path::Path};

/// Whether `path` is a folder with a configuration and the weights of a model.
pub fn is_checkpoint(path: &Path) -> bool {
    path.join("config.json").is_file()
        && (path.join(safetensors::INDEX).is_file() || path.join(safetensors::SINGLE).is_file())
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Reads a small file of the folder and names it in the error.
fn read(folder: &Path, name: &str) -> io::Result<Vec<u8>> {
    const LARGEST: u64 = 256 * 1024 * 1024;
    let path = folder.join(name);
    let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
    if fs::metadata(&path).map_err(named)?.len() > LARGEST {
        return Err(invalid(format!("{} is too large", path.display())));
    }
    fs::read(&path).map_err(named)
}

fn json(folder: &Path, name: &str) -> io::Result<serde_json::Value> {
    serde_json::from_slice(&read(folder, name)?)
        .map_err(|e| invalid(format!("{}: {e}", folder.join(name).display())))
}
