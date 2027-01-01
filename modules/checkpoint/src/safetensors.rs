//! The directory of a safetensors model, in one file or in shards with an index.

use crate::{invalid, json};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub const INDEX: &str = "model.safetensors.index.json";
pub const SINGLE: &str = "model.safetensors";
/// The limit of the format's own reader.
const MAX_HEADER: u64 = 100_000_000;

/// A number format that holds a weight, or the packed codes of MLX.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    U32,
}

impl Dtype {
    pub fn bytes(self) -> u64 {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::U32 => "U32",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    /// Index in [`Weights::files`].
    pub file: usize,
    /// As the file names it.
    pub dtype: String,
    pub shape: Vec<u64>,
    /// From the start of the file.
    pub offset: u64,
    pub bytes: u64,
}

impl Entry {
    /// The number format, once the shape is known to fill the bytes.
    pub fn dtype(&self, name: &str) -> io::Result<Dtype> {
        let dtype = match self.dtype.as_str() {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "U32" => Dtype::U32,
            other => {
                return Err(invalid(format!(
                    "Tensor {name} is {other}. LWIE reads F32, F16 and BF16 weights, and the affine quantization of MLX"
                )))
            }
        };
        let values = self.shape.iter().try_fold(1u64, |n, d| n.checked_mul(*d));
        if values.and_then(|n| n.checked_mul(dtype.bytes())) != Some(self.bytes) {
            return Err(invalid(format!(
                "Tensor {name} does not fill its shape {:?}",
                self.shape
            )));
        }
        Ok(dtype)
    }
}

pub struct Weights {
    pub files: Vec<File>,
    pub entries: HashMap<String, Entry>,
}

impl Weights {
    pub fn open(folder: &Path) -> io::Result<Self> {
        let names = if folder.join(INDEX).is_file() {
            shards(&json(folder, INDEX)?)?
        } else {
            vec![SINGLE.to_owned()]
        };
        let (mut files, mut entries) = (Vec::new(), HashMap::new());
        for name in names {
            let path = folder.join(name);
            let named = |e: io::Error| io::Error::new(e.kind(), format!("{}: {e}", path.display()));
            let mut file = File::open(&path).map_err(named)?;
            for (tensor, entry) in directory(&mut file, files.len()).map_err(named)? {
                if entries.insert(tensor.clone(), entry).is_some() {
                    return Err(invalid(format!("Tensor {tensor} is in two files")));
                }
            }
            files.push(file);
        }
        Ok(Self { files, entries })
    }
}

/// The files that the index names. They have to be in the folder itself.
fn shards(index: &Value) -> io::Result<Vec<String>> {
    let map = index["weight_map"]
        .as_object()
        .ok_or_else(|| invalid(format!("{INDEX} has no weight_map")))?;
    let mut names = BTreeSet::new();
    for name in map.values() {
        let name = name.as_str().unwrap_or_default();
        if name.is_empty() || name.contains(['/', '\\']) || name.starts_with('.') {
            return Err(invalid(format!("{INDEX} names a file outside the folder")));
        }
        names.insert(name.to_owned());
    }
    Ok(names.into_iter().collect())
}

fn directory(file: &mut File, index: usize) -> io::Result<Vec<(String, Entry)>> {
    let length = file.metadata()?.len();
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    if size > MAX_HEADER || size + 8 > length {
        return Err(invalid("Not a complete safetensors file"));
    }
    let mut header = vec![0; size as usize];
    file.read_exact(&mut header)?;
    let header: Value = serde_json::from_slice(&header)
        .map_err(|e| invalid(format!("Invalid safetensors header: {e}")))?;
    let header = header
        .as_object()
        .ok_or_else(|| invalid("Invalid safetensors header"))?;
    let data = size + 8;
    let tensors = header.iter().filter(|(name, _)| *name != "__metadata__");
    tensors
        .map(|(name, entry)| {
            let numbers = |value: &Value| -> Option<Vec<u64>> {
                value.as_array()?.iter().map(Value::as_u64).collect()
            };
            let read = || {
                let &[start, end] = numbers(&entry["data_offsets"])?.as_slice() else {
                    return None;
                };
                let entry = Entry {
                    file: index,
                    dtype: entry["dtype"].as_str()?.to_owned(),
                    shape: numbers(&entry["shape"])?,
                    offset: data.checked_add(start)?,
                    bytes: end.checked_sub(start)?,
                };
                (data.checked_add(end)? <= length).then_some(entry)
            };
            let entry = read().ok_or_else(|| {
                invalid(format!(
                    "Tensor {name} is damaged or extends past the file. Download the file again"
                ))
            })?;
            Ok((name.clone(), entry))
        })
        .collect()
}
