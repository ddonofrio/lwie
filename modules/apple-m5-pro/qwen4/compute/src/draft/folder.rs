//! Reads the folder of a DFlash2 draft: `config.json` and its weights in BF16.

use super::{ATTENTION, CANDIDATES, DYNAMIC, HEAD, HEADS, INNER, KV_HEADS, RANK, WIDTH, WINDOW};
use crate::qwen4::VOCABULARY;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::FileExt;
use std::path::Path;

/// The kernels number the target blocks and the layers in a few bits of work.
const MOST_LAYERS: u64 = 8;
const LONGEST_HEADER: u64 = 1 << 24;

#[derive(Debug)]
struct Stored {
    file: usize,
    offset: u64,
    shape: Vec<u64>,
}

/// A draft whose configuration and tensors the kernels can run.
#[derive(Debug)]
pub struct Folder {
    pub layers: usize,
    /// Blocks of the target whose rows the draft reads, as the next block's mixer
    /// reads them.
    pub targets: Vec<u64>,
    pub mask: u32,
    pub causal: bool,
    pub theta: f32,
    pub epsilon: f32,
    files: Vec<File>,
    tensors: HashMap<String, Stored>,
}

impl Folder {
    pub fn open(path: &Path) -> io::Result<Self> {
        Self::read(path).map_err(|error| {
            io::Error::new(error.kind(), format!("Draft {}: {error}", path.display()))
        })
    }

    fn read(path: &Path) -> io::Result<Self> {
        let config: Value = serde_json::from_slice(&fs::read(path.join("config.json"))?)?;
        check(&config)?;
        if path.join("mask_embedding.safetensors").exists() {
            return Err(invalid(
                "this module reads the mask row from the target, not from the draft",
            ));
        }
        let own = &config["dflash_config"];
        let layers = integer(&config, "num_hidden_layers")?;
        let targets: Vec<_> = own["target_layer_ids"]
            .as_array()
            .and_then(|ids| ids.iter().map(Value::as_u64).collect())
            .ok_or_else(|| invalid("target_layer_ids is not a list of blocks"))?;
        if !(1..=MOST_LAYERS).contains(&layers)
            || !(1..=MOST_LAYERS).contains(&(targets.len() as u64))
        {
            return Err(invalid(format!(
                "this module runs 1 to {MOST_LAYERS} layers over 1 to {MOST_LAYERS} target blocks"
            )));
        }
        let mask = integer(own, "mask_token_id")?;
        if mask >= VOCABULARY {
            return Err(invalid(format!(
                "mask_token_id is {mask}, outside the vocabulary"
            )));
        }
        let mut folder = Self {
            layers: layers as usize,
            targets,
            mask: mask as u32,
            causal: config["is_causal"]
                .as_bool()
                .ok_or_else(|| invalid("is_causal is missing"))?,
            theta: positive(&config["rope_parameters"], "rope_theta")?,
            epsilon: positive(&config, "rms_norm_eps")?,
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        let mut paths: Vec<_> = fs::read_dir(path)?
            .map(|entry| Ok(entry?.path()))
            .collect::<io::Result<_>>()?;
        paths.retain(|path| path.extension().is_some_and(|name| name == "safetensors"));
        paths.sort();
        for path in paths {
            folder.add(&path)?;
        }
        for (name, shape) in folder.expected() {
            let found = folder
                .tensors
                .get(&name)
                .ok_or_else(|| invalid(format!("tensor {name} is missing")))?;
            if found.shape != shape {
                return Err(invalid(format!(
                    "tensor {name} is {:?} and this module runs {shape:?}",
                    found.shape
                )));
            }
        }
        Ok(folder)
    }

    fn add(&mut self, path: &Path) -> io::Result<()> {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut length = [0; 8];
        file.read_exact(&mut length)?;
        let length = u64::from_le_bytes(length);
        if length > LONGEST_HEADER {
            return Err(invalid(format!(
                "{}: the header has {length} bytes",
                path.display()
            )));
        }
        let mut header = vec![0; length as usize];
        file.read_exact(&mut header)?;
        let header: serde_json::Map<String, Value> = serde_json::from_slice(&header)?;
        for (name, entry) in header.iter().filter(|(name, _)| *name != "__metadata__") {
            if entry["dtype"] != "BF16" {
                return Err(invalid(format!(
                    "tensor {name} is {}, expected BF16",
                    entry["dtype"]
                )));
            }
            let numbers = |key: &str| -> io::Result<Vec<u64>> {
                entry[key]
                    .as_array()
                    .and_then(|list| list.iter().map(Value::as_u64).collect())
                    .ok_or_else(|| invalid(format!("tensor {name} has no {key}")))
            };
            let (shape, span) = (numbers("shape")?, numbers("data_offsets")?);
            let bytes = shape
                .iter()
                .try_fold(2_u64, |bytes, &side| bytes.checked_mul(side));
            let inside = match span[..] {
                [start, end] => bytes == end.checked_sub(start) && end <= size - 8 - length,
                _ => false,
            };
            if !inside {
                return Err(invalid(format!("tensor {name} does not fit its file")));
            }
            let stored = Stored {
                file: self.files.len(),
                offset: 8 + length + span[0],
                shape,
            };
            if self.tensors.insert(name.clone(), stored).is_some() {
                return Err(invalid(format!("tensor {name} is in two files")));
            }
        }
        self.files.push(file);
        Ok(())
    }

    /// Every tensor that a run reads, with its shape.
    fn expected(&self) -> Vec<(String, Vec<u64>)> {
        let mut all: Vec<(String, Vec<usize>)> = vec![
            ("fc.weight".into(), vec![WIDTH, WIDTH * self.targets.len()]),
            ("hidden_norm.weight".into(), vec![WIDTH]),
            ("norm.weight".into(), vec![WIDTH]),
            (
                "candidate_selector.hidden_projection.weight".into(),
                vec![RANK, WIDTH],
            ),
            (
                "candidate_selector.predecessor_codebook".into(),
                vec![VOCABULARY as usize, RANK],
            ),
            (
                "candidate_selector.successor_codebook".into(),
                vec![VOCABULARY as usize, RANK],
            ),
        ];
        for layer in 0..self.layers {
            let shapes = [
                ("input_layernorm.weight", vec![WIDTH]),
                ("post_attention_layernorm.weight", vec![WIDTH]),
                ("self_attn.q_proj.weight", vec![ATTENTION, WIDTH]),
                ("self_attn.k_proj.weight", vec![KV_HEADS * HEAD, WIDTH]),
                ("self_attn.v_proj.weight", vec![KV_HEADS * HEAD, WIDTH]),
                ("self_attn.o_proj.weight", vec![WIDTH, ATTENTION]),
                ("self_attn.q_norm.weight", vec![HEAD]),
                ("self_attn.k_norm.weight", vec![HEAD]),
                (
                    "attention_conv.kernel_projection.weight",
                    vec![DYNAMIC, WIDTH],
                ),
                ("attention_conv.base_kernel", vec![2, 2, WIDTH]),
                ("mlp_conv.kernel_projection.weight", vec![DYNAMIC, WIDTH]),
                ("mlp_conv.base_kernel", vec![2, 2, WIDTH]),
                ("mlp.gate_proj.weight", vec![INNER, WIDTH]),
                ("mlp.up_proj.weight", vec![INNER, WIDTH]),
                ("mlp.down_proj.weight", vec![WIDTH, INNER]),
            ];
            all.extend(shapes.map(|(name, shape)| (format!("layers.{layer}.{name}"), shape)));
        }
        all.into_iter()
            .map(|(name, shape)| (name, shape.into_iter().map(|side| side as u64).collect()))
            .collect()
    }

    /// The bytes of a tensor, in BF16.
    pub fn bytes(&self, name: &str) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; self.tensor(name)?.shape.iter().product::<u64>() as usize * 2];
        self.fill(name, &mut bytes)?;
        Ok(bytes)
    }

    /// Reads the first bytes of a tensor into `output`.
    pub fn fill(&self, name: &str, output: &mut [u8]) -> io::Result<()> {
        let stored = self.tensor(name)?;
        if output.len() as u64 > 2 * stored.shape.iter().product::<u64>() {
            return Err(invalid(format!("a read extends past tensor {name}")));
        }
        self.files[stored.file].read_exact_at(output, stored.offset)
    }

    /// The file of a tensor and where it starts there.
    pub(super) fn place(&self, name: &str) -> io::Result<(File, u64)> {
        let stored = self.tensor(name)?;
        Ok((self.files[stored.file].try_clone()?, stored.offset))
    }

    fn tensor(&self, name: &str) -> io::Result<&Stored> {
        self.tensors
            .get(name)
            .ok_or_else(|| invalid(format!("tensor {name} is missing")))
    }
}

/// Refuses what needs other formulas or other kernels. The first keys are those
/// that `benchmarks/dflash.py` refuses.
fn check(config: &Value) -> io::Result<()> {
    let own = &config["dflash_config"];
    let or = |value: &Value, default: Value| {
        if value.is_null() {
            default
        } else {
            value.clone()
        }
    };
    let mut checks = vec![
        (
            "final_logit_softcapping",
            own["final_logit_softcapping"].clone(),
            Value::Null,
        ),
        ("projector_type", own["projector_type"].clone(), Value::Null),
        (
            "attention_value_scale",
            own["attention_value_scale"].clone(),
            Value::Null,
        ),
        (
            "output_multiplier",
            or(&own["output_multiplier"], 1.0.into()),
            1.0.into(),
        ),
        (
            "target_hidden_reduction",
            or(&own["target_hidden_reduction"], "next_layer_mix".into()),
            "next_layer_mix".into(),
        ),
        (
            "attention_bias",
            or(&config["attention_bias"], false.into()),
            false.into(),
        ),
    ];
    let sizes = [
        (config, "hidden_size", WIDTH),
        (config, "intermediate_size", INNER),
        (config, "num_attention_heads", HEADS),
        (config, "num_key_value_heads", KV_HEADS),
        (config, "head_dim", HEAD),
        (config, "sliding_window", WINDOW),
        (own, "conv_group_size", WIDTH * 4 / DYNAMIC),
        (own, "selector_top_k", CANDIDATES),
    ];
    checks.extend(sizes.map(|(table, key, size)| (key, table[key].clone(), size.into())));
    let equal = |found: &Value, known: &Value| match (found.as_f64(), known.as_f64()) {
        (Some(found), Some(known)) => found == known,
        _ => found == known,
    };
    for (key, found, known) in checks {
        if !equal(&found, &known) {
            return Err(invalid(format!(
                "{key} is {found} and this module runs {known}"
            )));
        }
    }
    let types = config["layer_types"]
        .as_array()
        .filter(|types| !types.is_empty());
    if !types.is_some_and(|types| types.iter().all(|kind| kind == "sliding_attention")) {
        return Err(invalid(format!(
            "layer_types is {} and this module runs sliding_attention",
            config["layer_types"]
        )));
    }
    Ok(())
}

fn integer(table: &Value, key: &str) -> io::Result<u64> {
    table[key]
        .as_u64()
        .ok_or_else(|| invalid(format!("{key} is {} and not a count", table[key])))
}

fn positive(table: &Value, key: &str) -> io::Result<f32> {
    table[key]
        .as_f64()
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0)
        .ok_or_else(|| invalid(format!("{key} is {} and not a positive number", table[key])))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
