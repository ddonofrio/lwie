//! The text trunk of Qwen3.5-9B: which tensor of the checkpoint each tensor of the GGUF is, and
//! what llama.cpp's converter does to it on the way.

use crate::{
    invalid, json,
    layout::{Checkpoint, Kind, Metadata, Order, Source, Tensor},
    safetensors::{Entry, Weights},
    tokenizer,
};
use serde_json::{json as value, Value};
use std::{collections::HashMap, io, path::Path};

const WIDTH: usize = 4096;
const FFN: usize = 12_288;
const VOCABULARY: usize = 248_320;
const LAYERS: usize = 32;
const KEYS: usize = 16;
const VALUES: usize = 32;
const HEAD: usize = 128;

const TOKENIZER: tokenizer::Expected = tokenizer::Expected {
    name: "qwen35",
    splits: &[
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        // Some MLX exports carry the expression of Qwen2, which splits a word at a combining mark.
        // The model learned the one above, and the engine splits every text with it.
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    ],
    vocabulary: VOCABULARY,
};

/// Opens the folder and checks all of it that can be known without reading the weights.
pub fn open(folder: &Path) -> io::Result<Checkpoint> {
    let config = json(folder, "config.json")?;
    check(&config)?;
    let mut metadata = Metadata::default();
    metadata.text("general.architecture", "qwen35");
    metadata.number("general.file_type", 7);
    tokenizer::describe(folder, &TOKENIZER, &mut metadata)?;
    let weights = Weights::open(folder)?;
    let tensors = Trunk::new(weights.entries)?.tensors()?;
    Ok(Checkpoint::new(weights.files, tensors, metadata))
}

/// The engine has these numbers built in. The shapes of the tensors show the others.
fn check(config: &Value) -> io::Result<()> {
    let text = match &config["text_config"] {
        Value::Null => config,
        text => text,
    };
    if !matches!(
        text["model_type"].as_str(),
        Some("qwen3_5_text" | "qwen3_5")
    ) {
        return Err(invalid(format!(
            "LWIE loads Qwen3.5-9B from safetensors. This model is {}",
            text["model_type"].as_str().unwrap_or("of an unknown type")
        )));
    }
    for (name, expected) in [
        ("hidden_size", value!(WIDTH)),
        ("num_hidden_layers", value!(LAYERS)),
        ("vocab_size", value!(VOCABULARY)),
        ("num_attention_heads", value!(16)),
        ("num_key_value_heads", value!(4)),
        ("linear_num_key_heads", value!(KEYS)),
        ("linear_num_value_heads", value!(VALUES)),
        ("full_attention_interval", value!(4)),
        ("rms_norm_eps", value!(1e-6)),
        ("hidden_act", value!("silu")),
    ] {
        if text[name] != expected {
            return Err(invalid(format!(
                "LWIE loads the 9B size of Qwen3.5: {name} has to be {expected}, and is {}",
                text[name]
            )));
        }
    }
    let rope = &text["rope_parameters"];
    if rope["rope_theta"].as_f64() != Some(1e7)
        || rope["partial_rotary_factor"].as_f64() != Some(0.25)
    {
        return Err(invalid("LWIE requires the rotary positions of Qwen3.5"));
    }
    // MLX writes its own quantization without a method, and every other tool names one.
    for quantization in [&config["quantization_config"], &config["quantization"]] {
        let (method, mode) = (&quantization["quant_method"], &quantization["mode"]);
        let other = method
            .as_str()
            .or(mode.as_str().filter(|mode| *mode != "affine"));
        if let Some(other) = other {
            return Err(invalid(format!(
                "LWIE does not read the {other} quantization. Use the GGUF, the original weights or an affine MLX model"
            )));
        }
    }
    Ok(())
}

/// The tensors of the text trunk by their names inside `model`, and the output matrix.
struct Trunk {
    entries: HashMap<String, Entry>,
    /// MLX stores the norms as it multiplies them. The original stores them less one.
    norms: Kind,
}

impl Trunk {
    fn new(entries: HashMap<String, Entry>) -> io::Result<Self> {
        let mut trunk = HashMap::new();
        for (name, entry) in entries {
            let skipped = [
                "model.visual.",
                "visual.",
                "vision_tower.",
                "mtp.",
                "language_model.mtp.",
            ];
            if skipped.iter().any(|prefix| name.starts_with(prefix)) {
                continue;
            }
            let inner = [
                "model.language_model.",
                "language_model.model.",
                "language_model.",
                "model.",
            ];
            let short = inner.iter().find_map(|prefix| name.strip_prefix(prefix));
            let short = short.unwrap_or(&name).to_owned();
            if trunk.insert(short, entry).is_some() {
                return Err(invalid(format!("Tensor {name} is there twice")));
            }
        }
        // The kernel of the convolution is the one tensor whose shape MLX changes.
        let kernel = trunk.get("layers.0.linear_attn.conv1d.weight");
        let norms = match kernel.map(|entry| entry.shape.as_slice()) {
            Some([_, 1, 4]) => Kind::PlusOne,
            Some([_, 4, 1]) => Kind::F32,
            Some(shape) => return Err(invalid(format!("The convolution has the shape {shape:?}"))),
            None => return Err(invalid("Missing tensor layers.0.linear_attn.conv1d.weight")),
        };
        Ok(Self {
            entries: trunk,
            norms,
        })
    }

    fn take(&mut self, name: &str, shape: &[usize]) -> io::Result<Source> {
        let missing = || invalid(format!("Missing tensor {name}"));
        let entry = self.entries.remove(name).ok_or_else(missing)?;
        let wrong = |entry: &Entry| {
            invalid(format!(
                "Tensor {name} has the shape {:?}, not {shape:?}",
                entry.shape
            ))
        };
        let same = |entry: &Entry| {
            entry
                .shape
                .iter()
                .copied()
                .eq(shape.iter().map(|&n| n as u64))
        };
        let dtype = entry.dtype(name)?;
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let mut part = |kind: &str| self.entries.remove(&format!("{base}.{kind}"));
        let (scales, biases) = (part("scales"), part("biases"));
        if dtype != crate::safetensors::Dtype::U32 {
            return match same(&entry) && scales.is_none() {
                true => Ok(Source::Plain(entry, dtype)),
                false => Err(wrong(&entry)),
            };
        }
        let (Some(scales), Some(biases)) = (scales, biases) else {
            return Err(invalid(format!(
                "Tensor {name} has codes without scales and biases"
            )));
        };
        // The shapes say how many bits a code has and how many codes share a scale.
        let (&[rows, width], &[code_rows, words]) = (shape, entry.shape.as_slice()) else {
            return Err(wrong(&entry));
        };
        let bits = words as usize * 32 / width;
        let groups = scales.shape.last().map_or(0, |n| *n as usize);
        let dtype = scales.dtype(name)?;
        let sound = code_rows == rows as u64
            && matches!(bits, 2..=6 | 8)
            && words as usize * 32 == bits * width
            && scales.shape == [rows as u64, groups as u64]
            && scales.shape == biases.shape
            && biases.dtype(name)? == dtype
            && dtype != crate::safetensors::Dtype::U32
            && groups > 0
            && width % groups == 0
            && (width / groups) % 8 == 0;
        if !sound {
            return Err(invalid(format!(
                "Tensor {name} has an unknown quantization"
            )));
        }
        Ok(Source::Affine {
            codes: entry,
            scales,
            biases,
            dtype,
            bits,
        })
    }

    fn matrix(&mut self, to: String, from: &str, rows: usize, width: usize) -> io::Result<Tensor> {
        Ok(Tensor {
            name: to,
            rows,
            width,
            dimensions: vec![width as u64, rows as u64],
            kind: Kind::Q8_0,
            source: self.take(from, &[rows, width])?,
            row_order: Order::Same,
            column_order: Order::Same,
        })
    }

    /// Numbers without a second dimension. Each is a row, so that their order can change.
    fn vector(&mut self, to: String, from: &str, length: usize, kind: Kind) -> io::Result<Tensor> {
        Ok(Tensor {
            name: to,
            rows: length,
            width: 1,
            dimensions: vec![length as u64],
            kind,
            source: self.take(from, &[length])?,
            row_order: Order::Same,
            column_order: Order::Same,
        })
    }

    fn tensors(mut self) -> io::Result<Vec<Tensor>> {
        let norms = self.norms;
        let mut list = vec![
            self.matrix(
                "token_embd.weight".into(),
                "embed_tokens.weight",
                VOCABULARY,
                WIDTH,
            )?,
            self.vector("output_norm.weight".into(), "norm.weight", WIDTH, norms)?,
            self.matrix("output.weight".into(), "lm_head.weight", VOCABULARY, WIDTH)?,
        ];
        for layer in 0..LAYERS {
            let to = |name: &str| format!("blk.{layer}.{name}");
            let from = |name: &str| format!("layers.{layer}.{name}");
            for (gguf, name, rows, width) in [
                ("ffn_gate.weight", "mlp.gate_proj.weight", FFN, WIDTH),
                ("ffn_up.weight", "mlp.up_proj.weight", FFN, WIDTH),
                ("ffn_down.weight", "mlp.down_proj.weight", WIDTH, FFN),
            ] {
                list.push(self.matrix(to(gguf), &from(name), rows, width)?);
            }
            for (gguf, name) in [
                ("attn_norm.weight", "input_layernorm.weight"),
                (
                    "post_attention_norm.weight",
                    "post_attention_layernorm.weight",
                ),
            ] {
                list.push(self.vector(to(gguf), &from(name), WIDTH, norms)?);
            }
            if layer % 4 == 3 {
                for (gguf, name, rows) in [
                    ("attn_q.weight", "self_attn.q_proj.weight", 2 * WIDTH),
                    ("attn_k.weight", "self_attn.k_proj.weight", WIDTH / 4),
                    ("attn_v.weight", "self_attn.v_proj.weight", WIDTH / 4),
                    ("attn_output.weight", "self_attn.o_proj.weight", WIDTH),
                ] {
                    list.push(self.matrix(to(gguf), &from(name), rows, WIDTH)?);
                }
                for (gguf, name) in [
                    ("attn_q_norm.weight", "self_attn.q_norm.weight"),
                    ("attn_k_norm.weight", "self_attn.k_norm.weight"),
                ] {
                    list.push(self.vector(to(gguf), &from(name), WIDTH / 16, norms)?);
                }
                continue;
            }
            let from = |name: &str| format!("layers.{layer}.linear_attn.{name}");
            let heads = |first: usize, size: usize| Order::Heads {
                first,
                size,
                keys: KEYS,
                values: VALUES,
            };
            // The rows of q and k come before those of v.
            let qk = 2 * KEYS * HEAD;
            for (gguf, name, rows, order) in [
                (
                    "attn_qkv.weight",
                    "in_proj_qkv.weight",
                    2 * WIDTH,
                    heads(qk, HEAD),
                ),
                (
                    "attn_gate.weight",
                    "in_proj_z.weight",
                    WIDTH,
                    heads(0, HEAD),
                ),
                ("ssm_alpha.weight", "in_proj_a.weight", VALUES, heads(0, 1)),
                ("ssm_beta.weight", "in_proj_b.weight", VALUES, heads(0, 1)),
            ] {
                let matrix = self.matrix(to(gguf), &from(name), rows, WIDTH)?;
                list.push(Tensor {
                    row_order: order,
                    ..matrix
                });
            }
            let output =
                self.matrix(to("ssm_out.weight"), &from("out_proj.weight"), WIDTH, WIDTH)?;
            list.push(Tensor {
                column_order: heads(0, HEAD),
                ..output
            });
            for (gguf, name, kind) in [
                ("ssm_a", "A_log", Kind::NegativeExp),
                ("ssm_dt.bias", "dt_bias", Kind::F32),
            ] {
                let vector = self.vector(to(gguf), &from(name), VALUES, kind)?;
                list.push(Tensor {
                    row_order: heads(0, 1),
                    ..vector
                });
            }
            // This norm is as the engine multiplies it in both forms.
            list.push(self.vector(to("ssm_norm.weight"), &from("norm.weight"), HEAD, Kind::F32)?);
            let shape: &[usize] = match norms {
                Kind::PlusOne => &[2 * WIDTH, 1, 4],
                _ => &[2 * WIDTH, 4, 1],
            };
            list.push(Tensor {
                name: to("ssm_conv1d.weight"),
                rows: 2 * WIDTH,
                width: 4,
                dimensions: vec![4, 2 * WIDTH as u64],
                kind: Kind::F32,
                source: self.take(&from("conv1d.weight"), shape)?,
                row_order: heads(qk, HEAD),
                column_order: Order::Same,
            });
        }
        match self.entries.keys().min() {
            Some(name) => Err(invalid(format!("Unexpected tensor {name}"))),
            None => Ok(list),
        }
    }
}
