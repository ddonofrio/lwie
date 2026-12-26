//! Writes the folder of a draft: the configuration, the header, and weights that
//! are a hole in the file unless a test fills them.
#![allow(dead_code)]

use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{Seek, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

pub struct Contents {
    pub config: Value,
    /// Name, shape and stored type of each tensor.
    pub tensors: Vec<(String, Vec<u64>, &'static str)>,
    /// Bytes missing at the end of the file.
    pub cut: u64,
}

/// The supported draft with another number of layers. Splash's own test
/// configuration has the same keys (4250b866,
/// `dev/tests/fixtures/model-configs/qwen4-35b-a3b/draft/config.json`).
pub fn draft(layers: usize) -> Contents {
    let config = json!({
        "hidden_size": 2048, "num_hidden_layers": layers, "intermediate_size": 6144, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 128, "rms_norm_eps": 1e-6, "sliding_window": 2048, "is_causal": true,
        "attention_bias": false, "layer_types": vec!["sliding_attention"; layers],
        "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
        "dflash_config": {
            "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248_070, "conv_kernel_size": 2,
            "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
        },
    });
    let mut tensors: Vec<(String, Vec<u64>, _)> = [
        ("fc.weight", vec![2048, 10_240]),
        ("hidden_norm.weight", vec![2048]),
        ("norm.weight", vec![2048]),
        (
            "candidate_selector.hidden_projection.weight",
            vec![256, 2048],
        ),
        (
            "candidate_selector.predecessor_codebook",
            vec![248_320, 256],
        ),
        ("candidate_selector.successor_codebook", vec![248_320, 256]),
    ]
    .into_iter()
    .map(|(name, shape)| (name.to_owned(), shape, "BF16"))
    .collect();
    for layer in 0..layers {
        tensors.extend(
            [
                ("input_layernorm.weight", vec![2048]),
                ("post_attention_layernorm.weight", vec![2048]),
                ("self_attn.q_proj.weight", vec![2048, 2048]),
                ("self_attn.k_proj.weight", vec![256, 2048]),
                ("self_attn.v_proj.weight", vec![256, 2048]),
                ("self_attn.o_proj.weight", vec![2048, 2048]),
                ("self_attn.q_norm.weight", vec![128]),
                ("self_attn.k_norm.weight", vec![128]),
                ("attention_conv.kernel_projection.weight", vec![512, 2048]),
                ("attention_conv.base_kernel", vec![2, 2, 2048]),
                ("mlp_conv.kernel_projection.weight", vec![512, 2048]),
                ("mlp_conv.base_kernel", vec![2, 2, 2048]),
                ("mlp.gate_proj.weight", vec![6144, 2048]),
                ("mlp.up_proj.weight", vec![6144, 2048]),
                ("mlp.down_proj.weight", vec![2048, 6144]),
            ]
            .map(|(name, shape)| (format!("layers.{layer}.{name}"), shape, "BF16")),
        );
    }
    Contents {
        config,
        tensors,
        cut: 0,
    }
}

/// A folder that goes away with this value.
pub struct Folder(pub PathBuf);

impl Folder {
    pub fn new(contents: &Contents) -> Self {
        Self::filled(contents, |_, _| None)
    }

    /// `fill` gives the BF16 values of a tensor from its name and shape.
    pub fn filled(
        contents: &Contents,
        mut fill: impl FnMut(&str, &[u64]) -> Option<Vec<u16>>,
    ) -> Self {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "lwie-draft-{}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        );
        let folder = Self(std::env::temp_dir().join(name));
        fs::create_dir_all(&folder.0).unwrap();
        fs::write(folder.0.join("config.json"), contents.config.to_string()).unwrap();

        let (mut header, mut end) = (Map::new(), 0);
        for (name, shape, kind) in &contents.tensors {
            let start = end;
            end += 2 * shape.iter().product::<u64>();
            header.insert(
                name.clone(),
                json!({"dtype": kind, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        header.insert("__metadata__".into(), json!({"format": "pt"}));
        let header = Value::Object(header).to_string();
        let mut file = File::create(folder.0.join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.set_len(8 + header.len() as u64 + end - contents.cut)
            .unwrap();
        for (name, shape, _) in &contents.tensors {
            let bytes = 2 * shape.iter().product::<u64>() as i64;
            let Some(values) = fill(name, shape) else {
                file.seek_relative(bytes).unwrap();
                continue;
            };
            let values: Vec<_> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            assert_eq!(values.len() as i64, bytes);
            file.write_all(&values).unwrap();
        }
        folder
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
