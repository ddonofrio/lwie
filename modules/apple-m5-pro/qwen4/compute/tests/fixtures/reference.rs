//! The tiny model of `reference/generate.cpp`: the same names, sizes and weights.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::qwen4::{Attention, Experts, Layer, Mix, Mixer, Ngram, Recurrent, Trunk};
use lwie_qwen4_metal::reference::{Config, Reference};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

pub const BLOCKS: usize = 4;
pub const ATTENTION_BLOCK: usize = 2;
pub const VOCABULARY: u64 = 64;
const EXPERTS: u64 = 8;
const SHARED_WIDTH: u64 = 10;
const RANK: u64 = 8;
const TABLE: [u64; 2] = [4, 64];
pub const MULTIPLIERS: [u64; 3] = [98_765_432_109_876_543, 123_456_789_012_345_677, 55_555_555_555_555_555];
pub const OFFSETS: [u64; 4] = [0, 11, 24, 41];
pub const SIZES: [u64; 4] = [11, 13, 17, 19];

pub fn config() -> Config {
    Config {
        width: 16,
        streams: 4,
        epsilon: 1e-6,
        experts_used: 3,
        expert_width: 12,
        heads: 4,
        kv_heads: 2,
        head: 12,
        rope_dimensions: 8,
        rope_base: 10_000.0,
        indexer_heads: 4,
        indexer_head: 10,
        pool: 4,
        budget: 8,
        recurrent_head: 8,
        recurrent_key_heads: 2,
        recurrent_value_heads: 4,
        taps: 4,
        ngram_block: 1,
        ngram_size: 3,
        ngram_heads: 4,
        end_token: 5,
    }
}

/// `base + scale * r`, with `r` from splitmix64 seeded by the name's FNV-1a digest.
fn weights(name: &str, count: u64, base: f32, scale: f32) -> impl Iterator<Item = f32> {
    let mut state = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });
    (0..count).map(move |_| {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let r = (((z ^ (z >> 31)) >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
        base + scale * r
    })
}

/// The model's weights in a temporary file, which the drop removes.
pub struct Tiny {
    pub tensors: HashMap<String, Tensor>,
    pub path: PathBuf,
    data: Vec<u8>,
}

impl Drop for Tiny {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Tiny {
    pub fn new() -> Self {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let name = format!("lwie-qwen4-reference-{}-{}", std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
        let mut tiny = Self { tensors: HashMap::new(), path: std::env::temp_dir().join(name), data: vec![0; 32] };
        let c = config();
        let size = |value: usize| value as u64;
        let (width, wide) = (size(c.width), size(c.width * c.streams));
        tiny.matrix("token_embd.weight", &[width, VOCABULARY], 1.0);
        tiny.matrix("output.weight", &[width, VOCABULARY], 0.5);
        tiny.norm("output_hc_norm.weight", wide);
        tiny.matrix("output_hc_down.weight", &[wide, RANK], 0.5);
        tiny.matrix("output_hc_up.weight", &[RANK, wide], 0.5);
        tiny.matrix("per_layer_token_embd.weight", &TABLE, 1.0);
        let (query, key) = (size(2 * c.heads * c.head), size(c.kv_heads * c.head));
        let values = size(c.recurrent_head * c.recurrent_value_heads);
        let channels = size(2 * c.recurrent_head * c.recurrent_key_heads) + values;
        let (taps, expert) = (size(c.taps), size(c.expert_width));
        for block in 0..BLOCKS {
            let name = |suffix: &str| format!("blk.{block}.{suffix}");
            let mut matrix = |suffix: &str, dimensions: &[u64]| tiny.matrix(&name(suffix), dimensions, 0.5);
            for part in ["attn", "ffn"] {
                matrix(&format!("hc_{part}_down_inject.weight"), &[wide, RANK + size(c.streams)]);
                matrix(&format!("hc_{part}_up.weight"), &[RANK, wide]);
            }
            matrix("ffn_gate_inp.weight", &[width, EXPERTS]);
            matrix("ffn_gate_exps.weight", &[width, expert, EXPERTS]);
            matrix("ffn_up_exps.weight", &[width, expert, EXPERTS]);
            matrix("ffn_down_exps.weight", &[expert, width, EXPERTS]);
            matrix("ffn_gate_inp_shexp.weight", &[width]);
            matrix("ffn_gate_shexp.weight", &[width, SHARED_WIDTH]);
            matrix("ffn_up_shexp.weight", &[width, SHARED_WIDTH]);
            matrix("ffn_down_shexp.weight", &[SHARED_WIDTH, width]);
            if block == ATTENTION_BLOCK {
                matrix("attn_q.weight", &[width, query]);
                matrix("attn_k.weight", &[width, key]);
                matrix("attn_v.weight", &[width, key]);
                matrix("attn_output.weight", &[query / 2, width]);
                matrix("indexer.q_proj.weight", &[width, size(c.indexer_heads * c.indexer_head)]);
                matrix("indexer.k_proj.weight", &[width, size(c.indexer_head)]);
                for suffix in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                    tiny.norm(&name(suffix), size(c.head));
                }
                for suffix in ["indexer.q_norm.weight", "indexer.k_norm.weight"] {
                    tiny.norm(&name(suffix), size(c.indexer_head));
                }
            } else {
                matrix("attn_qkv_gate.weight", &[width, channels + values]);
                matrix("ssm_conv1d.weight", &[taps, channels]);
                matrix("ssm_beta_alpha.weight", &[width, size(2 * c.recurrent_value_heads)]);
                matrix("ssm_out.weight", &[values, width]);
                tiny.add(&name("ssm_a"), &[size(c.recurrent_value_heads)], -1.0, 0.5);
                tiny.add(&name("ssm_dt.bias"), &[size(c.recurrent_value_heads)], 0.0, 1.0);
                tiny.norm(&name("ssm_norm.weight"), size(c.recurrent_head));
            }
            if block == c.ngram_block {
                tiny.matrix(&name("ple_key.weight"), &[width, wide], 0.5);
                tiny.matrix(&name("ple_value.weight"), &[width, width], 0.5);
                tiny.matrix(&name("ple_conv1d.weight"), &[taps, wide], 0.5);
                for suffix in ["ple_norm_conv.weight", "ple_norm_key.weight", "ple_norm_query.weight"] {
                    tiny.norm(&name(suffix), wide);
                }
            }
            for part in ["attn", "ffn"] {
                tiny.norm(&name(&format!("hc_{part}_norm.weight")), wide);
            }
        }
        std::fs::write(&tiny.path, &tiny.data).expect("write the tiny model");
        tiny
    }

    fn matrix(&mut self, name: &str, dimensions: &[u64], scale: f32) {
        self.add(name, dimensions, 0.0, scale);
    }

    fn norm(&mut self, name: &str, width: u64) {
        self.add(name, &[width], 1.0, 0.25);
    }

    fn add(&mut self, name: &str, dimensions: &[u64], base: f32, scale: f32) {
        let values = dimensions.iter().product();
        let tensor = Tensor {
            name: name.into(),
            dimensions: dimensions.to_vec(),
            format: Format::F32,
            part: 0,
            offset: self.data.len() as u64,
            bytes: 4 * values,
        };
        self.data.extend(weights(name, values, base, scale).flat_map(f32::to_le_bytes));
        assert!(self.tensors.insert(name.into(), tensor).is_none(), "{name} is added once");
    }

    /// Changes a tensor's stored form in place of its values.
    pub fn replace(&mut self, name: &str, format: Format, bytes: &[u8]) {
        let tensor = self.tensors.get_mut(name).expect(name);
        tensor.format = format;
        tensor.offset = self.data.len() as u64;
        tensor.bytes = bytes.len() as u64;
        self.data.extend_from_slice(bytes);
        std::fs::write(&self.path, &self.data).expect("write the tiny model");
    }

    pub fn trunk(&self) -> Trunk<'_> {
        let get = |name: &str| &self.tensors[name];
        let layers = (0..BLOCKS).map(|block| {
            let get = |suffix: &str| &self.tensors[&format!("blk.{block}.{suffix}")];
            let mix = |part: &str| Mix {
                norm: get(&format!("hc_{part}_norm.weight")),
                down: get(&format!("hc_{part}_down_inject.weight")),
                up: get(&format!("hc_{part}_up.weight")),
            };
            let mixer = if block == ATTENTION_BLOCK {
                Mixer::Attention(Attention {
                    q: get("attn_q.weight"),
                    k: get("attn_k.weight"),
                    v: get("attn_v.weight"),
                    output: get("attn_output.weight"),
                    q_norm: get("attn_q_norm.weight"),
                    k_norm: get("attn_k_norm.weight"),
                    indexer_q: get("indexer.q_proj.weight"),
                    indexer_k: get("indexer.k_proj.weight"),
                    indexer_q_norm: get("indexer.q_norm.weight"),
                    indexer_k_norm: get("indexer.k_norm.weight"),
                })
            } else {
                Mixer::Recurrent(Recurrent {
                    qkv_gate: get("attn_qkv_gate.weight"),
                    convolution: get("ssm_conv1d.weight"),
                    beta_alpha: get("ssm_beta_alpha.weight"),
                    a: get("ssm_a"),
                    dt_bias: get("ssm_dt.bias"),
                    norm: get("ssm_norm.weight"),
                    output: get("ssm_out.weight"),
                })
            };
            Layer {
                mixer_mix: mix("attn"),
                mixer,
                expert_mix: mix("ffn"),
                experts: Experts {
                    router: get("ffn_gate_inp.weight"),
                    gate: get("ffn_gate_exps.weight"),
                    up: get("ffn_up_exps.weight"),
                    down: get("ffn_down_exps.weight"),
                    shared_router: get("ffn_gate_inp_shexp.weight"),
                    shared_gate: get("ffn_gate_shexp.weight"),
                    shared_up: get("ffn_up_shexp.weight"),
                    shared_down: get("ffn_down_shexp.weight"),
                },
            }
        }).collect();
        Trunk {
            embedding: get("token_embd.weight"),
            layers,
            ngram: Ngram {
                table: get("per_layer_token_embd.weight"),
                key: get("blk.1.ple_key.weight"),
                value: get("blk.1.ple_value.weight"),
                convolution: get("blk.1.ple_conv1d.weight"),
                convolution_norm: get("blk.1.ple_norm_conv.weight"),
                key_norm: get("blk.1.ple_norm_key.weight"),
                query_norm: get("blk.1.ple_norm_query.weight"),
                layer_multipliers: &MULTIPLIERS,
                head_offsets: &OFFSETS,
                head_vocab_sizes: &SIZES,
            },
            output_mix: Mix {
                norm: get("output_hc_norm.weight"),
                down: get("output_hc_down.weight"),
                up: get("output_hc_up.weight"),
            },
            output: get("output.weight"),
        }
    }

    pub fn reference(&self) -> Reference<'_> {
        Reference::new(config(), self.trunk(), &[&self.path]).expect("map the tiny model")
    }
}
