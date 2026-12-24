//! Writes the supported model as two sparse files: real headers, no weights.
//! The table repeats the one of issue #46, apart from the binder.
#![allow(dead_code)]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

#[derive(Clone)]
pub enum Meta {
    U16(u16),
    U32(u32),
    I32(i32),
    F32(f32),
    Text(String),
    Bools(Vec<bool>),
    I32s(Vec<i32>),
    U64s(Vec<u64>),
    Texts(Vec<String>),
}

#[derive(Clone)]
pub struct Entry {
    pub name: String,
    pub dimensions: Vec<u64>,
    /// GGUF type name, which the writer turns into the stored code.
    pub kind: &'static str,
}

#[derive(Clone)]
pub struct Contents {
    pub metadata: Vec<(String, Meta)>,
    pub tensors: Vec<Entry>,
    /// Bytes taken from the start of the last tensor, to make it overlap.
    pub overlap: u64,
    /// Bytes missing at the end of the file.
    pub cut: u64,
}

/// Code in `enum ggml_type`, values per block and bytes per block. The real file
/// stores these codes.
fn layout(kind: &str) -> (u32, u64, u64) {
    match kind {
        "F32" => (0, 1, 4),
        "F16" => (1, 1, 2),
        "Q4_0" => (2, 32, 18),
        "Q8_0" => (8, 32, 34),
        "Q4_K" => (12, 256, 144),
        "Q5_K" => (13, 256, 176),
        "Q6_K" => (14, 256, 210),
        "IQ4_NL" => (20, 32, 18),
        "IQ4_XS" => (23, 256, 136),
        "BF16" => (30, 1, 2),
        _ => panic!("unknown kind {kind}"),
    }
}

impl Contents {
    pub fn set(&mut self, key: &str, value: Meta) {
        self.metadata
            .iter_mut()
            .find(|(name, _)| name == key)
            .expect(key)
            .1 = value;
    }

    pub fn unset(&mut self, key: &str) {
        let before = self.metadata.len();
        self.metadata.retain(|(name, _)| name != key);
        assert_eq!(self.metadata.len() + 1, before, "{key}");
    }

    pub fn tensor(&mut self, name: &str) -> &mut Entry {
        self.tensors
            .iter_mut()
            .find(|entry| entry.name == name)
            .expect(name)
    }

    pub fn write(&self, path: &Path) {
        fn text(out: &mut Vec<u8>, value: &str) {
            out.extend((value.len() as u64).to_le_bytes());
            out.extend(value.as_bytes());
        }
        fn array(out: &mut Vec<u8>, kind: u32, count: usize) {
            out.extend(9_u32.to_le_bytes());
            out.extend(kind.to_le_bytes());
            out.extend((count as u64).to_le_bytes());
        }
        let mut out = b"GGUF".to_vec();
        out.extend(3_u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            text(&mut out, key);
            let mut scalar = |kind: u32, bytes: &[u8]| {
                out.extend(kind.to_le_bytes());
                out.extend(bytes);
            };
            match value {
                Meta::U16(value) => scalar(2, &value.to_le_bytes()),
                Meta::U32(value) => scalar(4, &value.to_le_bytes()),
                Meta::I32(value) => scalar(5, &value.to_le_bytes()),
                Meta::F32(value) => scalar(6, &value.to_le_bytes()),
                Meta::Text(value) => {
                    out.extend(8_u32.to_le_bytes());
                    text(&mut out, value);
                }
                Meta::Bools(values) => {
                    array(&mut out, 7, values.len());
                    out.extend(values.iter().map(|&value| u8::from(value)));
                }
                Meta::I32s(values) => {
                    array(&mut out, 5, values.len());
                    out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
                }
                Meta::U64s(values) => {
                    array(&mut out, 10, values.len());
                    out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
                }
                Meta::Texts(values) => {
                    array(&mut out, 8, values.len());
                    values.iter().for_each(|value| text(&mut out, value));
                }
            }
        }
        let mut end = 0_u64;
        for (index, entry) in self.tensors.iter().enumerate() {
            let (code, values, bytes) = layout(entry.kind);
            text(&mut out, &entry.name);
            out.extend((entry.dimensions.len() as u32).to_le_bytes());
            entry
                .dimensions
                .iter()
                .for_each(|size| out.extend(size.to_le_bytes()));
            out.extend(code.to_le_bytes());
            let start = end
                - if index + 1 == self.tensors.len() {
                    self.overlap
                } else {
                    0
                };
            out.extend(start.to_le_bytes());
            let size = entry.dimensions.iter().product::<u64>() / values * bytes;
            end = (start + size).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        let mut file = File::create(path).unwrap();
        file.write_all(&out).unwrap();
        // The weights stay a hole in the file.
        file.set_len(out.len() as u64 + end - self.cut).unwrap();
    }
}

fn tensors() -> Vec<Entry> {
    let mut all = Vec::new();
    let mut add = |name: String, dimensions: &[u64], kind| {
        all.push(Entry {
            name,
            dimensions: dimensions.to_vec(),
            kind,
        });
    };
    add("token_embd.weight".into(), &[2048, 248320], "Q5_K");
    add("output.weight".into(), &[2048, 248320], "Q6_K");
    add("output_hc_down.weight".into(), &[8192, 256], "Q8_0");
    add("output_hc_up.weight".into(), &[256, 8192], "Q8_0");
    add("output_hc_norm.weight".into(), &[8192], "F32");
    for i in 0..41 {
        let own = i == 40;
        let or_q5 = |kind| if own { "Q5_K" } else { kind };
        let mut block =
            |name: &str, dimensions: &[u64], kind| add(format!("blk.{i}.{name}"), dimensions, kind);
        block("ffn_gate_inp.weight", &[2048, 256], "F32");
        block("ffn_gate_inp_shexp.weight", &[2048], "F32");
        for part in ["attn", "ffn"] {
            block(&format!("hc_{part}_norm.weight"), &[8192], "F32");
            block(
                &format!("hc_{part}_down_inject.weight"),
                &[8192, 260],
                or_q5("Q8_0"),
            );
            block(&format!("hc_{part}_up.weight"), &[256, 8192], or_q5("Q6_K"));
        }
        block("ffn_gate_exps.weight", &[2048, 512, 256], or_q5("IQ4_XS"));
        block("ffn_up_exps.weight", &[2048, 512, 256], or_q5("IQ4_XS"));
        block("ffn_down_exps.weight", &[512, 2048, 256], or_q5("Q4_K"));
        block("ffn_gate_shexp.weight", &[2048, 512], or_q5("Q8_0"));
        block("ffn_up_shexp.weight", &[2048, 512], or_q5("Q8_0"));
        block("ffn_down_shexp.weight", &[512, 2048], or_q5("Q8_0"));
        if own || i % 4 == 3 {
            block("attn_q.weight", &[2048, 8192], or_q5("Q8_0"));
            block("attn_k.weight", &[2048, 512], or_q5("Q8_0"));
            block("attn_v.weight", &[2048, 512], or_q5("Q8_0"));
            block("attn_output.weight", &[4096, 2048], or_q5("Q8_0"));
            block("attn_q_norm.weight", &[256], "F32");
            block("attn_k_norm.weight", &[256], "F32");
            block("indexer.q_proj.weight", &[2048, 512], "BF16");
            block("indexer.k_proj.weight", &[2048, 128], "BF16");
            block("indexer.q_norm.weight", &[128], "F32");
            block("indexer.k_norm.weight", &[128], "F32");
        } else {
            block("attn_qkv_gate.weight", &[2048, 12288], "Q5_K");
            block("ssm_out.weight", &[4096, 2048], "Q8_0");
            block("ssm_beta_alpha.weight", &[2048, 64], "Q8_0");
            block("ssm_conv1d.weight", &[4, 8192], "F32");
            block("ssm_a", &[32], "F32");
            block("ssm_dt.bias", &[32], "F32");
            block("ssm_norm.weight", &[128], "F32");
        }
        if i == 1 {
            block("ple_key.weight", &[2048, 8192], "BF16");
            block("ple_value.weight", &[2048, 2048], "BF16");
            block("ple_conv1d.weight", &[4, 8192], "F16");
            block("ple_norm_conv.weight", &[8192], "F32");
            block("ple_norm_key.weight", &[8192], "F32");
            block("ple_norm_query.weight", &[8192], "F32");
        }
        if own {
            block("nextn.eh_proj.weight", &[4096, 2048], "Q5_K");
            block("nextn.enorm.weight", &[2048], "F32");
            block("nextn.hnorm.weight", &[8192], "F32");
            block("nextn.hc_head_down.weight", &[8192, 256], "Q5_K");
            block("nextn.hc_head_up.weight", &[256, 8192], "Q5_K");
            block("nextn.hc_head_norm.weight", &[8192], "F32");
        }
    }
    all
}

/// Every scalar key that the module checks, with the value of the supported file.
pub const CHECKED: [(&str, u32); 30] = [
    ("block_count", 41),
    ("nextn_predict_layers", 1),
    ("context_length", 1048576),
    ("embedding_length", 2048),
    ("attention.head_count", 16),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 256),
    ("attention.value_length", 256),
    ("expert_count", 256),
    ("expert_used_count", 8),
    ("expert_feed_forward_length", 512),
    ("expert_shared_feed_forward_length", 512),
    ("full_attention_interval", 4),
    ("hyper_connection.count", 4),
    ("hyper_connection.low_rank", 256),
    ("attention.indexer.head_count", 4),
    ("attention.indexer.key_length", 128),
    ("attention.indexer.top_k", 2048),
    ("ssm.conv_kernel", 4),
    ("ssm.state_size", 128),
    ("ssm.group_count", 16),
    ("ssm.time_step_rank", 32),
    ("ssm.inner_size", 4096),
    ("rope.dimension_count", 64),
    ("ple.ngram_size", 3),
    ("ple.heads_per_ngram", 8),
    ("ple.conv_kernel", 4),
    ("ple.eos_token_id", 248044),
    ("ple.image_token_id", 248056),
    ("embedding_length_per_layer_input", 128),
];

/// Rows of the n-gram table that each hash head uses.
const HEAD_SIZES: [u64; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223,
    10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
];

/// The two files of the supported model.
pub fn model() -> [Contents; 2] {
    let offsets: Vec<_> = (0..16)
        .map(|head| HEAD_SIZES[..head].iter().sum::<u64>())
        .collect();
    let split = |part| {
        [
            ("split.no".to_owned(), Meta::U16(part)),
            ("split.tensors.count".into(), Meta::I32(912)),
            ("split.count".into(), Meta::U16(2)),
        ]
    };
    let own = |key: &str| format!("qwen4exp.{key}");
    let mut metadata = vec![(
        "general.architecture".to_owned(),
        Meta::Text("qwen4exp".into()),
    )];
    metadata.extend(CHECKED.map(|(key, value)| (own(key), Meta::U32(value))));
    metadata.extend([
        (own("rope.freq_base"), Meta::F32(10_000_000.0)),
        (own("attention.layer_norm_rms_epsilon"), Meta::F32(1e-6)),
        (
            own("rope.dimension_sections"),
            Meta::I32s(vec![11, 11, 10, 0]),
        ),
        (own("ple.layers"), Meta::I32s(vec![1])),
        // The element types and items are those of the real file.
        (
            own("ple.layer_multipliers"),
            Meta::U64s(vec![23703573157769, 20109073645365, 8052911324071]),
        ),
        (own("ple.head_offsets"), Meta::U64s(offsets)),
        (own("ple.head_vocab_sizes"), Meta::U64s(HEAD_SIZES.into())),
        (
            own("attention.recurrent_layers"),
            Meta::Bools((0..41).map(|i| i < 40 && i % 4 != 3).collect()),
        ),
        (
            own("attention.compress_ratios"),
            Meta::I32s(
                (0..41)
                    .map(|i| if i == 40 || i % 4 == 3 { 4 } else { 0 })
                    .collect(),
            ),
        ),
        // The tokenizer's tables are long arrays that the reader steps over.
        (
            "tokenizer.ggml.tokens".into(),
            Meta::Texts((0..300).map(|i| format!("token {i}")).collect()),
        ),
        ("tokenizer.ggml.token_type".into(), Meta::I32s(vec![1; 300])),
    ]);
    metadata.extend(split(0));
    let table = Entry {
        name: "per_layer_token_embd.weight".into(),
        dimensions: vec![128, 160_003_584],
        kind: "IQ4_NL",
    };
    [
        Contents {
            metadata,
            tensors: tensors(),
            overlap: 0,
            cut: 0,
        },
        Contents {
            metadata: split(1).into(),
            tensors: vec![table],
            overlap: 0,
            cut: 0,
        },
    ]
}

/// A temporary folder with a model in it.
pub struct Files(PathBuf);

impl Files {
    pub fn new(model: &[Contents; 2]) -> Self {
        Self::named(model, "model")
    }

    pub fn named(model: &[Contents; 2], stem: &str) -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let folder = std::env::temp_dir().join(format!("lwie-qwen4-{}-{id}", std::process::id()));
        fs::create_dir(&folder).unwrap();
        for (index, contents) in model.iter().enumerate() {
            contents.write(&folder.join(format!("{stem}-0000{}-of-00002.gguf", index + 1)));
        }
        Self(folder)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    pub fn first(&self) -> PathBuf {
        self.path("model-00001-of-00002.gguf")
    }

    pub fn second(&self) -> PathBuf {
        self.path("model-00002-of-00002.gguf")
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
