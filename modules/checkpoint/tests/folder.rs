//! Checkpoints with the directory of the real model and a few written numbers. The files are
//! sparse: they have the full length and hold almost nothing.

use compute::{
    gguf::{inspect, read_tokenizer, Directory, TensorType},
    qwen35::bind,
};
use lwie_checkpoint::{is_checkpoint, qwen35, Checkpoint};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

const SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

#[derive(Clone, Copy, PartialEq)]
enum Form {
    /// As Hugging Face publishes it, in BF16.
    Original,
    /// As MLX converts it, in BF16.
    Mlx,
    /// MLX with matrices of 4 bits.
    Quantized,
}

struct Folder {
    path: PathBuf,
    form: Form,
    header: Map<String, Value>,
    data: u64,
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bf16(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    assert_eq!(bits & 0xffff, 0, "{value} has to fit BF16");
    ((bits >> 16) as u16).to_le_bytes()
}

/// A file of this length that takes space only for what is written.
fn sparse(path: &Path, length: u64) -> File {
    let file = File::create(path).unwrap();
    // NTFS gives a file its whole length on the disk unless it is marked first.
    #[cfg(windows)]
    {
        let mut mark = std::process::Command::new("fsutil");
        let mark = mark.args(["sparse", "setflag"]).arg(path).output().unwrap();
        assert!(mark.status.success(), "{mark:?}");
    }
    file.set_len(length).unwrap();
    file
}

impl Folder {
    fn new(form: Form) -> Self {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "lwie-checkpoint-{}-{}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(&path).unwrap();
        let mut folder = Self {
            path,
            form,
            header: Map::new(),
            data: 0,
        };
        let (model, head) = match form {
            Form::Original => ("model.language_model", "lm_head"),
            _ => ("language_model.model", "language_model.lm_head"),
        };
        let mut end = 0u64;
        let mut add = |name: String, dtype: &str, shape: &[u64]| {
            let width = if dtype == "BF16" { 2 } else { 4 };
            let bytes = shape.iter().product::<u64>() * width;
            let entry = json!({"dtype":dtype,"shape":shape,"data_offsets":[end, end + bytes]});
            folder.header.insert(name, entry);
            end += bytes;
        };
        let matrix = |add: &mut dyn FnMut(String, &str, &[u64]), name: String, rows, width: u64| {
            if form != Form::Quantized {
                return add(format!("{name}.weight"), "BF16", &[rows, width]);
            }
            add(format!("{name}.weight"), "U32", &[rows, width / 8]);
            add(format!("{name}.scales"), "BF16", &[rows, width / 64]);
            add(format!("{name}.biases"), "BF16", &[rows, width / 64]);
        };
        matrix(&mut add, format!("{model}.embed_tokens"), 248_320, 4096);
        matrix(&mut add, head.into(), 248_320, 4096);
        add(format!("{model}.norm.weight"), "BF16", &[4096]);
        for layer in 0..32 {
            let at = |name: &str| format!("{model}.layers.{layer}.{name}");
            matrix(&mut add, at("mlp.gate_proj"), 12_288, 4096);
            matrix(&mut add, at("mlp.up_proj"), 12_288, 4096);
            matrix(&mut add, at("mlp.down_proj"), 4096, 12_288);
            add(at("input_layernorm.weight"), "BF16", &[4096]);
            add(at("post_attention_layernorm.weight"), "BF16", &[4096]);
            if layer % 4 == 3 {
                for (name, rows) in [("q", 8192), ("k", 1024), ("v", 1024), ("o", 4096)] {
                    matrix(&mut add, at(&format!("self_attn.{name}_proj")), rows, 4096);
                }
                add(at("self_attn.q_norm.weight"), "BF16", &[256]);
                add(at("self_attn.k_norm.weight"), "BF16", &[256]);
                continue;
            }
            let at = |name: &str| format!("{model}.layers.{layer}.linear_attn.{name}");
            for (name, rows) in [("qkv", 8192), ("z", 4096), ("a", 32), ("b", 32)] {
                matrix(&mut add, at(&format!("in_proj_{name}")), rows, 4096);
            }
            matrix(&mut add, at("out_proj"), 4096, 4096);
            add(at("A_log"), "F32", &[32]);
            add(at("dt_bias"), "BF16", &[32]);
            add(at("norm.weight"), "BF16", &[128]);
            let kernel: &[u64] = if form == Form::Original {
                &[8192, 1, 4]
            } else {
                &[8192, 4, 1]
            };
            add(at("conv1d.weight"), "BF16", kernel);
        }
        let (vision, mtp) = match form {
            Form::Original => ("model.visual.a.weight", "mtp.fc.weight"),
            _ => ("vision_tower.a.weight", "language_model.mtp.fc.weight"),
        };
        add(vision.into(), "BF16", &[3, 5]);
        add(mtp.into(), "BF16", &[3, 5]);
        folder.write_header();
        folder.write("config.json", &config(form));
        folder.write("tokenizer.json", &tokenizer());
        folder.write(
            "tokenizer_config.json",
            &json!({"eos_token":"<|im_end|>",
            "added_tokens_decoder":{"6":{"content":"<tts_pad>","special":true}}}),
        );
        folder
    }

    fn write(&self, name: &str, value: &Value) {
        fs::write(self.path.join(name), value.to_string()).unwrap();
    }

    fn write_header(&mut self) {
        let header = Value::Object(self.header.clone()).to_string();
        let ends = self
            .header
            .values()
            .map(|e| e["data_offsets"][1].as_u64().unwrap());
        self.data = 8 + header.len() as u64;
        let length = self.data + ends.max().unwrap();
        let mut file = sparse(&self.path.join("model.safetensors"), length);
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
    }

    /// Writes bytes into the tensor of the trunk with this name.
    fn put(&self, name: &str, at: u64, bytes: &[u8]) {
        let model = match self.form {
            Form::Original => "model.language_model",
            _ => "language_model.model",
        };
        let start = self.header[&format!("{model}.{name}")]["data_offsets"][0]
            .as_u64()
            .unwrap();
        let mut file = File::options()
            .write(true)
            .open(self.path.join("model.safetensors"))
            .unwrap();
        file.seek(SeekFrom::Start(self.data + start + at)).unwrap();
        file.write_all(bytes).unwrap();
    }

    fn open(&self) -> (Checkpoint, Directory) {
        let mut checkpoint = qwen35::open(&self.path).unwrap();
        let length = checkpoint.length();
        let directory = inspect(&mut checkpoint, length).unwrap();
        bind(&directory).unwrap();
        (checkpoint, directory)
    }

    fn error(&self) -> String {
        qwen35::open(&self.path)
            .err()
            .expect("a refusal")
            .to_string()
    }
}

fn config(form: Form) -> Value {
    let mut config = json!({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
        "hidden_size":4096,"num_hidden_layers":32,"vocab_size":248_320,"num_attention_heads":16,
        "num_key_value_heads":4,"linear_num_key_heads":16,"linear_num_value_heads":32,
        "full_attention_interval":4,"rms_norm_eps":1e-6,"hidden_act":"silu",
        "rope_parameters":{"rope_theta":10_000_000,"partial_rotary_factor":0.25}}});
    if form == Form::Quantized {
        config["quantization"] = json!({"group_size":64,"bits":4,"mode":"affine"});
        config["quantization_config"] = config["quantization"].clone();
    }
    config
}

fn tokenizer() -> Value {
    json!({"pre_tokenizer":{"pretokenizers":[{"type":"Split","pattern":{"Regex":SPLIT}}]},
        "model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":[["a","b"]]},
        "added_tokens":[{"id":3,"content":"<|im_end|>","special":true},
            {"id":4,"content":"<think>","special":false},
            {"id":5,"content":"<|fim_pad|>","special":false}]})
}

/// The numbers of `rows` rows of a tensor from `first` on.
fn rows(
    checkpoint: &mut Checkpoint,
    directory: &Directory,
    name: &str,
    first: u64,
    rows: u64,
) -> Vec<f32> {
    let tensor = directory.tensors.iter().find(|t| t.name == name).unwrap();
    let count: u64 = tensor.dimensions[1..].iter().product();
    let row = tensor.bytes / count;
    checkpoint
        .seek(SeekFrom::Start(tensor.offset + first * row))
        .unwrap();
    let mut bytes = vec![0; (rows * row) as usize];
    checkpoint.read_exact(&mut bytes).unwrap();
    if tensor.kind == TensorType::F32 {
        return bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
    }
    let blocks = bytes.as_chunks::<34>().0.iter();
    let numbers = blocks.flat_map(|block| {
        let half = u32::from(u16::from_le_bytes([block[0], block[1]]));
        let scale = if half == 0 {
            0.
        } else {
            f32::from_bits((half << 13) + (112 << 23))
        };
        block[2..]
            .iter()
            .map(move |code| f32::from(*code as i8) * scale)
    });
    numbers.collect()
}

/// Value heads 0, 2, 4, … come first, then 1, 3, 5, …
fn head(index: usize) -> usize {
    if index < 16 {
        2 * index
    } else {
        2 * (index - 16) + 1
    }
}

fn close(value: f32, expected: f32) {
    assert!(
        (value - expected).abs() <= expected.abs() / 250.,
        "{value} is not {expected}"
    );
}

/// Writes numbers that say where they come from, and reads them in the engine's order.
fn orders_and_changes(form: Form) {
    let folder = Folder::new(form);
    let attention = |name: &str| format!("layers.0.linear_attn.{name}");
    for head in 0..64u64 {
        let number = bf16(head as f32 + 1.);
        folder.put(
            &attention("in_proj_qkv.weight"),
            (head * 128 + 7) * 8192,
            &number,
        );
        let minus = bf16(-(head as f32) - 1.);
        folder.put(
            &attention("conv1d.weight"),
            (head * 128 + 9) * 8,
            &[number, minus, number, minus].concat(),
        );
        if head < 32 {
            folder.put(
                &attention("in_proj_z.weight"),
                (head * 128 + 127) * 8192,
                &number,
            );
            folder.put(&attention("in_proj_a.weight"), head * 8192, &number);
            folder.put(&attention("in_proj_b.weight"), head * 8192, &minus);
            folder.put(
                &attention("out_proj.weight"),
                5 * 8192 + (head * 128 + 64) * 2,
                &number,
            );
            folder.put(
                &attention("A_log"),
                head * 4,
                &(head as f32 / 8.).to_le_bytes(),
            );
            folder.put(&attention("dt_bias"), head * 2, &number);
        }
    }
    folder.put("layers.0.input_layernorm.weight", 4094 * 2, &bf16(0.5));
    folder.put("layers.3.self_attn.q_norm.weight", 0, &bf16(0.25));
    folder.put(&attention("norm.weight"), 0, &bf16(0.5));
    folder.put("norm.weight", 0, &bf16(-0.5));
    folder.put(
        "layers.31.mlp.down_proj.weight",
        (4095 * 12_288 + 12_287) * 2,
        &bf16(3.),
    );

    let (mut checkpoint, directory) = folder.open();
    assert_eq!(checkpoint.formats(), ["BF16"]);
    assert!(!checkpoint.rounds_again());
    let mut read = |name: &str, first, count| rows(&mut checkpoint, &directory, name, first, count);
    for index in 0..64 {
        let from = if index < 32 {
            index
        } else {
            32 + head(index - 32)
        };
        close(
            read("blk.0.attn_qkv.weight", index as u64 * 128 + 7, 1)[0],
            from as f32 + 1.,
        );
        let n = from as f32 + 1.;
        assert_eq!(
            read("blk.0.ssm_conv1d.weight", index as u64 * 128 + 9, 1),
            [n, -n, n, -n]
        );
    }
    let output = read("blk.0.ssm_out.weight", 5, 1);
    let (a, bias) = (read("blk.0.ssm_a", 0, 1), read("blk.0.ssm_dt.bias", 0, 1));
    for index in 0..32 {
        let n = head(index) as f32 + 1.;
        close(
            read("blk.0.attn_gate.weight", index as u64 * 128 + 127, 1)[0],
            n,
        );
        close(read("blk.0.ssm_alpha.weight", index as u64, 1)[0], n);
        close(read("blk.0.ssm_beta.weight", index as u64, 1)[0], -n);
        close(output[index * 128 + 64], n);
        assert_eq!(output[index * 128 + 65], 0.);
        assert_eq!(a[index], -(f64::from(head(index) as f32 / 8.).exp()) as f32);
        assert_eq!(bias[index], n);
    }
    // The original stores these norms less one.
    let one = if form == Form::Original { 1. } else { 0. };
    assert_eq!(
        read("blk.0.attn_norm.weight", 0, 1)[4094..],
        [0.5 + one, one]
    );
    assert_eq!(read("blk.3.attn_q_norm.weight", 0, 1)[0], 0.25 + one);
    assert_eq!(read("output_norm.weight", 0, 1)[0], -0.5 + one);
    assert_eq!(read("blk.0.ssm_norm.weight", 0, 1)[..2], [0.5, 0.]);
    close(read("blk.31.ffn_down.weight", 4095, 1)[12_287], 3.);
}

#[test]
fn the_original_gives_the_order_and_the_numbers_of_the_engine() {
    orders_and_changes(Form::Original);
}

#[test]
fn an_mlx_conversion_gives_the_same() {
    orders_and_changes(Form::Mlx);
}

#[test]
fn a_quantized_mlx_model_stays_within_half_a_step() {
    let folder = Folder::new(Form::Quantized);
    // Row 3 of a product, and a column group that changes its place.
    let codes: Vec<u8> = (0..32u32).map(|i| (i * 73 + 5) as u8).collect();
    for (name, row) in [
        ("layers.1.mlp.up_proj", 3u64),
        ("layers.1.linear_attn.out_proj", 3),
    ] {
        folder.put(&format!("{name}.weight"), row * 2048 + 4 * 32, &codes);
        folder.put(&format!("{name}.scales"), (row * 64 + 4) * 2, &bf16(-0.25));
        folder.put(&format!("{name}.biases"), (row * 64 + 4) * 2, &bf16(2.));
    }
    let (mut checkpoint, directory) = folder.open();
    assert_eq!(checkpoint.formats(), ["MLX 4-bit"]);
    assert!(checkpoint.rounds_again());
    // Groups 4 and 5 are value head 2, which the engine takes as its second.
    for (name, at) in [("blk.1.ffn_up.weight", 256), ("blk.1.ssm_out.weight", 128)] {
        let row = rows(&mut checkpoint, &directory, name, 3, 1);
        for (i, value) in row.iter().enumerate() {
            let expected = match i.checked_sub(at).filter(|i| *i < 64) {
                Some(i) => 2. - 0.25 * f32::from(codes[i / 2] >> (i % 2 * 4) & 15),
                None => 0.,
            };
            // The largest number of a block is at most 2 here.
            assert!(
                (value - expected).abs() <= 2. / 253.,
                "{name} {i}: {value}, {expected}"
            );
        }
    }
}

#[test]
fn the_tokenizer_is_the_one_of_the_gguf() {
    let folder = Folder::new(Form::Original);
    let (mut checkpoint, _) = folder.open();
    let length = checkpoint.length();
    let data = read_tokenizer(&mut checkpoint, length).unwrap();
    assert_eq!(data.tokens.len(), 248_320);
    let texts = [
        "a",
        "b",
        "ab",
        "<|im_end|>",
        "<think>",
        "<|fim_pad|>",
        "<tts_pad>",
        "[PAD7]",
    ];
    assert_eq!(data.tokens[..8], texts);
    assert_eq!(data.token_types[..8], [1, 1, 1, 3, 4, 3, 3, 5]);
    assert_eq!((data.merges, data.eos), (vec!["a b".to_owned()], 3));

    let mut file = tokenizer();
    file["model"]["merges"] = json!(["a b"]);
    folder.write("tokenizer.json", &file);
    assert_eq!(
        read_tokenizer(&mut folder.open().0, length).unwrap().merges,
        ["a b"]
    );
    file["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!("\\s+");
    folder.write("tokenizer.json", &file);
    assert!(folder.error().contains("qwen35 byte-BPE tokenizer"));
}

#[test]
fn any_split_of_the_reads_gives_the_same_bytes() {
    let folder = Folder::new(Form::Original);
    for row in 0..12_288u64 {
        folder.put(
            "layers.0.mlp.up_proj.weight",
            row * 8192,
            &bf16((row % 200) as f32),
        );
    }
    let (mut checkpoint, directory) = folder.open();
    let tensor = directory
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.ffn_up.weight")
        .unwrap();
    let mut whole = vec![0; tensor.bytes as usize];
    checkpoint.seek(SeekFrom::Start(tensor.offset)).unwrap();
    checkpoint.read_exact(&mut whole).unwrap();
    assert!(whole.iter().any(|b| *b != 0));
    let mut part = vec![0; 300_000];
    for at in [
        0,
        1,
        4351,
        16_777_000,
        16_777_216,
        40_000_001,
        whole.len() - part.len(),
    ] {
        checkpoint
            .seek(SeekFrom::Start(tensor.offset + at as u64))
            .unwrap();
        checkpoint.read_exact(&mut part).unwrap();
        assert!(part == whole[at..at + part.len()], "{at}");
    }
    // Over the end of the tensor, its padding and the start of the next one, and at the end.
    let all = checkpoint.seek(SeekFrom::End(-5)).unwrap();
    assert_eq!(
        (all + 5, checkpoint.read_to_end(&mut part).unwrap()),
        (checkpoint.length(), 5)
    );
    assert!(checkpoint
        .seek(SeekFrom::Current(-1_000_000_000_000))
        .is_err());
}

#[test]
fn the_fingerprint_follows_the_weights_and_not_the_parts_left_out() {
    let folder = Folder::new(Form::Original);
    let fingerprint = || folder.open().0.fingerprint().unwrap();
    let first = fingerprint();
    assert_eq!(first, fingerprint());
    fs::write(folder.path.join("chat_template.jinja"), "{{ messages }}").unwrap();
    let template = fingerprint();
    assert_ne!(first, template);
    folder.put("layers.9.mlp.up_proj.weight", 100, &bf16(1.));
    assert_ne!(template, fingerprint());
}

#[test]
fn shards_are_read_through_their_index() {
    let folder = Folder::new(Form::Mlx);
    let fingerprint = folder.open().0.fingerprint().unwrap();
    fs::rename(
        folder.path.join("model.safetensors"),
        folder.path.join("model-1.safetensors"),
    )
    .unwrap();
    assert!(!is_checkpoint(&folder.path));
    let index = |file: &str| json!({"weight_map":{"language_model.model.norm.weight":file}});
    folder.write(
        "model.safetensors.index.json",
        &index("model-1.safetensors"),
    );
    assert!(is_checkpoint(&folder.path));
    assert_eq!(folder.open().0.fingerprint().unwrap(), fingerprint);
    folder.write(
        "model.safetensors.index.json",
        &index("../model-1.safetensors"),
    );
    assert!(folder.error().contains("outside the folder"));
    folder.write(
        "model.safetensors.index.json",
        &index("model-2.safetensors"),
    );
    assert!(folder.error().contains("model-2.safetensors"));
}

#[test]
fn what_cannot_be_read_is_refused_by_name() {
    let mut folder = Folder::new(Form::Original);
    let change = |name: &str, value: Value| {
        let mut config = config(Form::Original);
        config[name] = value;
        folder.write("config.json", &config);
        folder.error()
    };
    assert!(change("quantization_config", json!({"quant_method":"awq"})).contains("awq"));
    assert!(change("quantization", json!({"mode":"nf4"})).contains("nf4"));
    assert!(change("text_config", json!({"model_type":"llama"})).contains("llama"));
    let mut small = config(Form::Original)["text_config"].clone();
    small["hidden_size"] = json!(2048);
    assert!(change("text_config", small).contains("hidden_size"));
    folder.write("config.json", &config(Form::Original));

    let up = "model.language_model.layers.4.mlp.up_proj.weight";
    let entry = folder.header[up].clone();
    folder.header[up]["dtype"] = json!("F8_E4M3");
    folder.write_header();
    assert!(folder.error().contains("F8_E4M3"));
    folder.header[up] = entry.clone();
    folder.header[up]["shape"] = json!([4096, 12_288]);
    folder.write_header();
    assert!(folder.error().contains("layers.4.mlp.up_proj.weight"));
    folder.header.remove(up);
    folder.write_header();
    assert!(folder
        .error()
        .contains("Missing tensor layers.4.mlp.up_proj.weight"));
    folder.header.insert(up.into(), entry.clone());
    folder
        .header
        .insert("model.language_model.layers.4.extra".into(), entry);
    folder.write_header();
    assert!(folder.error().contains("Unexpected tensor layers.4.extra"));

    let file = File::options()
        .write(true)
        .open(folder.path.join("model.safetensors"))
        .unwrap();
    file.set_len(1_000_000).unwrap();
    assert!(folder.error().contains("Download the file again"));
}
