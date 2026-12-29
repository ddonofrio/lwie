//! Accepts exactly the tensors and metadata of the supported Qwen4-35B-A3B file.

use crate::decode::Format::{self, BF16, F16, F32, IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::gguf::{Directory, Tensor, Value};
use std::{collections::HashMap, error::Error, fmt};

pub const WIDTH: u64 = 2048;
pub const VOCABULARY: u64 = 248_320;
/// Trunk blocks. The prediction block follows them.
pub const LAYERS: usize = 40;
pub const PREDICTION_BLOCK: usize = LAYERS;
/// Every fourth block has full attention, the others are recurrent.
pub const ATTENTION_INTERVAL: usize = 4;
pub const STREAMS: u64 = 4;
/// Width of all hyper-connection streams together.
pub const STREAM_WIDTH: u64 = WIDTH * STREAMS;
pub const MIX_RANK: u64 = 256;
pub const EXPERTS: u64 = 256;
pub const EXPERT_WIDTH: u64 = 512;
pub const HEADS: u64 = 16;
pub const KV_HEADS: u64 = 2;
pub const HEAD: u64 = 256;
pub const INDEXER_HEADS: u64 = 4;
pub const INDEXER_HEAD: u64 = 128;
pub const RECURRENT_HEAD: u64 = 128;
pub const RECURRENT_RANK: u64 = 32;
pub const RECURRENT_QKV: u64 = 8192;
pub const RECURRENT_VALUES: u64 = RECURRENT_HEAD * RECURRENT_RANK;
pub const CONVOLUTION: u64 = 4;
pub const NGRAM_BLOCK: usize = 1;
pub const NGRAM_WIDTH: u64 = 128;
pub const NGRAM_ROWS: u64 = 160_003_584;
pub const NGRAM_SIZE: usize = 3;
pub const NGRAM_HEADS: usize = 16;

#[derive(Debug, PartialEq, Eq)]
pub struct LayoutError(pub String);
impl fmt::Display for LayoutError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.0)
    }
}
impl Error for LayoutError {}

type Result<T> = std::result::Result<T, LayoutError>;

/// A low-rank mix of the hyper-connection streams. Inside a block, `down` also
/// holds the four inject rows after the mix's own rows.
#[derive(Debug)]
pub struct Mix<'a> {
    pub norm: &'a Tensor,
    pub down: &'a Tensor,
    pub up: &'a Tensor,
}

/// The routed experts, stacked in three tensors, and the shared one.
#[derive(Debug)]
pub struct Experts<'a> {
    pub router: &'a Tensor,
    pub gate: &'a Tensor,
    pub up: &'a Tensor,
    pub down: &'a Tensor,
    pub shared_router: &'a Tensor,
    pub shared_gate: &'a Tensor,
    pub shared_up: &'a Tensor,
    pub shared_down: &'a Tensor,
}

#[derive(Debug)]
pub struct Attention<'a> {
    pub q: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub output: &'a Tensor,
    pub q_norm: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub indexer_q: &'a Tensor,
    pub indexer_k: &'a Tensor,
    pub indexer_q_norm: &'a Tensor,
    pub indexer_k_norm: &'a Tensor,
}

#[derive(Debug)]
pub struct Recurrent<'a> {
    pub qkv_gate: &'a Tensor,
    pub convolution: &'a Tensor,
    pub beta_alpha: &'a Tensor,
    pub a: &'a Tensor,
    pub dt_bias: &'a Tensor,
    pub norm: &'a Tensor,
    pub output: &'a Tensor,
}

#[derive(Debug)]
pub enum Mixer<'a> {
    Recurrent(Recurrent<'a>),
    Attention(Attention<'a>),
}

#[derive(Debug)]
pub struct Layer<'a> {
    pub mixer_mix: Mix<'a>,
    pub mixer: Mixer<'a>,
    pub expert_mix: Mix<'a>,
    pub experts: Experts<'a>,
}

/// The n-gram embedding that enters at `NGRAM_BLOCK`.
#[derive(Debug)]
pub struct Ngram<'a> {
    /// The only tensor of the second file.
    pub table: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
    pub convolution: &'a Tensor,
    pub convolution_norm: &'a Tensor,
    pub key_norm: &'a Tensor,
    pub query_norm: &'a Tensor,
    pub layer_multipliers: &'a [u64],
    pub head_offsets: &'a [u64],
    pub head_vocab_sizes: &'a [u64],
}

#[derive(Debug)]
pub struct Trunk<'a> {
    pub embedding: &'a Tensor,
    pub layers: Vec<Layer<'a>>,
    pub ngram: Ngram<'a>,
    pub output_mix: Mix<'a>,
    pub output: &'a Tensor,
}

/// The model's own prediction block, `blk.40`.
#[derive(Debug)]
pub struct Prediction<'a> {
    pub projection: &'a Tensor,
    pub embedding_norm: &'a Tensor,
    pub hidden_norm: &'a Tensor,
    pub mixer_mix: Mix<'a>,
    pub attention: Attention<'a>,
    pub expert_mix: Mix<'a>,
    pub experts: Experts<'a>,
    pub output_mix: Mix<'a>,
}

#[derive(Debug)]
pub struct ModelLayout<'a> {
    pub trunk: Trunk<'a>,
    pub prediction: Prediction<'a>,
    pub recurrent_layers: &'a [u64],
    pub compress_ratios: &'a [u64],
}

/// The integer keys of the supported file, under `qwen4exp.`.
const INTEGERS: [(&str, u64); 32] = [
    ("block_count", 41),
    ("nextn_predict_layers", 1),
    ("context_length", 1_048_576),
    ("embedding_length", WIDTH),
    ("attention.head_count", HEADS),
    ("attention.head_count_kv", KV_HEADS),
    ("attention.key_length", HEAD),
    ("attention.value_length", HEAD),
    ("expert_count", EXPERTS),
    ("expert_used_count", 8),
    ("expert_feed_forward_length", EXPERT_WIDTH),
    ("expert_shared_feed_forward_length", EXPERT_WIDTH),
    ("full_attention_interval", ATTENTION_INTERVAL as u64),
    ("hyper_connection.count", STREAMS),
    ("hyper_connection.low_rank", MIX_RANK),
    ("attention.indexer.head_count", INDEXER_HEADS),
    ("attention.indexer.key_length", INDEXER_HEAD),
    ("attention.indexer.top_k", 2048),
    ("ssm.conv_kernel", CONVOLUTION),
    ("ssm.state_size", RECURRENT_HEAD),
    ("ssm.group_count", 16),
    ("ssm.time_step_rank", RECURRENT_RANK),
    ("ssm.inner_size", RECURRENT_VALUES),
    ("rope.freq_base", 10_000_000),
    ("rope.dimension_count", 64),
    ("ple.ngram_size", NGRAM_SIZE as u64),
    ("ple.heads_per_ngram", 8),
    ("ple.conv_kernel", CONVOLUTION),
    ("ple.eos_token_id", 248_044),
    ("ple.image_token_id", 248_056),
    ("embedding_length_per_layer_input", NGRAM_WIDTH),
    // An array of one block in the file.
    ("ple.layers", NGRAM_BLOCK as u64),
];

const PREDICTION_REQUIRED: &str =
    "The supported file includes the model's own prediction block, blk.40, and this module requires it";

fn check_metadata(directory: &Directory) -> Result<()> {
    for (key, expected) in INTEGERS {
        let found = directory.metadata.get(&format!("qwen4exp.{key}"));
        let shown = match found {
            Some(Value::Integer(value)) if *value == expected => continue,
            Some(Value::Float(value)) if key == "rope.freq_base" && *value == expected as f64 => {
                continue
            }
            Some(Value::Integers(values)) if key == "ple.layers" && *values == [expected] => {
                continue
            }
            Some(Value::Integer(value)) => value.to_string(),
            Some(Value::Float(value)) => value.to_string(),
            Some(Value::Integers(values)) => format!("{values:?}"),
            Some(Value::Text(value)) => value.clone(),
            Some(Value::Skipped) => "a value of another type".into(),
            None => "missing".into(),
        };
        let reason = match key {
            "block_count" | "nextn_predict_layers" => format!(". {PREDICTION_REQUIRED}"),
            _ => String::new(),
        };
        return Err(LayoutError(format!(
            "Metadata qwen4exp.{key} is {shown}; expected {expected}{reason}"
        )));
    }
    Ok(())
}

fn array<'a>(directory: &'a Directory, key: &str, length: usize) -> Result<&'a [u64]> {
    match directory.metadata.get(&format!("qwen4exp.{key}")) {
        Some(Value::Integers(values)) if values.len() == length => Ok(values),
        found => {
            let shown = match found {
                Some(Value::Integers(values)) => format!("has {} integers", values.len()),
                Some(_) => "is not a short array of non-negative integers".into(),
                None => "is missing".into(),
            };
            Err(LayoutError(format!(
                "Metadata qwen4exp.{key} {shown}; expected {length} integers"
            )))
        }
    }
}

struct Inputs<'a>(HashMap<&'a str, &'a Tensor>);

impl<'a> Inputs<'a> {
    fn take(&mut self, name: &str, dimensions: &[u64], format: Format) -> Result<&'a Tensor> {
        let tensor = self.0.remove(name).ok_or_else(|| {
            LayoutError(format!(
                "Missing tensor {name}; expected {dimensions:?} {format:?}"
            ))
        })?;
        if tensor.dimensions != dimensions || tensor.format != format {
            return Err(LayoutError(format!(
                "Tensor {name} has {:?} {:?}; expected {dimensions:?} {format:?}",
                tensor.dimensions, tensor.format,
            )));
        }
        Ok(tensor)
    }

    fn block(&mut self, index: usize) -> Block<'a, '_> {
        Block {
            inputs: self,
            index,
        }
    }
}

struct Block<'a, 'b> {
    inputs: &'b mut Inputs<'a>,
    index: usize,
}

impl<'a> Block<'a, '_> {
    /// The prediction block stores in Q5_K every matrix that the trunk quantizes.
    fn matrix(&mut self, suffix: &str, dimensions: &[u64], trunk: Format) -> Result<&'a Tensor> {
        self.get(
            suffix,
            dimensions,
            if self.index == PREDICTION_BLOCK {
                Q5_K
            } else {
                trunk
            },
        )
    }

    fn get(&mut self, suffix: &str, dimensions: &[u64], format: Format) -> Result<&'a Tensor> {
        self.inputs
            .take(&format!("blk.{}.{suffix}", self.index), dimensions, format)
    }

    fn mix(&mut self, part: &str) -> Result<Mix<'a>> {
        Ok(Mix {
            norm: self.get(&format!("hc_{part}_norm.weight"), &[STREAM_WIDTH], F32)?,
            down: self.matrix(
                &format!("hc_{part}_down_inject.weight"),
                &[STREAM_WIDTH, MIX_RANK + STREAMS],
                Q8_0,
            )?,
            up: self.matrix(
                &format!("hc_{part}_up.weight"),
                &[MIX_RANK, STREAM_WIDTH],
                Q6_K,
            )?,
        })
    }

    fn experts(&mut self) -> Result<Experts<'a>> {
        Ok(Experts {
            router: self.get("ffn_gate_inp.weight", &[WIDTH, EXPERTS], F32)?,
            gate: self.matrix(
                "ffn_gate_exps.weight",
                &[WIDTH, EXPERT_WIDTH, EXPERTS],
                IQ4_XS,
            )?,
            up: self.matrix(
                "ffn_up_exps.weight",
                &[WIDTH, EXPERT_WIDTH, EXPERTS],
                IQ4_XS,
            )?,
            down: self.matrix(
                "ffn_down_exps.weight",
                &[EXPERT_WIDTH, WIDTH, EXPERTS],
                Q4_K,
            )?,
            shared_router: self.get("ffn_gate_inp_shexp.weight", &[WIDTH], F32)?,
            shared_gate: self.matrix("ffn_gate_shexp.weight", &[WIDTH, EXPERT_WIDTH], Q8_0)?,
            shared_up: self.matrix("ffn_up_shexp.weight", &[WIDTH, EXPERT_WIDTH], Q8_0)?,
            shared_down: self.matrix("ffn_down_shexp.weight", &[EXPERT_WIDTH, WIDTH], Q8_0)?,
        })
    }

    fn attention(&mut self) -> Result<Attention<'a>> {
        Ok(Attention {
            // Queries and the output gate, interleaved per head.
            q: self.matrix("attn_q.weight", &[WIDTH, 2 * HEADS * HEAD], Q8_0)?,
            k: self.matrix("attn_k.weight", &[WIDTH, KV_HEADS * HEAD], Q8_0)?,
            v: self.matrix("attn_v.weight", &[WIDTH, KV_HEADS * HEAD], Q8_0)?,
            output: self.matrix("attn_output.weight", &[HEADS * HEAD, WIDTH], Q8_0)?,
            q_norm: self.get("attn_q_norm.weight", &[HEAD], F32)?,
            k_norm: self.get("attn_k_norm.weight", &[HEAD], F32)?,
            indexer_q: self.get(
                "indexer.q_proj.weight",
                &[WIDTH, INDEXER_HEADS * INDEXER_HEAD],
                BF16,
            )?,
            indexer_k: self.get("indexer.k_proj.weight", &[WIDTH, INDEXER_HEAD], BF16)?,
            indexer_q_norm: self.get("indexer.q_norm.weight", &[INDEXER_HEAD], F32)?,
            indexer_k_norm: self.get("indexer.k_norm.weight", &[INDEXER_HEAD], F32)?,
        })
    }

    fn recurrent(&mut self) -> Result<Recurrent<'a>> {
        Ok(Recurrent {
            qkv_gate: self.get(
                "attn_qkv_gate.weight",
                &[WIDTH, RECURRENT_QKV + RECURRENT_VALUES],
                Q5_K,
            )?,
            convolution: self.get("ssm_conv1d.weight", &[CONVOLUTION, RECURRENT_QKV], F32)?,
            beta_alpha: self.get("ssm_beta_alpha.weight", &[WIDTH, 2 * RECURRENT_RANK], Q8_0)?,
            a: self.get("ssm_a", &[RECURRENT_RANK], F32)?,
            dt_bias: self.get("ssm_dt.bias", &[RECURRENT_RANK], F32)?,
            norm: self.get("ssm_norm.weight", &[RECURRENT_HEAD], F32)?,
            output: self.get("ssm_out.weight", &[RECURRENT_VALUES, WIDTH], Q8_0)?,
        })
    }
}

fn bind_trunk<'a>(directory: &'a Directory, inputs: &mut Inputs<'a>) -> Result<Trunk<'a>> {
    let embedding = inputs.take("token_embd.weight", &[WIDTH, VOCABULARY], Q5_K)?;
    let output = inputs.take("output.weight", &[WIDTH, VOCABULARY], Q6_K)?;
    let output_mix = Mix {
        norm: inputs.take("output_hc_norm.weight", &[STREAM_WIDTH], F32)?,
        down: inputs.take("output_hc_down.weight", &[STREAM_WIDTH, MIX_RANK], Q8_0)?,
        up: inputs.take("output_hc_up.weight", &[MIX_RANK, STREAM_WIDTH], Q8_0)?,
    };
    let layers = (0..LAYERS)
        .map(|index| {
            let mut block = inputs.block(index);
            Ok(Layer {
                mixer_mix: block.mix("attn")?,
                mixer: if index % ATTENTION_INTERVAL == ATTENTION_INTERVAL - 1 {
                    Mixer::Attention(block.attention()?)
                } else {
                    Mixer::Recurrent(block.recurrent()?)
                },
                expert_mix: block.mix("ffn")?,
                experts: block.experts()?,
            })
        })
        .collect::<Result<_>>()?;

    let table = inputs.take(
        "per_layer_token_embd.weight",
        &[NGRAM_WIDTH, NGRAM_ROWS],
        IQ4_NL,
    )?;
    let mut block = inputs.block(NGRAM_BLOCK);
    let ngram = Ngram {
        table,
        key: block.get("ple_key.weight", &[WIDTH, STREAM_WIDTH], BF16)?,
        value: block.get("ple_value.weight", &[WIDTH, WIDTH], BF16)?,
        convolution: block.get("ple_conv1d.weight", &[CONVOLUTION, STREAM_WIDTH], F16)?,
        convolution_norm: block.get("ple_norm_conv.weight", &[STREAM_WIDTH], F32)?,
        key_norm: block.get("ple_norm_key.weight", &[STREAM_WIDTH], F32)?,
        query_norm: block.get("ple_norm_query.weight", &[STREAM_WIDTH], F32)?,
        layer_multipliers: array(directory, "ple.layer_multipliers", NGRAM_SIZE)?,
        head_offsets: array(directory, "ple.head_offsets", NGRAM_HEADS)?,
        head_vocab_sizes: array(directory, "ple.head_vocab_sizes", NGRAM_HEADS)?,
    };
    Ok(Trunk {
        embedding,
        layers,
        ngram,
        output_mix,
        output,
    })
}

fn bind_prediction<'a>(inputs: &mut Inputs<'a>) -> Result<Prediction<'a>> {
    let prefix = format!("blk.{PREDICTION_BLOCK}.");
    if !inputs.0.keys().any(|name| name.starts_with(&prefix)) {
        return Err(LayoutError(PREDICTION_REQUIRED.into()));
    }
    let mut block = inputs.block(PREDICTION_BLOCK);
    Ok(Prediction {
        projection: block.get("nextn.eh_proj.weight", &[2 * WIDTH, WIDTH], Q5_K)?,
        embedding_norm: block.get("nextn.enorm.weight", &[WIDTH], F32)?,
        hidden_norm: block.get("nextn.hnorm.weight", &[STREAM_WIDTH], F32)?,
        mixer_mix: block.mix("attn")?,
        attention: block.attention()?,
        expert_mix: block.mix("ffn")?,
        experts: block.experts()?,
        output_mix: Mix {
            norm: block.get("nextn.hc_head_norm.weight", &[STREAM_WIDTH], F32)?,
            down: block.get("nextn.hc_head_down.weight", &[STREAM_WIDTH, MIX_RANK], Q5_K)?,
            up: block.get("nextn.hc_head_up.weight", &[MIX_RANK, STREAM_WIDTH], Q5_K)?,
        },
    })
}

/// Matches the metadata and each tensor once. The trunk and the prediction block
/// are separate groups, and a tensor outside both is an error.
pub fn bind(directory: &Directory) -> Result<ModelLayout<'_>> {
    check_metadata(directory)?;
    let mut inputs = Inputs(HashMap::with_capacity(directory.tensors.len()));
    for tensor in &directory.tensors {
        if inputs.0.insert(&tensor.name, tensor).is_some() {
            return Err(LayoutError(format!("Duplicate tensor {}", tensor.name)));
        }
    }
    let trunk = bind_trunk(directory, &mut inputs)?;
    let prediction = bind_prediction(&mut inputs)?;
    if let Some(name) = inputs.0.keys().min() {
        return Err(LayoutError(format!("Unexpected tensor {name}")));
    }
    if let Some(tensor) = directory
        .tensors
        .iter()
        .find(|tensor| tensor.part != usize::from(std::ptr::eq(*tensor, trunk.ngram.table)))
    {
        return Err(LayoutError(format!(
            "Tensor {} is in the wrong file of the model",
            tensor.name
        )));
    }
    let bound = directory.tensors.len() as u64;
    if directory.declared_tensors != bound {
        return Err(LayoutError(format!(
            "Metadata split.tensors.count is {}; expected {bound}",
            directory.declared_tensors
        )));
    }
    Ok(ModelLayout {
        trunk,
        prediction,
        recurrent_layers: array(directory, "attention.recurrent_layers", LAYERS + 1)?,
        compress_ratios: array(directory, "attention.compress_ratios", LAYERS + 1)?,
    })
}
