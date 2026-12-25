//! A small made model: the real shapes and formats with pseudo-random weights, but
//! four blocks, 4,096 tokens and 24 experts for each block that a row can choose.
#![allow(dead_code)]

#[path = "qwen4.rs"]
mod qwen4;

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::gguf::{self, Directory, Tensor};
use lwie_qwen4_metal::ngram::store::{END_TOKEN, ROW_BYTES};
use lwie_qwen4_metal::qwen4::{bind, Mixer, Prediction, Trunk, EXPERTS, WIDTH};
use lwie_qwen4_metal::reference::{ngram_rows, Config, Reference};
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;

pub const BLOCKS: usize = 4;
pub const VOCABULARY: u32 = 4096;
/// The blocks whose rows are captured, in place of those that the draft reads.
pub const CAPTURES: [usize; 2] = [0, 2];
/// Slots for the experts of an engine.
pub const SLOTS: usize = 256;
/// Pairs of experts whose router rows have opposite signs. Half of the paired
/// experts have a positive score, and the others of a block score zero or less.
const PAIRS: usize = 12;

struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn values(&mut self, count: usize, center: f32, size: f32) -> Vec<f32> {
        (0..count).map(|_| center + size * ((self.next() >> 40) as f32 / 8_388_608.0 - 1.0)).collect()
    }

    /// Any codes, with scales that keep the products of a normed row near one.
    fn blocks(&mut self, format: Format, bytes: usize) -> Vec<u8> {
        let mut all: Vec<u8> = (0..bytes.div_ceil(8)).flat_map(|_| self.next().to_le_bytes()).collect();
        all.truncate(bytes);
        for block in all.chunks_exact_mut(format.block_bytes()) {
            let more = self.next() as u16 & 0x3FF;
            let mut half = |at: usize, exponent: u16| block[at..at + 2].copy_from_slice(&(exponent | more).to_le_bytes());
            match format {
                Format::Q6_K => half(208, 0x0400),
                Format::Q5_K => {
                    half(0, 0x0400);
                    half(2, 0x1400);
                }
                Format::Q4_K => {
                    half(0, 0x1000);
                    half(2, 0x2000);
                }
                Format::IQ4_NL => half(0, 0x2000),
                _ => half(0, 0x1000),
            }
        }
        all
    }
}

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// The files, which the drop removes, and what a cut trunk needs to name.
pub struct Small {
    files: qwen4::Files,
    pub directory: Directory,
    embedding: Tensor,
    output: Tensor,
}

impl Small {
    /// With the n-gram rows of `text`. The rows of other texts are zeros.
    pub fn new(text: &[u32]) -> Self {
        let files = qwen4::Files::new(&qwen4::model());
        let directory = gguf::open(&files.first()).unwrap();
        let cut = |tensor: &Tensor| Tensor {
            dimensions: vec![WIDTH, VOCABULARY.into()],
            bytes: tensor.bytes / tensor.dimensions[1] * u64::from(VOCABULARY),
            ..tensor.clone()
        };
        let trunk = bind(&directory).unwrap().trunk;
        let (embedding, output) = (cut(trunk.embedding), cut(trunk.output));
        let small = Self { files, embedding, output, directory };
        small.fill(text);
        small
    }

    pub fn trunk(&self) -> Trunk<'_> {
        let mut trunk = bind(&self.directory).unwrap().trunk;
        trunk.layers.truncate(BLOCKS);
        (trunk.embedding, trunk.output) = (&self.embedding, &self.output);
        trunk
    }

    fn prediction(&self) -> Prediction<'_> {
        bind(&self.directory).unwrap().prediction
    }

    pub fn reference(&self) -> Reference<'_> {
        let files = [self.files.first(), self.files.second()];
        Reference::new(Config::supported(&self.directory).unwrap(), self.trunk(), self.prediction(), &files).unwrap()
    }

    fn fill(&self, text: &[u32]) {
        let files: Vec<_> = self.directory.parts.iter()
            .map(|part| OpenOptions::new().write(true).open(&part.path).unwrap()).collect();
        let write = |tensor: &Tensor, start: usize, bytes: &[u8]| {
            files[tensor.part].write_all_at(bytes, tensor.offset + start as u64).unwrap();
        };
        let mut numbers = Numbers(0x9e37_79b9_7f4a_7c15);
        let mut stored = |tensor: &Tensor| write(tensor, 0, &numbers.blocks(tensor.format, tensor.bytes as usize));
        let trunk = self.trunk();
        [trunk.embedding, trunk.output, trunk.output_mix.down, trunk.output_mix.up].into_iter().for_each(&mut stored);
        for layer in &trunk.layers {
            [layer.mixer_mix.down, layer.mixer_mix.up, layer.expert_mix.down, layer.expert_mix.up].into_iter().for_each(&mut stored);
            match &layer.mixer {
                Mixer::Recurrent(own) => [own.qkv_gate, own.beta_alpha, own.output].into_iter().for_each(&mut stored),
                Mixer::Attention(own) => [own.q, own.k, own.v, own.output].into_iter().for_each(&mut stored),
            }
        }

        // Codes of Q8_0 have no factor of their own as those of the experts have, so with
        // the same scales the shared expert would vanish beside the chosen ones.
        for layer in &trunk.layers {
            for tensor in [layer.experts.shared_gate, layer.experts.shared_up, layer.experts.shared_down] {
                let mut bytes = numbers.blocks(tensor.format, tensor.bytes as usize);
                for block in bytes.chunks_exact_mut(tensor.format.block_bytes()) {
                    let scale = u16::from_le_bytes([block[0], block[1]]) + 0x1000;
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                }
                write(tensor, 0, &bytes);
            }
        }

        let mut numbers = Numbers(7);
        let mut plain = |tensor: &Tensor, center: f32, size: f32| {
            let count = tensor.dimensions.iter().product::<u64>() as usize;
            let values = numbers.values(count, center, size);
            let bytes: Vec<u8> = match tensor.format {
                Format::F32 => floats(&values),
                Format::BF16 => values.iter().flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect(),
                // F16 between 2^-3 and 2^-1, of either sign.
                _ => values.iter().flat_map(|value| {
                    ((0x3000 + (value.abs() * 2047.0) as u16) | (u16::from(*value < 0.0) << 15)).to_le_bytes()
                }).collect(),
            };
            write(tensor, 0, &bytes);
        };
        plain(trunk.output_mix.norm, 1.0, 0.25);
        for layer in &trunk.layers {
            plain(layer.mixer_mix.norm, 1.0, 0.25);
            plain(layer.expert_mix.norm, 1.0, 0.25);
            plain(layer.experts.shared_router, 0.0, 0.05);
            match &layer.mixer {
                Mixer::Recurrent(own) => {
                    plain(own.convolution, 0.0, 0.5);
                    plain(own.a, -1.0, 0.5);
                    plain(own.dt_bias, 0.0, 1.0);
                    plain(own.norm, 1.0, 0.25);
                }
                Mixer::Attention(own) => {
                    for norm in [own.q_norm, own.k_norm, own.indexer_q_norm, own.indexer_k_norm] {
                        plain(norm, 1.0, 0.25);
                    }
                    plain(own.indexer_q, 0.0, 0.05);
                    plain(own.indexer_k, 0.0, 0.05);
                }
            }
        }
        let ngram = &trunk.ngram;
        plain(ngram.key, 0.0, 0.05);
        plain(ngram.value, 0.0, 0.05);
        plain(ngram.convolution, 0.0, 1.0);
        for norm in [ngram.key_norm, ngram.query_norm, ngram.convolution_norm] {
            plain(norm, 1.0, 0.25);
        }

        let mut numbers = Numbers(11);
        for (block, layer) in trunk.layers.iter().enumerate() {
            let width = WIDTH as usize;
            let mut router = vec![0.0; width * EXPERTS as usize];
            for pair in 0..PAIRS {
                let row = numbers.values(width, 0.0, 0.05);
                for (half, sign) in [(0, 1.0), (1, -1.0)] {
                    let expert = ((pair + half * PAIRS) * 37 + block) % EXPERTS as usize;
                    router[expert * width..][..width].iter_mut().zip(&row).for_each(|(to, from)| *to = sign * from);
                    for tensor in [layer.experts.gate, layer.experts.up, layer.experts.down] {
                        let bytes = (tensor.bytes / EXPERTS) as usize;
                        write(tensor, expert * bytes, &numbers.blocks(tensor.format, bytes));
                    }
                }
            }
            write(layer.experts.router, 0, &floats(&router));
        }

        for position in 0..text.len() {
            let rows = ngram_rows(text, position, END_TOKEN, ngram.layer_multipliers, ngram.head_offsets, ngram.head_vocab_sizes);
            for row in rows {
                let packed = Numbers(row + 1).blocks(Format::IQ4_NL, ROW_BYTES);
                write(ngram.table, row as usize * ROW_BYTES, &packed);
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::engine;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Small, CAPTURES, SLOTS};
    use lwie_qwen4_metal::dense::{Layout, Weights};
    use lwie_qwen4_metal::engine::{Engine, Settings};
    use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots};
    use lwie_qwen4_metal::files::ModelFiles;
    use lwie_qwen4_metal::metal::Device;
    use lwie_qwen4_metal::ngram::store::{Reads, RowStore};

    /// The captured blocks are `CAPTURES`, whatever `settings` say.
    pub fn engine(device: &Device, small: &Small, settings: Settings) -> Engine {
        let trunk = small.trunk();
        let files = ModelFiles::open(&small.directory).unwrap();
        let weights = Weights::load(device, &files, &Layout::new(&trunk)).unwrap();
        // Empty, so the first steps miss every expert that they use.
        let experts = ExpertFiles::open(&small.directory, &trunk, Reading::default()).unwrap();
        let store = Slots::new(device, experts, SLOTS, Box::new(Recent::new(SLOTS))).unwrap();
        let rows = RowStore::open(&small.directory, &trunk.ngram, 1 << 20, Reads::default()).unwrap();
        let settings = Settings { captures: CAPTURES.to_vec(), ..settings };
        // SAFETY: the weights are new and only this engine has them.
        unsafe { Engine::new(device, &weights, &trunk, store, rows, settings).unwrap() }
    }
}
