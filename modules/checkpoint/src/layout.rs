//! A checkpoint as the bytes of a GGUF file. The header exists in memory. The bytes of a tensor
//! are made from the checkpoint when they are read, and are kept only for the next reads.

use crate::{
    invalid,
    position::read_exact_at,
    safetensors::{Dtype, Entry},
    values::{affine, quantize, widen, BLOCK, BLOCK_BYTES},
};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::thread;

const ALIGNMENT: u64 = 32;
/// Output bytes made at once. They and the numbers they come from are the only copy of weights.
const WINDOW: usize = 16 * 1024 * 1024;
/// Output bytes that are worth a thread.
const SHARE: usize = 256 * 1024;
/// Bytes of each part of a tensor that count for the fingerprint.
const SAMPLE: u64 = 4096;

/// Where the numbers of a tensor are.
pub enum Source {
    Plain(Entry, Dtype),
    /// MLX's `scale * code + bias`, with a scale and a bias for each group of a row.
    Affine {
        codes: Entry,
        scales: Entry,
        biases: Entry,
        dtype: Dtype,
        bits: usize,
    },
}

impl Source {
    fn parts(&self) -> Vec<&Entry> {
        match self {
            Self::Plain(entry, _) => vec![entry],
            Self::Affine {
                codes,
                scales,
                biases,
                ..
            } => vec![codes, scales, biases],
        }
    }
    /// The format, as a user reads it.
    pub fn name(&self) -> String {
        match self {
            Self::Plain(_, dtype) => dtype.name().into(),
            Self::Affine { bits, .. } => format!("MLX {bits}-bit"),
        }
    }
}

/// Which row, or which column, of the checkpoint an index of the engine's tensor takes.
#[derive(Clone, Copy)]
pub enum Order {
    Same,
    /// From `first` on, heads of `size` indices. The checkpoint groups the value heads by key
    /// head, and the engine takes the first value head of every key head, then the second.
    Heads {
        first: usize,
        size: usize,
        keys: usize,
        values: usize,
    },
}

impl Order {
    fn source(self, index: usize) -> usize {
        match self {
            Self::Heads {
                first,
                size,
                keys,
                values,
            } if index >= first => {
                let (head, rest) = ((index - first) / size, (index - first) % size);
                let (key, value) = (head % keys, head / keys);
                first + (key * (values / keys) + value) * size + rest
            }
            _ => index,
        }
    }
}

/// What a tensor of the engine holds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Q8_0,
    F32,
    /// FP32, one more than the checkpoint says.
    PlusOne,
    /// FP32, `-exp(x)`.
    NegativeExp,
}

pub struct Tensor {
    pub name: String,
    pub rows: usize,
    pub width: usize,
    /// As the GGUF says it, the width first.
    pub dimensions: Vec<u64>,
    pub kind: Kind,
    pub source: Source,
    pub row_order: Order,
    pub column_order: Order,
}

impl Tensor {
    fn row_bytes(&self) -> usize {
        match self.kind {
            Kind::Q8_0 => self.width / BLOCK * BLOCK_BYTES,
            _ => self.width * 4,
        }
    }
    fn bytes(&self) -> u64 {
        self.rows as u64 * self.row_bytes() as u64
    }
}

/// The metadata of a GGUF header.
#[derive(Default)]
pub struct Metadata {
    bytes: Vec<u8>,
    count: u64,
}

fn put_text(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend((text.len() as u64).to_le_bytes());
    bytes.extend(text.as_bytes());
}

impl Metadata {
    fn key(&mut self, key: &str, kind: u32) -> &mut Vec<u8> {
        self.count += 1;
        put_text(&mut self.bytes, key);
        self.bytes.extend(kind.to_le_bytes());
        &mut self.bytes
    }
    fn array(&mut self, key: &str, kind: u32, length: usize) -> &mut Vec<u8> {
        let bytes = self.key(key, 9);
        bytes.extend(kind.to_le_bytes());
        bytes.extend((length as u64).to_le_bytes());
        bytes
    }
    pub fn text(&mut self, key: &str, value: &str) {
        put_text(self.key(key, 8), value);
    }
    pub fn number(&mut self, key: &str, value: u32) {
        self.key(key, 4).extend(value.to_le_bytes());
    }
    pub fn texts(&mut self, key: &str, values: &[String]) {
        let bytes = self.array(key, 8, values.len());
        values.iter().for_each(|value| put_text(bytes, value));
    }
    pub fn numbers(&mut self, key: &str, values: &[i32]) {
        let bytes = self.array(key, 5, values.len());
        values.iter().for_each(|v| bytes.extend(v.to_le_bytes()));
    }
}

/// An open checkpoint. `Read` and `Seek` give the GGUF that the engine loads.
pub struct Checkpoint {
    files: Vec<File>,
    tensors: Vec<(u64, Tensor)>,
    header: Vec<u8>,
    length: u64,
    position: u64,
    /// The bytes made last, and where they start.
    window: (u64, Vec<u8>),
    threads: usize,
}

impl Checkpoint {
    pub(crate) fn new(files: Vec<File>, tensors: Vec<Tensor>, metadata: Metadata) -> Self {
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend((tensors.len() as u64).to_le_bytes());
        header.extend(metadata.count.to_le_bytes());
        header.extend(metadata.bytes);
        let (mut end, mut offsets) = (0, Vec::with_capacity(tensors.len()));
        for tensor in &tensors {
            put_text(&mut header, &tensor.name);
            header.extend((tensor.dimensions.len() as u32).to_le_bytes());
            tensor
                .dimensions
                .iter()
                .for_each(|d| header.extend(d.to_le_bytes()));
            let kind = if tensor.kind == Kind::Q8_0 { 8u32 } else { 0 };
            header.extend(kind.to_le_bytes());
            header.extend(u64::to_le_bytes(end));
            offsets.push(end);
            end = (end + tensor.bytes()).next_multiple_of(ALIGNMENT);
        }
        header.resize(header.len().next_multiple_of(ALIGNMENT as usize), 0);
        let data = header.len() as u64;
        Self {
            files,
            tensors: offsets.into_iter().map(|n| n + data).zip(tensors).collect(),
            header,
            length: data + end,
            position: 0,
            window: (0, Vec::new()),
            threads: thread::available_parallelism().map_or(1, |n| n.get()),
        }
    }

    /// The bytes of the GGUF, its header included.
    pub fn length(&self) -> u64 {
        self.length
    }

    /// The bytes from the start to the first tensor.
    pub fn header(&self) -> &[u8] {
        &self.header
    }

    /// The formats that the matrices of the checkpoint have, each once.
    pub fn formats(&self) -> Vec<String> {
        let matrices = self.tensors.iter().filter(|(_, t)| t.kind == Kind::Q8_0);
        let mut names: Vec<_> = matrices.map(|(_, t)| t.source.name()).collect();
        names.sort();
        names.dedup();
        names
    }

    /// Whether a matrix was quantized before, so that Q8_0 rounds its weights a second time.
    pub fn rounds_again(&self) -> bool {
        let mut sources = self.tensors.iter().map(|(_, t)| &t.source);
        sources.any(|s| matches!(s, Source::Affine { .. }))
    }

    /// Identifies the model: the tokenizer, the template, every tensor with its format, and the
    /// first 4 KiB of each. Two fine-tunes of a model differ there. How the publisher split the
    /// files does not count, and neither do the parts that the engine leaves out. It is not a
    /// checksum of the weights.
    pub fn fingerprint(&self) -> io::Result<String> {
        let mut hash = Sha256::new();
        hash.update(&self.header);
        let mut sample = [0; SAMPLE as usize];
        for (_, tensor) in &self.tensors {
            hash.update(tensor.source.name());
            for part in tensor.source.parts() {
                let sample = &mut sample[..part.bytes.min(SAMPLE) as usize];
                read_exact_at(&self.files[part.file], sample, part.offset)?;
                hash.update(part.bytes.to_le_bytes());
                hash.update(sample);
            }
        }
        Ok(format!("{:x}", hash.finalize()))
    }

    /// Makes the window of whole rows at `position`, which is past the header.
    fn fill(&mut self) -> io::Result<()> {
        let index = self.tensors.partition_point(|(at, _)| *at <= self.position);
        let (start, tensor) = &self.tensors[index - 1];
        let inside = self.position - start;
        let mut bytes = std::mem::take(&mut self.window.1);
        bytes.clear();
        if inside >= tensor.bytes() {
            // The padding before the next tensor.
            let next = self.tensors.get(index).map_or(self.length, |(at, _)| *at);
            bytes.resize((next - self.position) as usize, 0);
            self.window = (self.position, bytes);
            return Ok(());
        }
        let row_bytes = tensor.row_bytes();
        let first = (inside / row_bytes as u64) as usize;
        let rows = (WINDOW / row_bytes).clamp(1, tensor.rows - first);
        bytes.resize(rows * row_bytes, 0);
        let share = rows
            .div_ceil(self.threads)
            .max(SHARE.div_ceil(row_bytes))
            .min(rows);
        let files = &self.files;
        thread::scope(|scope| {
            let parts = bytes.chunks_mut(share * row_bytes).enumerate();
            let workers: Vec<_> = parts
                .map(|(n, part)| scope.spawn(move || make(files, tensor, first + n * share, part)))
                .collect();
            // Join all of them before an error returns.
            let results: Vec<_> = workers.into_iter().map(|w| w.join()).collect();
            results.into_iter().try_for_each(|result| {
                result.unwrap_or_else(|_| Err(io::Error::other("A conversion stopped")))
            })
        })
        .map_err(|e| io::Error::new(e.kind(), format!("Tensor {}: {e}", tensor.name)))?;
        self.window = (start + first as u64 * row_bytes as u64, bytes);
        Ok(())
    }
}

/// Numbers of whole rows of the checkpoint, and the memory they are read through.
#[derive(Default)]
struct Rows {
    raw: Vec<u8>,
    scales: Vec<f32>,
    biases: Vec<f32>,
}

impl Rows {
    fn plain(
        &mut self,
        files: &[File],
        entry: &Entry,
        dtype: Dtype,
        at: usize,
        out: &mut [f32],
    ) -> io::Result<()> {
        self.raw.resize(out.len() * dtype.bytes() as usize, 0);
        let offset = entry.offset + at as u64 * dtype.bytes();
        read_exact_at(&files[entry.file], &mut self.raw, offset)?;
        widen(dtype, &self.raw, out);
        Ok(())
    }

    /// Fills `out` with the rows of `source` from `row` on.
    fn read(
        &mut self,
        files: &[File],
        source: &Source,
        width: usize,
        row: usize,
        out: &mut [f32],
    ) -> io::Result<()> {
        match source {
            Source::Plain(entry, dtype) => self.plain(files, entry, *dtype, row * width, out),
            Source::Affine {
                codes,
                scales,
                biases,
                dtype,
                bits,
            } => {
                let rows = out.len() / width;
                let groups = *scales.shape.last().expect("two dimensions") as usize;
                let mut numbers = [
                    std::mem::take(&mut self.scales),
                    std::mem::take(&mut self.biases),
                ];
                for (numbers, entry) in numbers.iter_mut().zip([scales, biases]) {
                    numbers.resize(rows * groups, 0.);
                    self.plain(files, entry, *dtype, row * groups, numbers)?;
                }
                let row_codes = width * bits / 8;
                self.raw.resize(rows * row_codes, 0);
                let offset = codes.offset + (row * row_codes) as u64;
                read_exact_at(&files[codes.file], &mut self.raw, offset)?;
                let parts = numbers[0]
                    .chunks_exact(groups)
                    .zip(numbers[1].chunks_exact(groups));
                let input = self.raw.chunks_exact(row_codes).zip(parts);
                for (out, (codes, (scales, biases))) in out.chunks_exact_mut(width).zip(input) {
                    affine(codes, *bits, scales, biases, out);
                }
                [self.scales, self.biases] = numbers;
                Ok(())
            }
        }
    }
}

/// Makes the rows of `tensor` from `first` on that `output` holds.
fn make(files: &[File], tensor: &Tensor, first: usize, output: &mut [u8]) -> io::Result<()> {
    /// Rows that one read takes at most.
    const RUN: usize = 64;
    let (width, row_bytes) = (tensor.width, tensor.row_bytes());
    let end = first + output.len() / row_bytes;
    let (mut rows, mut values, mut ordered) = (Rows::default(), Vec::new(), vec![0f32; width]);
    let (mut row, mut output) = (first, output);
    while row < end {
        let source = tensor.row_order.source(row);
        let follows = |n: &usize| row + n < end && tensor.row_order.source(row + n) == source + n;
        let run = 1 + (1..RUN).take_while(follows).count();
        values.resize(run * width, 0.);
        rows.read(files, &tensor.source, width, source, &mut values)?;
        let (part, rest) = output.split_at_mut(run * row_bytes);
        for (values, out) in values
            .chunks_exact_mut(width)
            .zip(part.chunks_exact_mut(row_bytes))
        {
            let values = if let Order::Same = tensor.column_order {
                values
            } else {
                for (column, value) in ordered.iter_mut().enumerate() {
                    *value = values[tensor.column_order.source(column)];
                }
                &mut ordered
            };
            match tensor.kind {
                Kind::Q8_0 => {
                    quantize(values, out)?;
                    continue;
                }
                Kind::F32 => {}
                Kind::PlusOne => values.iter_mut().for_each(|v| *v += 1.),
                // In FP64, so that every system gives the nearest FP32.
                Kind::NegativeExp => values
                    .iter_mut()
                    .for_each(|v| *v = -f64::from(*v).exp() as f32),
            }
            if !values.iter().all(|v| v.is_finite()) {
                return Err(invalid("A weight is not a finite number"));
            }
            for (out, value) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *out = value.to_le_bytes();
            }
        }
        output = rest;
        row += run;
    }
    Ok(())
}

impl Read for Checkpoint {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.position >= self.length {
            return Ok(0);
        }
        let header = self.header.len() as u64;
        if self.position >= header {
            let (start, bytes) = &self.window;
            if !(*start..start + bytes.len() as u64).contains(&self.position) {
                self.fill()?;
            }
        }
        let (start, bytes) = match self.position < header {
            true => (0, &self.header),
            false => (self.window.0, &self.window.1),
        };
        let bytes = &bytes[(self.position - start) as usize..];
        let count = bytes.len().min(out.len());
        out[..count].copy_from_slice(&bytes[..count]);
        self.position += count as u64;
        Ok(count)
    }
}

impl Seek for Checkpoint {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let position = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::End(n) => self.length.checked_add_signed(n),
            SeekFrom::Current(n) => self.position.checked_add_signed(n),
        };
        self.position = position.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "A seek before the start")
        })?;
        Ok(self.position)
    }
}
