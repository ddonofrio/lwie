//! Writes what the Metal check of the expert pass reads: 16 routed experts in
//! every layout, one shared expert, eight input rows, and the results of the
//! scalar decoders.
//!
//! The second argument is the first file of the model. Without it, the experts
//! are random blocks of the same formats.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::expert::{arrange, Layout, Matrix, BYTES, MATRICES};
use lwie_qwen4_metal::{gguf, qwen4};
use std::error::Error;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const EXPERTS: usize = 16;
const ROWS: usize = 8;
const SHARED: [Matrix; 3] = [
    Matrix {
        format: Format::Q8_0,
        inputs: 2048,
        rows: 512,
    },
    Matrix {
        format: Format::Q8_0,
        inputs: 2048,
        rows: 512,
    },
    Matrix {
        format: Format::Q8_0,
        inputs: 512,
        rows: 2048,
    },
];

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// The sum of four uniform values, with a mean of zero and a deviation near 1.
    fn normal(&mut self) -> f32 {
        (0..4)
            .map(|_| (self.next() >> 40) as f32 / (1 << 24) as f32 - 0.5)
            .sum::<f32>()
            * 1.7
    }
}

/// Random codes under scales that give weights near 0.02. The scale of IQ4_XS
/// is then subnormal in F16, as it can be in the file.
fn synthetic(matrices: &[Matrix; 3], random: &mut Random) -> Vec<u8> {
    let mut bytes = Vec::new();
    for matrix in matrices {
        let (scale, minimum) = match matrix.format {
            Format::IQ4_XS => (0x0150u16, None),
            Format::Q4_K => (0x0c00, Some(0x1a00u16)),
            _ => (0x0c00, None),
        };
        for _ in 0..matrix.bytes() / matrix.format.block_bytes() {
            let start = bytes.len();
            bytes.extend((0..matrix.format.block_bytes()).map(|_| random.next() as u8));
            let vary = (random.next() & 63) as u16;
            bytes[start..start + 2].copy_from_slice(&(scale + vary).to_le_bytes());
            if let Some(minimum) = minimum {
                bytes[start + 2..start + 4].copy_from_slice(&(minimum + vary).to_le_bytes());
            }
        }
    }
    bytes
}

fn read(
    directory: &gguf::Directory,
    tensors: [&gguf::Tensor; 3],
    expert: usize,
    matrices: &[Matrix; 3],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    for (tensor, matrix) in tensors.into_iter().zip(matrices) {
        let mut file = File::open(&directory.parts[tensor.part].path)?;
        file.seek(SeekFrom::Start(
            tensor.offset + (expert * matrix.bytes()) as u64,
        ))?;
        let start = bytes.len();
        bytes.resize(start + matrix.bytes(), 0);
        file.read_exact(&mut bytes[start..])?;
    }
    Ok(bytes)
}

/// Rounds to the nearest BF16 value, ties to even.
fn bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    ((bits + 0x7fff + (bits >> 16 & 1)) >> 16) as u16
}

fn from_bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// The products are summed in f64, so the result does not depend on their order.
fn multiply(matrix: Matrix, bytes: &[u8], input: &[f32]) -> Result<Vec<f32>, Box<dyn Error>> {
    let mut weights = vec![0.0; matrix.inputs];
    let positions = input.len() / matrix.inputs;
    let mut output = vec![0.0; positions * matrix.rows];
    for (row, packed) in bytes.chunks_exact(matrix.bytes() / matrix.rows).enumerate() {
        matrix.format.decode(packed, &mut weights)?;
        for (position, input) in input.chunks_exact(matrix.inputs).enumerate() {
            let sum: f64 = weights
                .iter()
                .zip(input)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum();
            output[position * matrix.rows + row] = sum as f32;
        }
    }
    Ok(output)
}

/// What a kernel stores in BF16.
#[derive(Clone, Copy, PartialEq)]
enum Rounded {
    Nothing,
    Hidden,
    /// Splash rounds gate, up, the hidden rows and the output.
    Everything,
}

fn round(values: &mut [f32]) {
    for value in values {
        *value = from_bf16(bf16(*value));
    }
}

/// The expert's output for each input row.
fn pass(
    matrices: &[Matrix; 3],
    bytes: &[u8],
    input: &[f32],
    rounded: Rounded,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let (gate, rest) = bytes.split_at(matrices[0].bytes());
    let (up, down) = rest.split_at(matrices[1].bytes());
    let mut hidden = multiply(matrices[0], gate, input)?;
    let mut up = multiply(matrices[1], up, input)?;
    if rounded == Rounded::Everything {
        round(&mut hidden);
        round(&mut up);
    }
    for (gate, up) in hidden.iter_mut().zip(up) {
        *gate = *gate / (1.0 + (-*gate).exp()) * up;
    }
    if rounded != Rounded::Nothing {
        round(&mut hidden);
    }
    let mut output = multiply(matrices[2], down, &hidden)?;
    if rounded == Rounded::Everything {
        round(&mut output);
    }
    Ok(output)
}

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let folder = arguments
        .next()
        .ok_or("Pass the output folder, then the first file of the model if there is one")?;
    let folder = Path::new(&folder);
    let mut random = Random(0x9e37_79b9_7f4a_7c15);

    let (experts, shared) = if let Some(model) = arguments.next() {
        let directory = gguf::open(Path::new(&model))?;
        let layout = qwen4::bind(&directory)?;
        // One expert from each of 16 blocks across the trunk.
        let experts = (0..EXPERTS)
            .map(|index| {
                let block = &layout.trunk.layers[index * 5 / 2].experts;
                read(
                    &directory,
                    [block.gate, block.up, block.down],
                    index * 16 + 3,
                    &MATRICES,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let block = &layout.trunk.layers[0].experts;
        (
            experts,
            read(
                &directory,
                [block.shared_gate, block.shared_up, block.shared_down],
                0,
                &SHARED,
            )?,
        )
    } else {
        (
            (0..EXPERTS)
                .map(|_| synthetic(&MATRICES, &mut random))
                .collect(),
            synthetic(&SHARED, &mut random),
        )
    };

    let input: Vec<u16> = (0..ROWS * 2048).map(|_| bf16(random.normal())).collect();
    let rows: Vec<f32> = input.iter().map(|&bits| from_bf16(bits)).collect();
    fs::create_dir_all(folder)?;
    fs::write(
        folder.join("input.bf16"),
        input
            .iter()
            .flat_map(|bits| bits.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    for layout in Layout::ALL {
        let mut bytes = Vec::with_capacity(EXPERTS * BYTES);
        for expert in &experts {
            bytes.extend(arrange(layout, expert)?);
        }
        fs::write(folder.join(format!("experts.{}", layout.name())), bytes)?;
    }
    fs::write(folder.join("shared.file"), &shared)?;
    for (name, rounded) in [
        ("output.f32", Rounded::Nothing),
        ("output-bf16.f32", Rounded::Hidden),
        ("output-splash.f32", Rounded::Everything),
    ] {
        let mut output = Vec::new();
        for expert in &experts {
            output.extend(floats(&pass(&MATRICES, expert, &rows, rounded)?));
        }
        output.extend(floats(&pass(&SHARED, &shared, &rows, rounded)?));
        fs::write(folder.join(name), output)?;
    }
    println!(
        "{EXPERTS} routed experts, 1 shared expert and {ROWS} rows in {}",
        folder.display()
    );
    Ok(())
}
