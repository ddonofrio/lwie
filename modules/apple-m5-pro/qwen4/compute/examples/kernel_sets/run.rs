use lwie_qwen4_metal::attention;
use lwie_qwen4_metal::dense_product::{DenseProducts, Shape};
use lwie_qwen4_metal::gguf;
use lwie_qwen4_metal::metal::{footprint, Device};
use lwie_qwen4_metal::qwen4::{bind, Mixer};
use lwie_qwen4_metal::recurrent::Recurrent;
use lwie_qwen4_metal::stream_mix::StreamMixes;
use std::{error::Error, io, path::Path, time::Instant};

/// Prints what `make` adds to the footprint, and returns what it made so that it stays.
fn count<T>(name: &str, make: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    let (before, start) = (footprint()?, Instant::now());
    let made = make()?;
    println!(
        "{name}\t{}\t{:.3}",
        footprint()? as i64 - before as i64,
        start.elapsed().as_secs_f64()
    );
    Ok(made)
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args()
        .nth(1)
        .ok_or("Pass the first file of the model")?;
    let directory = gguf::open(Path::new(&path))?;
    let trunk = bind(&directory)?.trunk;
    let mut shapes = Vec::new();
    for layer in &trunk.layers {
        let (apart, added) = match &layer.mixer {
            Mixer::Recurrent(own) => (vec![own.qkv_gate, own.beta_alpha], own.output),
            Mixer::Attention(own) => (vec![own.q, own.k, own.v, own.indexer_k], own.output),
        };
        shapes.extend(apart.into_iter().map(|tensor| (Shape::of(tensor), false)));
        shapes.push((Shape::of(added), true));
    }
    let head = [(Shape::of(trunk.output), false)];
    let device = Device::open()?;
    println!("kernels\tbytes\tseconds");
    let exact = count("rows of f32", || {
        Ok((
            DenseProducts::new(&device, &shapes)?,
            DenseProducts::new(&device, &head)?,
            StreamMixes::new(&device)?,
            Recurrent::new(&device)?,
            attention::Kernels::new(&device)?,
        ))
    })?;
    let _rounded = count("rows of BF16", || {
        Ok((
            DenseProducts::over_bf16(&device, &shapes)?,
            DenseProducts::over_bf16(&device, &head)?,
            StreamMixes::into_bf16(&device)?,
            Recurrent::into_bf16(&device)?,
            attention::Kernels::compile(&device, &[("ROUNDED", 1)])?.sharing(&exact.4),
        ))
    })?;
    Ok(())
}
