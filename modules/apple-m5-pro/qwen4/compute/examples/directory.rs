//! Prints the tensor directory of the model whose first file is the argument,
//! one sorted line per tensor, then binds it. It reads only the two headers.

use lwie_qwen4_metal::{gguf, qwen4};
use std::{error::Error, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("Pass the first file of the model")?;
    let directory = gguf::open(Path::new(&path))?;
    let mut lines: Vec<_> = directory
        .tensors
        .iter()
        .map(|t| {
            format!(
                "{} {:?} {:?} part {} {} bytes",
                t.name, t.dimensions, t.format, t.part, t.bytes
            )
        })
        .collect();
    lines.sort_unstable();
    for line in &lines {
        println!("{line}");
    }
    for part in &directory.parts {
        eprintln!(
            "{}: {} bytes, data at {}",
            part.path.display(),
            part.bytes,
            part.data_offset
        );
    }
    qwen4::bind(&directory)?;
    eprintln!("{} tensors match the supported file", lines.len());
    Ok(())
}
