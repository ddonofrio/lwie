//! Measures the n-gram stage on the Mac mini: its reads, its cache and its kernels.
//!
//!     cargo run --release --example ngram_times -- <first model file> reads | reads-busy | chunks [GB in use]
//!     cargo run --release --example ngram_times -- <first model file> texts <folder> <prompt tokens> [<folder> <prompt tokens>...]
//!     cargo run --release --example ngram_times -- <first model file> refused <folder of refused guesses> <folder>...
//!     cargo run --release --example ngram_times -- <first model file> kernels
//!
//! ../../../ngram.md explains the reports.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod kernels;
mod reads;

use lwie_qwen4_metal::{gguf, qwen4};
use std::{error::Error, path::Path};

/// The value below which a share of the sorted values lies.
fn quantile(sorted: &[f64], share: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * share).round() as usize]
}

/// The median, the 95th percentile and the largest value.
fn quantiles(mut values: Vec<f64>) -> [f64; 3] {
    values.sort_unstable_by(f64::total_cmp);
    [0.5, 0.95, 1.0].map(|share| quantile(&values, share))
}

fn summary(values: Vec<f64>) -> String {
    let [middle, high, most] = quantiles(values);
    format!("{middle:>9.1} {high:>9.1} {most:>9.1}")
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let usage = "Pass the first file of the model and one of: reads, reads-busy, chunks [GB in use], texts <folder> <prompt tokens>..., refused <folder> <folder>..., kernels";
    let [path, report, rest @ ..] = arguments.as_slice() else {
        return Err(usage.into());
    };
    let directory = gguf::open(Path::new(path))?;
    let model = qwen4::bind(&directory)?;
    match report.as_str() {
        "reads" => reads::reads(&directory, &model.trunk.ngram)?,
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "chunks" => reads::chunks(
            &directory,
            &model.trunk.ngram,
            rest.first().map_or(Ok(0), |filled| filled.parse())?,
        )?,
        "reads-busy" => reads::reads_beside_experts(&directory, &model.trunk)?,
        "refused" if rest.len() >= 2 => {
            let folders: Vec<_> = rest.iter().map(Path::new).collect();
            reads::refused(&directory, &model.trunk.ngram, folders[0], &folders[1..])?;
        }
        "texts" if !rest.is_empty() && rest.len().is_multiple_of(2) => {
            let texts = rest
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Ok((Path::new(&pair[0]), pair[1].parse()?)))
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            reads::texts(&directory, &model.trunk.ngram, &texts)?;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "kernels" => kernels::times(&directory, &model.trunk)?,
        _ => return Err(usage.into()),
    }
    Ok(())
}
