use super::{Arguments, Draws};
use lwie_qwen4_metal::expert_store::PAGE;
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::{gguf, qwen4};
use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

/// A read that ends sooner did not come from the SSD.
const CACHED: Duration = Duration::from_micros(20);

/// Times one read at a time, on this thread. So the figures hold what the system
/// and the SSD take, and no wait for another thread.
pub fn main(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(arguments, &["--sizes", "--rounds", "--seed", "--pause"])?;
    // Of an expert, gate and up take 544 or 560 KiB in whole pages, and down 576 or 592.
    let sizes = arguments.get("--sizes", &[16, 64, 256, 544, 1024]);
    let rounds = arguments.get("--rounds", &[1000])[0];
    let pauses = arguments.get("--pause", &[0, 300, 3000]);
    let directory = gguf::open(Path::new(&arguments.paths[0]))?;
    let bound = qwen4::bind(&directory)?;
    let files = ModelFiles::open(&directory)?;
    let most = sizes.iter().max().ok_or("Pass a size")? << 10;
    let mut memory = vec![0; most + PAGE];
    let start = memory.as_ptr().align_offset(PAGE);
    let room = &mut memory[start..][..most];
    let mut draws = Draws(arguments.get("--seed", &[131])[0] as u64);

    let arms: Vec<_> = pauses.iter().flat_map(|&pause| sizes.iter().map(move |&size| (pause, size << 10))).collect();
    let mut times = vec![Vec::new(); arms.len()];
    for _ in 0..rounds {
        let mut order: Vec<_> = (0..arms.len()).collect();
        for last in (1..order.len()).rev() {
            order.swap(last, draws.below(last + 1));
        }
        for arm in order {
            let (pause, size) = arms[arm];
            let layer = &bound.trunk.layers[draws.below(bound.trunk.layers.len())];
            let tensor = [layer.experts.gate, layer.experts.up, layer.experts.down][draws.below(3)];
            let first = tensor.offset as usize / PAGE + 1;
            let last = (tensor.offset + tensor.bytes) as usize / PAGE - size / PAGE;
            let offset = (first + draws.below(last - first)) * PAGE;
            let start = Instant::now();
            while start.elapsed() < Duration::from_micros(pause as u64) {
                std::hint::spin_loop();
            }
            let start = Instant::now();
            files.read_pages(tensor.part, offset as u64, &mut room[..size], size)?;
            let time = start.elapsed();
            if time >= CACHED {
                times[arm].push(time.as_secs_f64() * 1000.0);
            }
        }
    }
    println!("Milliseconds of one read at a time at a random place of the experts, after a pause without reads.\n");
    println!("| Pause, us | KiB | Reads | Tenth | Median | Mean | Ninetieth |");
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for ((pause, size), times) in arms.iter().zip(&mut times) {
        if times.is_empty() {
            return Err("Every read came from memory".into());
        }
        times.sort_by(f64::total_cmp);
        let at = |tenths: usize| times[(times.len() - 1) * tenths / 10];
        println!("| {pause} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} |", size >> 10, times.len(),
            at(1), at(5), times.iter().sum::<f64>() / times.len() as f64, at(9));
    }
    Ok(())
}
