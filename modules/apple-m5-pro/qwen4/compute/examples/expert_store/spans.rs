use super::{Arguments, Draws};
use lwie_qwen4_metal::expert_store::PAGE;
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::{gguf, qwen4};
use std::error::Error;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// A read that ends sooner did not come from the SSD.
const CACHED: Duration = Duration::from_micros(20);
/// Tells the second thread to end.
const END: usize = usize::MAX;

/// Times one read at a time, on this thread. So the figures hold what the system
/// and the SSD take, and no wait for another thread.
pub fn main(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(
        arguments,
        &["--sizes", "--rounds", "--seed", "--pause", "--keep"],
    )?;
    // Of an expert, gate and up take 544 or 560 KiB in whole pages, and down 576 or 592.
    let sizes = arguments.get("--sizes", &[16, 64, 256, 544, 1024]);
    let rounds = arguments.get("--rounds", &[1000])[0];
    let pauses = arguments.get("--pause", &[0, 300, 3000]);
    let keeps = arguments.get("--keep", &[0]);
    let directory = gguf::open(Path::new(&arguments.paths[0]))?;
    let bound = qwen4::bind(&directory)?;
    let files = ModelFiles::open(&directory)?;
    let most = sizes.iter().max().ok_or("Pass a size")? << 10;
    let mut memory = vec![0; most + PAGE];
    let start = memory.as_ptr().align_offset(PAGE);
    let room = &mut memory[start..][..most];
    let seed = arguments.get("--seed", &[131])[0] as u64;
    let mut draws = Draws(seed);
    // A place for a read of some bytes among the experts.
    let place = |draws: &mut Draws, size: usize| {
        let layer = &bound.trunk.layers[draws.below(bound.trunk.layers.len())];
        let tensor = [layer.experts.gate, layer.experts.up, layer.experts.down][draws.below(3)];
        let first = tensor.offset as usize / PAGE + 1;
        let last = (tensor.offset + tensor.bytes) as usize / PAGE - size / PAGE;
        (
            tensor.part,
            ((first + draws.below(last - first)) * PAGE) as u64,
        )
    };

    let mut arms = Vec::new();
    for &pause in &pauses {
        for &keep in &keeps {
            arms.extend(sizes.iter().map(|&size| (pause, keep, size << 10)));
        }
    }
    let mut times = vec![Vec::new(); arms.len()];
    // The microseconds between the reads of the second thread, or `END`.
    let every = AtomicUsize::new(0);
    let mut measure = || -> io::Result<()> {
        for _ in 0..rounds {
            let mut order: Vec<_> = (0..arms.len()).collect();
            for last in (1..order.len()).rev() {
                order.swap(last, draws.below(last + 1));
            }
            for arm in order {
                let (pause, keep, size) = arms[arm];
                let (part, offset) = place(&mut draws, size);
                every.store(keep, Ordering::Relaxed);
                let start = Instant::now();
                while start.elapsed() < Duration::from_micros(pause as u64) {
                    std::hint::spin_loop();
                }
                let start = Instant::now();
                files.read_pages(part, offset, &mut room[..size], size)?;
                let time = start.elapsed();
                if time >= CACHED {
                    times[arm].push(time.as_secs_f64() * 1000.0);
                }
            }
        }
        Ok(())
    };
    // It reads one page at a time, so that the SSD never rests for long.
    let keep_awake = || {
        let mut memory = vec![0; 2 * PAGE];
        let start = memory.as_ptr().align_offset(PAGE);
        let mut draws = Draws(!seed);
        loop {
            match every.load(Ordering::Relaxed) {
                END => return Ok(()),
                0 => std::hint::spin_loop(),
                keep => {
                    let (part, offset) = place(&mut draws, PAGE);
                    files.read_pages(part, offset, &mut memory[start..][..PAGE], PAGE)?;
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_micros(keep as u64)
                        && every.load(Ordering::Relaxed) == keep
                    {
                        std::hint::spin_loop();
                    }
                }
            }
        }
    };
    std::thread::scope(|scope| {
        // Without such an arm there is no second thread.
        let keeper = keeps
            .iter()
            .any(|&keep| keep > 0)
            .then(|| scope.spawn(keep_awake));
        let measured = measure();
        every.store(END, Ordering::Relaxed);
        let kept: io::Result<()> = keeper.map_or(Ok(()), |keeper| {
            keeper.join().expect("the second thread does not panic")
        });
        measured.and(kept)
    })?;
    println!("Milliseconds of one read at a time at a random place of the experts, after a pause without reads.\n");
    println!("| Pause, us | Keep, us | KiB | Reads | Tenth | Median | Mean | Ninetieth |");
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for ((pause, keep, size), times) in arms.iter().zip(&mut times) {
        if times.is_empty() {
            return Err("Every read came from memory".into());
        }
        times.sort_by(f64::total_cmp);
        let at = |tenths: usize| times[(times.len() - 1) * tenths / 10];
        println!(
            "| {pause} | {keep} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} |",
            size >> 10,
            times.len(),
            at(1),
            at(5),
            times.iter().sum::<f64>() / times.len() as f64,
            at(9)
        );
    }
    Ok(())
}
