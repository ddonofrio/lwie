use super::{Arguments, Draws};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, PAGE, STAGE_BYTES};
use lwie_qwen4_metal::routing::KEYS;
use lwie_qwen4_metal::{gguf, qwen4};
use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

const COUNTS: [usize; 4] = [1, 2, 4, 8];
/// An expert that arrives sooner did not come from the SSD: 17 GB/s.
const CACHED: Duration = Duration::from_micros(100);

/// The mean, and what to add and take away for 95% of its error.
fn mean(values: &[f64]) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let variance = values.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0);
    (mean, 1.96 * (variance / count).sqrt())
}

/// Every arm reads the same experts in a round, in an order drawn anew, so the
/// arms differ in nothing but how they divide a request.
pub fn main(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(arguments, &["--rounds", "--seed", "--pause", "--threads", "--pieces", "--awake", "--urgent"])?;
    let rounds = arguments.get("--rounds", &[1000])[0];
    let pause = Duration::from_micros(arguments.get("--pause", &[0])[0] as u64);
    let default = Reading::default();
    let mut arms = Vec::new();
    for threads in arguments.get("--threads", &[default.threads]) {
        for piece in arguments.get("--pieces", &[default.piece >> 10]) {
            for awake in arguments.get("--awake", &[default.awake]) {
                for urgent in arguments.get("--urgent", &[usize::from(default.urgent)]) {
                    arms.push(Reading { threads, piece: piece << 10, awake, urgent: urgent != 0 });
                }
            }
        }
    }
    // Once more for the noise.
    arms.insert(1, arms[0]);
    let directory = gguf::open(Path::new(&arguments.paths[0]))?;
    let bound = qwen4::bind(&directory)?;
    let files = arms.iter().map(|&arm| ExpertFiles::open(&directory, &bound.trunk, arm)).collect::<Result<Vec<_>, _>>()?;
    let mut memory = vec![0; COUNTS[3] * STAGE_BYTES + PAGE];
    let start = memory.as_ptr().align_offset(PAGE);
    let room = memory[start..].as_mut_ptr();
    let mut draws = Draws(arguments.get("--seed", &[83])[0] as u64);

    println!("Milliseconds from the request to the last byte of some experts, {} us after the read before.", pause.as_micros());
    println!("Means of {rounds} rounds at most, and the paired difference from the first line with 95% of its error.");
    println!("A round counts if no arm found an expert in memory.\n");
    println!("| Experts | Threads | Piece, KiB | Awake | Urgent | Rounds | Mean | Difference |");
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    let mut times = [(); COUNTS.len()].map(|()| vec![Vec::new(); arms.len()]);
    for _ in 0..rounds {
        for (times, count) in times.iter_mut().zip(COUNTS) {
            let mut keys = Vec::new();
            while keys.len() < count {
                let key = draws.below(KEYS) as u32;
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
            let mut order: Vec<_> = (0..arms.len()).collect();
            for last in (1..order.len()).rev() {
                order.swap(last, draws.below(last + 1));
            }
            let mut round = vec![0.0; arms.len()];
            let mut cached = false;
            for arm in order {
                let awake = files[arm].stay_awake();
                // As the thread that serves a pass, this one stays awake.
                let start = Instant::now();
                while start.elapsed() < pause {
                    std::hint::spin_loop();
                }
                // SAFETY: the room starts on a page and holds eight experts, and nothing else uses it.
                let each = unsafe { files[arm].read(&keys, room)? };
                drop(awake);
                // A kernel that waits goes on with the last byte, not when `read` returns.
                round[arm] = each.iter().max().expect("a request has an expert").as_secs_f64() * 1000.0;
                cached |= each.iter().any(|&time| time < CACHED);
            }
            if !cached {
                times.iter_mut().zip(round).for_each(|(times, time)| times.push(time));
            }
        }
    }
    for (times, count) in times.iter().zip(COUNTS) {
        if times[0].len() < 2 {
            return Err("Too few rounds came from the SSD".into());
        }
        for (arm, own) in arms.iter().zip(times) {
            let differences: Vec<_> = own.iter().zip(&times[0]).map(|(own, control)| own - control).collect();
            let (difference, error) = mean(&differences);
            println!("| {count} | {} | {} | {} | {} | {} | {:.4} | {difference:+.4} ± {error:.4} |",
                arm.threads, arm.piece >> 10, arm.awake, arm.urgent, own.len(), mean(own).0);
        }
    }
    Ok(())
}
