use super::Arguments;
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Served, Slots, ABSENT};
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::{footprint, Device};
use lwie_qwen4_metal::routing::store::{Load, Use};
use lwie_qwen4_metal::routing::{BLOCKS, EXPERTS};
use lwie_qwen4_metal::{gguf, qwen4};
use std::error::Error;
use std::path::Path;
use std::time::Duration;

const MISSES: [usize; 4] = [1, 2, 4, 8];

/// splitmix64.
struct Draws(u64);

impl Draws {
    fn below(&mut self, limit: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % limit as u64) as usize
    }
}

/// A load that misses `count` experts of a block and uses no other.
fn miss(store: &mut Slots, draws: &mut Draws, count: usize) -> Result<Served, Box<dyn Error>> {
    loop {
        let block = draws.below(BLOCKS);
        // SAFETY: no command uses the store.
        let row = unsafe { store.table().read::<u32>(block * EXPERTS, EXPERTS) };
        let mut absent: Vec<_> = (0..EXPERTS).filter(|&expert| row[expert] == ABSENT).collect();
        if absent.len() < count {
            continue;
        }
        while absent.len() > count {
            absent.swap_remove(draws.below(absent.len()));
        }
        absent.sort_unstable();
        let uses: Vec<_> = absent.iter().map(|expert| Use { key: (block * EXPERTS + expert) as u32, rows: 1 }).collect();
        let load = Load { uses: 0..count, session: 0, token: 0, rows: count, block, counted: true, clock: 0 };
        // SAFETY: as above.
        let served = unsafe { store.serve(&load, &uses)? };
        assert_eq!(served.each.len(), count);
        return Ok(served);
    }
}

fn milliseconds(times: impl Iterator<Item = Duration>) -> String {
    let mut times: Vec<_> = times.map(|time| time.as_secs_f64() * 1000.0).collect();
    times.sort_by(f64::total_cmp);
    let middle = (times[(times.len() - 1) / 2] + times[times.len() / 2]) / 2.0;
    format!("{middle:.3} ({:.3} to {:.3})", times[times.len() / 10], times[times.len() - 1 - times.len() / 10])
}

pub fn main(arguments: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let arguments = Arguments::parse(arguments, &["--slots", "--rounds", "--threads", "--pieces"])?;
    let slots = arguments.get("--slots", &[8866])[0];
    let rounds = arguments.get("--rounds", &[24])[0];
    let mut arms = Vec::new();
    for threads in arguments.get("--threads", &[4, 8, 16]) {
        for piece in arguments.get("--pieces", &[128, 256, 512, 1024]) {
            arms.push(Reading { threads, piece: piece << 10 });
        }
    }
    // The default runs once more, for the noise.
    arms.push(Reading::default());
    if rounds == 0 || slots + BLOCKS * MISSES[3] > BLOCKS * EXPERTS {
        return Err("Pass rounds, arms, and slots that leave absent experts".into());
    }

    let directory = gguf::open(Path::new(&arguments.paths[0]))?;
    let bound = qwen4::bind(&directory)?;
    let device = Device::open()?;
    let files = ExpertFiles::open(&directory, &bound.trunk, Reading::default())?;
    let before = footprint()?;
    let mut store = Slots::new(&device, files, slots, Box::new(Recent::new(slots)))?;
    let filled = store.fill()?;
    let (seconds, bytes) = (filled.total.as_secs_f64(), filled.experts as u64 * EXPERT_BYTES);
    println!("First fill: {} experts, {bytes} bytes in {seconds:.2} s, {:.2} GB/s", filled.experts, bytes as f64 / seconds / 1e9);
    println!("Conversion on the device: {:.3} ms for each expert, 32 to a command, beside the reads",
        filled.convert.as_secs_f64() * 1000.0 / filled.experts as f64);
    let after = footprint()?;
    println!("Footprint: {before} bytes before the store and {after} with it full, {} more than its slots",
        after as i64 - before as i64 - bytes as i64);

    let mut draws = Draws(83);
    let mut results: Vec<[Vec<Served>; MISSES.len()]> = arms.iter().map(|_| Default::default()).collect();
    for round in 0..rounds {
        let mut order: Vec<_> = (0..arms.len()).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for arm in order {
            store.set_reading(arms[arm])?;
            miss(&mut store, &mut draws, 1)?; // The threads have just started.
            for step in 0..MISSES.len() {
                let at = if round % 2 == 1 { MISSES.len() - 1 - step } else { step };
                results[arm][at].push(miss(&mut store, &mut draws, MISSES[at])?);
            }
        }
    }
    println!("\nMilliseconds from the request to the table: median (tenth to ninetieth percentile) of {rounds} loads.\n");
    println!("| Threads | Piece, KiB | Missing | Total | Read | Conversion on the device | The rest |");
    println!("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
    for (arm, results) in arms.iter().zip(&results) {
        for (missing, loads) in MISSES.iter().zip(results) {
            println!("| {} | {} | {missing} | {} | {} | {} | {} |", arm.threads, arm.piece >> 10,
                milliseconds(loads.iter().map(|load| load.total)), milliseconds(loads.iter().map(|load| load.read)),
                milliseconds(loads.iter().map(|load| load.convert)),
                milliseconds(loads.iter().map(|load| load.total.saturating_sub(load.read + load.convert))));
        }
    }
    println!("\nFootprint after the loads: {} bytes", footprint()?);
    Ok(())
}
