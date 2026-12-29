//! The process part of the memory plan, and a store that nothing uses for minutes (issue #159).

use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::memory::{extent_bytes, Plan, EXPERT_BYTES};
use lwie_qwen4_metal::metal::{footprint, memory_use, Device, BEAT};
use std::{error::Error, io, process::Command, thread::sleep, time::{Duration, Instant}};

/// Steps that are timed after a rest, and as many before it.
const STEPS: usize = 4;
/// Tokens of the text that a rest follows.
const LONGEST: usize = 800;
/// Between two readings of the memory.
const EVERY: Duration = Duration::from_secs(5);

/// Seconds without a command, with the requests for residency or without them.
pub struct Rest {
    seconds: u64,
    kept: bool,
}

pub fn read(list: &str) -> Result<Vec<Rest>, std::num::ParseIntError> {
    list.split(',').map(|rest| {
        let seconds = rest.trim_end_matches('n');
        Ok(Rest { seconds: seconds.parse()?, kept: seconds.len() == rest.len() })
    }).collect()
}

/// The process part: what the footprint holds beside the other parts of the plan and the
/// slots of the store. The plan has the state of one session, so one that read a token is
/// alive here, with one extent of keys and values. The plan counts some buffers
/// as process, such as the staging of the store, and the cache of n-gram rows apart from it
/// though it is no buffer. So the footprint less all the buffers is another figure.
/// `buffers beside` is the part of it in buffers, too low by the host tables that the draft
/// has with `--stream-draft`. The cache counts as full, so its empty part is missing here.
pub fn process(when: &str, engine: &mut Engine, plan: &Plan) -> io::Result<()> {
    let mut session = engine.session()?;
    engine.step(&mut session, 1)?;
    let (footprint, buffers) = (footprint()?, engine.device().buffers());
    let store = engine.slots() as u64 * EXPERT_BYTES;
    let others: u64 = plan.parts.named().iter().filter(|(name, _)| *name != "process").map(|(_, bytes)| bytes).sum::<u64>() + store + extent_bytes();
    let process = i128::from(footprint) - i128::from(others);
    let beside = i128::from(buffers) - i128::from(others - plan.parts.ngram_cache);
    println!("# process {when}\tfootprint {footprint}\tslots {}\tother parts {others}\tprocess {process}\tplanned {}\tover the plan {}\tbuffers {buffers}\tbuffers beside {beside}",
        engine.slots(), plan.parts.process, process - i128::from(plan.parts.process));
    Ok(())
}

fn swap() -> io::Result<String> {
    let output = Command::new("sysctl").args(["-n", "vm.swapusage"]).output()?;
    Ok(String::from_utf8_lossy(&output.stdout).trim().into())
}

fn memory(rest: &str, seconds: f64) -> io::Result<()> {
    let now = memory_use()?;
    println!("memory\t{rest}\t{seconds:.1}\t{}\t{}\t{}\t{}\t{}\t{}", footprint()?, now.compressed, now.wired, now.free, now.swapped_out, swap()?);
    Ok(())
}

/// Each rest follows steps over the same tokens, whose experts are then in memory.
pub fn run(engine: &mut Engine, device: &Device, text: &[u32], rests: &[Rest]) -> Result<(), Box<dyn Error>> {
    if text.len() < 2 * STEPS {
        return Err(format!("A rest needs a text of {} tokens", 2 * STEPS).into());
    }
    // The first text is long, to fill the cache of n-gram rows. The rests need little of it.
    let text = &text[..text.len().min(LONGEST)];
    println!("memory\trest\tseconds\tfootprint\town compressed\twired\tfree\tswapped out\tswap");
    println!("steps\trest\twhen\tmilliseconds\texperts read\tn-gram groups read\tran twice");
    for rest in rests {
        let name = format!("{}{}", rest.seconds, if rest.kept { "" } else { "n" });
        device.keep_through_pauses(rest.kept.then_some(BEAT));
        let mut session = engine.session()?;
        for &token in text {
            engine.step(&mut session, token)?;
        }
        // The last tokens again and again, so that few steps need an expert from the SSD.
        let cycle = &text[text.len() - STEPS..];
        for _ in 0..4 {
            for &token in cycle {
                engine.step(&mut session, token)?;
            }
        }
        let mut steps = |when: &str| -> io::Result<()> {
            // The wall time, because `total` of a step that ran twice has the second run only.
            for &token in cycle {
                let start = Instant::now();
                let step = engine.step(&mut session, token)?;
                println!("steps\t{name}\t{when}\t{:.3}\t{}\t{}\t{}", start.elapsed().as_secs_f64() * 1e3, step.reads, step.groups, step.repeated);
            }
            Ok(())
        };
        steps("before")?;
        let start = Instant::now();
        let whole = Duration::from_secs(rest.seconds);
        memory(&name, 0.0)?;
        while let Some(left) = whole.checked_sub(start.elapsed()).filter(|left| !left.is_zero()) {
            sleep(left.min(EVERY));
            memory(&name, start.elapsed().as_secs_f64())?;
        }
        steps("after")?;
        steps("later")?;
        memory(&name, start.elapsed().as_secs_f64())?;
    }
    Ok(())
}
