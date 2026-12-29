//! The process part of the memory plan, and a store that nothing uses for minutes (issue #159).

use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::memory::Plan;
use lwie_qwen4_metal::metal::{footprint, memory_use, Device, BEAT};
use std::{error::Error, io, process::Command, thread::sleep, time::{Duration, Instant}};

/// Steps that are timed after a rest, and as many before it.
const STEPS: usize = 4;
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

/// What the process holds beside its buffers, against the plan.
pub fn process(when: &str, device: &Device, plan: &Plan) -> io::Result<()> {
    let (footprint, buffers) = (footprint()?, device.buffers());
    let found = footprint as i128 - i128::from(buffers);
    println!("# process {when}\tfootprint {footprint}\tbuffers {buffers}\tprocess {found}\tplanned {}\tover the plan {}",
        plan.parts.process, found - i128::from(plan.parts.process));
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
    println!("memory\trest\tseconds\tfootprint\town compressed\twired\tfree\tswapped out\tswap");
    println!("steps\trest\twhen\tmilliseconds");
    for rest in rests {
        let name = format!("{}{}", rest.seconds, if rest.kept { "" } else { "n" });
        device.keep_through_pauses(rest.kept.then_some(BEAT));
        let mut session = engine.session()?;
        for &token in text {
            engine.step(&mut session, token)?;
        }
        // The last tokens again and again, so that no step after the rest needs an expert from the SSD.
        let cycle = &text[text.len() - STEPS..];
        for _ in 0..4 {
            for &token in cycle {
                engine.step(&mut session, token)?;
            }
        }
        let mut steps = |when: &str| -> io::Result<()> {
            let times = cycle.iter().map(|&token| engine.step(&mut session, token).map(|step| step.total.as_secs_f64() * 1e3)).collect::<io::Result<Vec<_>>>()?;
            println!("steps\t{name}\t{when}\t{times:.3?}");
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
