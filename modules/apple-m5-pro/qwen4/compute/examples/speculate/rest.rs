//! What the engine holds beside its buffers, and what a pause does to them.

use lwie_qwen4_metal::engine::{Engine, Session};
use lwie_qwen4_metal::metal::{footprint, memory_use, BEAT};
use serde_json::json;
use std::io;
use std::time::{Duration, Instant};

/// Tokens after which a step reads no more experts of a short text.
const WARM: usize = 64;
/// Steps after each pause.
const STEPS: usize = 4;
/// Seconds between two looks at the memory.
const LOOK: u64 = 5;

/// Prints the footprint less the buffers, to compare with `process` of the plan.
pub fn state(engine: &Engine, when: &str) -> io::Result<()> {
    let (held, buffers, memory) = (footprint()?, engine.device().buffers(), memory_use()?);
    println!("{}", json!({
        "when": when, "footprint": held, "buffers": buffers, "process": held as i64 - buffers as i64, "slots": engine.slots(),
        "compressed": memory.compressed, "free": memory.free, "files": memory.files, "swapped_out": memory.swapped_out,
    }));
    Ok(())
}

fn steps(engine: &mut Engine, session: &mut Session, token: u32) -> io::Result<Vec<f64>> {
    (0..STEPS).map(|_| Ok(engine.step(session, token)?.total.as_secs_f64() * 1e3)).collect()
}

/// Pauses for each of `seconds` and times the first steps after it. A pause with
/// `false` leaves the buffers without requests for residency.
pub fn run(engine: &mut Engine, prompt: &[u32], pauses: &[(u64, bool)]) -> io::Result<()> {
    for &(seconds, kept) in pauses {
        engine.device().keep_through_pauses(kept.then_some(BEAT));
        let mut session = engine.session()?;
        for &token in prompt.iter().cycle().take(WARM) {
            engine.step(&mut session, token)?;
        }
        // One token again and again, so that no step has to read an expert.
        for _ in 0..WARM {
            engine.step(&mut session, prompt[0])?;
        }
        let before = steps(engine, &mut session, prompt[0])?;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(seconds) {
            std::thread::sleep(Duration::from_secs(seconds).saturating_sub(start.elapsed()).min(Duration::from_secs(LOOK)));
            state(engine, &format!("{:.0} of {seconds} s, kept: {kept}", start.elapsed().as_secs_f64()))?;
        }
        let after = steps(engine, &mut session, prompt[0])?;
        println!("{}", json!({ "pause": seconds, "kept": kept, "before": before, "after": after }));
    }
    engine.device().keep_through_pauses(Some(BEAT));
    Ok(())
}
