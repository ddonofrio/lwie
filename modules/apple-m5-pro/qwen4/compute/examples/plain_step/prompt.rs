use super::run::{number, option};
use lwie_qwen4_metal::attention::ATTENDED;
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::memory::EXPERT_BYTES;
use lwie_qwen4_metal::metal::footprint;
use lwie_qwen4_metal::ngram::store::ROW_BYTES;
use lwie_qwen4_metal::output::best_of;
use lwie_qwen4_metal::prompt::Options;
use std::error::Error;
use std::time::Instant;

/// Rows of a group of the n-gram table, and what a read of one brings.
const GROUP_ROWS: usize = 8;
const ROW_READ: usize = 4096;

/// The forms of the pass. Each differs from `best` in one thing.
fn arms() -> Vec<(&'static str, Options)> {
    let best = Options::default();
    vec![
        ("best", best),
        ("again", best),
        ("width-1024", Options { width: 1024, group: 8, ..best }),
        ("width-4096", Options { width: 4096, group: 2, ..best }),
        ("group-1", Options { group: 1, ..best }),
        ("group-2", Options { group: 2, ..best }),
        ("sets-2", Options { sets: 2, ..best }),
        ("sets-8", Options { sets: 8, ..best }),
        ("rooms-2", Options { rooms: 2, ..best }),
        ("rooms-4", Options { rooms: 4, ..best }),
        ("by-routes", Options { ahead_from: usize::MAX, ..best }),
        ("ahead", Options { ahead_from: 0, ..best }),
    ]
}

fn list(arguments: &[String], name: &str, default: &str) -> Result<Vec<String>, String> {
    Ok(option(arguments, name)?.unwrap_or(default).split(',').map(str::to_owned).collect())
}

/// Times prompts cut from the longest text, and the first token after each. The
/// arms take turns, in an order that turns around each visit.
pub fn run(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let text = texts.iter().max_by_key(|text| text.len()).ok_or("Pass a text")?;
    let lengths = list(arguments, "--tokens", "1000")?.iter().map(|length| length.parse()).collect::<Result<Vec<usize>, _>>()?;
    if lengths.iter().any(|&length| !(2..=text.len()).contains(&length)) {
        return Err(format!("A prompt takes 2 to {} tokens of this text", text.len()).into());
    }
    let names = list(arguments, "--arms", "best,again")?;
    let known = arms();
    let arms = names.iter().map(|name| known.iter().find(|(known, _)| known == name).ok_or_else(|| {
        format!("Unknown arm {name}. There are {}", known.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", "))
    })).collect::<Result<Vec<_>, _>>()?;
    let visits = number(arguments, "--visits", 2)?;
    println!(
        "tokens\tvisit\tarm\tfirst token ms\tprompt ms\ttokens/s\tspan ms\tbusy ms\twaiting ms\texperts read\treading ms\tn-gram groups\t\
         fetching ms\tGB read\twork MB\tfootprint GB\ttoken\troute"
    );
    for length in lengths {
        for visit in 0..=visits {
            let mut order = arms.clone();
            if visit % 2 == 1 {
                order.reverse();
            }
            for &&(name, options) in &order {
                engine.prepare_prompt(&options)?;
                let before = engine.counters().bytes;
                let mut session = engine.session()?;
                let start = Instant::now();
                let mut token = None;
                // A step does not choose among the blocks of a long text yet, so
                // the pass itself gives the scores there.
                let steps = length <= ATTENDED as usize;
                let read = if steps {
                    let read = engine.prompt(&mut session, &text[..length - 1], &options)?;
                    token = Some(engine.step(&mut session, text[length - 1])?.best[0].id);
                    read
                } else {
                    engine.score_prompt(&mut session, &text[..length], &options, length - 1, &mut |_, _, scores| {
                        token = Some(best_of(scores, None, 1)[0].id);
                    })?
                };
                let first = start.elapsed().as_secs_f64();
                // The first round leaves the store as every later one finds it.
                if visit == 0 {
                    continue;
                }
                let ms = |time: std::time::Duration| time.as_secs_f64() * 1e3;
                let bytes = engine.counters().bytes - before + read.reads as u64 * EXPERT_BYTES
                    + (read.ngram_reads * GROUP_ROWS * ROW_READ.max(ROW_BYTES)) as u64;
                println!(
                    "{length}\t{visit}\t{name}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\t{:.1}\t{}\t{:.1}\t{:.2}\t{:.0}\t{:.3}\t{}\t{}",
                    first * 1e3, ms(read.total), length as f64 / first, ms(read.span), ms(read.busy), ms(read.waiting), read.reads,
                    ms(read.reading), read.ngram_reads, ms(read.fetching), bytes as f64 / 1e9, read.memory as f64 / 1e6,
                    footprint()? as f64 / 1e9, token.ok_or("The prompt gave no token")?, if steps { "step" } else { "pass" },
                );
            }
        }
    }
    Ok(())
}

/// Reads the start of each text by the pass and goes on by steps over the text
/// itself, so that every arm runs the same tokens. Another text comes before each
/// one, as in a new conversation.
pub fn prime(engine: &mut Engine, texts: &[Vec<u32>], arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (from, steps, visits) = (number(arguments, "--from", 800)?, number(arguments, "--steps", 256)?, number(arguments, "--visits", 2)?);
    if texts.len() < 2 || from < 2 || steps < 2 || texts.iter().any(|text| text.len() < from + steps) {
        return Err(format!("Pass two texts of at least {} tokens", from + steps).into());
    }
    let arms = list(arguments, "--prime", "0,16,64,256")?.iter().map(|count| count.parse()).collect::<Result<Vec<usize>, _>>()?;
    println!("text\tvisit\tprimed tokens\tfirst token ms\tpriming ms\texperts primed\tms a step\treads a step\tfirst 32: ms a step\treads a step");
    for visit in 0..=visits {
        let mut order = arms.clone();
        if visit % 2 == 1 {
            order.reverse();
        }
        for prime in order {
            for (index, text) in texts.iter().enumerate() {
                let mut session = engine.session()?;
                let start = Instant::now();
                let read = engine.prompt(&mut session, &text[..from - 1], &Options { prime, ..Options::default() })?;
                engine.step(&mut session, text[from - 1])?;
                let first = start.elapsed().as_secs_f64() * 1e3;
                let stepped = text[from..from + steps].iter().map(|&token| {
                    let stepped = engine.step(&mut session, token)?;
                    Ok((stepped.total.as_secs_f64() * 1e3, stepped.reads as f64))
                }).collect::<std::io::Result<Vec<_>>>()?;
                if visit == 0 {
                    continue;
                }
                let mean = |part: &[(f64, f64)]| {
                    let sum = part.iter().fold((0.0, 0.0), |sum, one| (sum.0 + one.0, sum.1 + one.1));
                    (sum.0 / part.len() as f64, sum.1 / part.len() as f64)
                };
                let (all, early) = (mean(&stepped), mean(&stepped[..steps.min(32)]));
                println!(
                    "{index}\t{visit}\t{prime}\t{first:.1}\t{:.1}\t{}\t{:.3}\t{:.2}\t{:.3}\t{:.2}",
                    read.priming.as_secs_f64() * 1e3, read.primed, all.0, all.1, early.0, early.1,
                );
            }
        }
    }
    Ok(())
}
