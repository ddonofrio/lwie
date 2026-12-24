//! Counts what rules for read-ahead would have done over recorded guesses.
//!
//!     cargo run --release --example read_ahead -- ROOMS RULE,RULE TRACE...
//!
//! `speculate --guesses` writes the traces. A rule is that of
//! `expert_step::ReadAhead`, such as `next-block` or `same-block:most=2:least=0.5`.
//! The counts take every read as ended in time. ROOMS is the most guesses that
//! wait at once. 0 gives each rule the rooms that it asks for.

use lwie_qwen4_metal::expert_step::ahead::{count, ReadAhead, Trace};
use std::{error::Error, fs};

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let [rooms, rules, files @ ..] = arguments.as_slice() else {
        return Err("Pass the number of rooms, rules and at least one trace".into());
    };
    let rooms: usize = rooms.parse()?;
    let rules = rules.split(',').map(|name| Ok((name, name.parse()?))).collect::<Result<Vec<(&str, ReadAhead)>, std::io::Error>>()?;
    println!("trace\trule\trooms\tpasses\tactive\tmissing\tblocks that wait\tread\trefused\tright\tright of read\tmissing avoided\tblocks that still wait");
    for file in files {
        let bytes = fs::read(file)?;
        let (words, []) = bytes.as_chunks::<4>() else {
            return Err(format!("{file} has no whole words").into());
        };
        let passes = Trace(words.iter().map(|word| u32::from_le_bytes(*word)).collect()).passes()?;
        for (name, rule) in &rules {
            let rooms = if rooms == 0 { rule.rooms() } else { rooms };
            let found = count(&passes, *rule, rooms);
            let each = |value: u64| value as f64 / found.passes.max(1) as f64;
            let share = |part: u64, all: u64| 100.0 * part as f64 / all.max(1) as f64;
            println!(
                "{file}\t{name}\t{rooms}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.1}%\t{:.1}%\t{:.2}", found.passes, found.active,
                each(found.missing), each(found.waits), each(found.read), each(found.refused), each(found.right),
                share(found.right, found.read), share(found.right, found.missing), each(found.waits_left),
            );
        }
    }
    Ok(())
}
