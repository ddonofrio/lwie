//! Compares the bits of the early route with those of the usual one over many passes, and
//! counts the passes that it loses.

use super::compare::sizes;
use super::time::{keep, median, number, read, Text};
use super::trees::{pass, Kind};
use lwie_qwen4_metal::engine::{Engine, Form, Session};
use std::error::Error;

/// The bits of every row that the pass leaves: those before the head and those that the
/// draft reads. An error in any block reaches the last ones.
fn bits(engine: &Engine, session: &Session, rows: usize) -> Vec<u32> {
    let captures = session.captures();
    let mut all: Vec<_> = captures.words().iter().map(|word| word.load(std::sync::atomic::Ordering::Acquire)).collect();
    all.extend((0..rows).flat_map(|row| engine.hidden_after(row)).map(f32::to_bits));
    all
}

/// Each place of the text runs once with the usual route and `--repeat` times with the
/// early one.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let repeat = number(arguments, "--repeat", 50)?;
    println!("rows\tpasses\tlost\tother bits\tpasses that read\tmedian ms\tlongest ms");
    let mut wrong = 0;
    for rows in sizes(arguments)? {
        let mut session = engine.session()?;
        read(engine, &mut session, &text.tokens[..text.from])?;
        let (mut lost, mut other, mut reads, mut times) = (0, 0, 0, Vec::new());
        for _ in 0..text.passes {
            let own = pass(Kind::Tree, &text.tokens, &text.best, session.tokens() as usize, rows);
            // Twice, because the first one may write the recurrent state.
            for _ in 0..2 {
                engine.verify(&mut session, &own.tokens, &own.parents)?;
                keep(engine, &mut session, &[])?;
            }
            engine.verify(&mut session, &own.tokens, &own.parents)?;
            let usual = bits(engine, &session, rows);
            engine.form = Form { early_route: true, ..Form::default() };
            for _ in 0..repeat {
                keep(engine, &mut session, &[])?;
                let stepped = engine.verify(&mut session, &own.tokens, &own.parents)?;
                lost += usize::from(stepped.repeated);
                reads += usize::from(stepped.reads > 0);
                other += usize::from(bits(engine, &session, rows) != usual);
                times.push(1e3 * stepped.total.as_secs_f64());
            }
            engine.form = Form::default();
            keep(engine, &mut session, &own.kept)?;
        }
        let longest = times.iter().copied().fold(0.0, f64::max);
        println!("{rows}\t{}\t{lost}\t{other}\t{reads}\t{:.3}\t{longest:.3}", times.len(), median(times.clone()));
        wrong += other;
    }
    if wrong > 0 {
        return Err(format!("{wrong} passes gave other bits").into());
    }
    Ok(())
}
