//! Times the ways to choose the token blocks of a long text, in whole passes and alone.

use super::time::{median, pass, pass_keeping, Verified};
use lwie_qwen4_metal::attention::choice::{Choice, Scoring, Seen};
use lwie_qwen4_metal::attention::Rows;
use lwie_qwen4_metal::engine::{Engine, Part, Session};
use lwie_qwen4_metal::metal::Device;
use std::io;

/// The ways, the first two of which are those before QWEN4-96.
/// `sifted` multiplies four rows at a time in passes of up to four, and the last
/// one always eight.
pub fn arms(device: &Device) -> io::Result<Vec<(&'static str, Choice)>> {
    Ok(vec![
        ("exact", Choice::new(device)?.always(Scoring::Exact)),
        ("near", Choice::new(device)?.always(Scoring::Near)),
        ("sifted", Choice::new(device)?.always(Scoring::Sifted)),
        (
            "sifted-8",
            Choice::compile(device, &[("SET", 8)])?.always(Scoring::Sifted),
        ),
    ])
}

/// Every way runs on the same tokens with every expert in memory, twice at each place and in
/// mirrored order. The first pass over the tokens brings the experts and is not timed. At
/// the first places each way also runs with its parts in commands of their own.
pub fn compare(
    engine: &mut Engine,
    session: &mut Session,
    text: &[u32],
    sizes: &[usize],
    places: usize,
    arms: &mut [(&str, Choice)],
) -> io::Result<()> {
    const APART: usize = 6;
    let tokens = session.tokens();
    for &rows in sizes {
        let mut times: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        let mut parts: Vec<[Vec<f64>; 3]> = vec![Default::default(); arms.len()];
        let mut shared = Vec::new();
        println!("begin\t{tokens}-{rows}");
        for place in 0..places {
            let from = session.tokens() as usize;
            let own = &text[from..from + rows];
            pass_keeping(engine, session, own, 0)?;
            let (mut total, mut reads) = (vec![0.0; arms.len()], 0);
            for turn in 0..2 * arms.len() {
                let mirrored = if turn < arms.len() {
                    turn
                } else {
                    2 * arms.len() - 1 - turn
                };
                let arm = (mirrored + place) % arms.len();
                let one = with(engine, &mut arms[arm].1, |engine| {
                    pass_keeping(engine, session, own, 0)
                })?;
                total[arm] += one.total.as_secs_f64() * 1e3 / 2.0;
                reads += one.reads;
            }
            if reads == 0 {
                times
                    .iter_mut()
                    .zip(total)
                    .for_each(|(times, total)| times.push(total));
            }
            if place < APART {
                engine.form.apart = true;
                let alone = arms
                    .iter_mut()
                    .map(|(_, choice)| {
                        with(engine, choice, |engine| {
                            pass_keeping(engine, session, own, 0)
                        })
                    })
                    .collect::<io::Result<Vec<_>>>();
                engine.form.apart = false;
                for (parts, one) in parts.iter_mut().zip(alone?) {
                    parts
                        .iter_mut()
                        .zip(alone_in(&one))
                        .for_each(|(all, time)| all.push(time));
                }
            }
            shared.push(share(&arms[0].1, session.tokens(), rows));
            pass(engine, session, own)?;
        }
        println!("end\t{tokens}-{rows}");
        if times[0].is_empty() {
            return Err(io::Error::other(format!(
                "Every place read an expert at {rows} rows"
            )));
        }
        for (arm, (name, _)) in arms.iter().enumerate() {
            // Less than each of the first two ways, at the same place, with quarters.
            let [exact, near] = [0, 1].map(|today: usize| {
                let mut less: Vec<_> = times[today]
                    .iter()
                    .zip(&times[arm])
                    .map(|(today, own)| today - own)
                    .collect();
                less.sort_unstable_by(f64::total_cmp);
                format!(
                    "{:.3}\t{:.3}\t{:.3}",
                    less[less.len() / 2],
                    less[less.len() / 4],
                    less[less.len() * 3 / 4]
                )
            });
            let [score, select, attend] = parts[arm].clone().map(median);
            println!(
                "scoring\t{tokens}\t{rows}\t{name}\t{:.3}\t{exact}\t{near}\t{}\t{score:.3}\t{select:.3}\t{attend:.3}",
                median(times[arm].clone()), times[arm].len(),
            );
        }
        if rows > 1 {
            println!(
                "shared\t{tokens}\t{rows}\t{:.3}",
                shared.iter().sum::<f64>() / shared.len() as f64
            );
        }
    }
    Ok(())
}

fn with<T>(
    engine: &mut Engine,
    choice: &mut Choice,
    run: impl FnOnce(&mut Engine) -> io::Result<T>,
) -> io::Result<T> {
    engine.exchange_choice(choice);
    let result = run(engine);
    engine.exchange_choice(choice);
    result
}

/// The milliseconds of the scores, the choice and the attention of all blocks, whose commands
/// ran one after another. Each block has two commands of `Part::Choice` in that order.
fn alone_in(one: &Verified) -> [f64; 3] {
    let mut sums = [0.0; 3];
    let mut choices = 0;
    for (part, times) in one.parts.iter().zip(&one.times) {
        let place = match part {
            Part::Choice => {
                choices += 1;
                (choices + 1) % 2
            }
            Part::Attention => 2,
            _ => continue,
        };
        sums[place] += (times.end - times.start) * 1e3;
    }
    sums
}

/// The mean share of its 512 blocks that a row of a chain has in common with the row before,
/// in the last attention block, whose lists the choice still holds.
fn share(choice: &Choice, tokens: u32, rows: usize) -> f64 {
    let chain = Rows::chain(tokens, rows);
    // SAFETY: every pass has waited for its commands.
    let lists: Vec<_> = (0..rows)
        .map(|row| unsafe { choice.list(Seen::Pass(&chain), row) })
        .collect();
    let common = |pair: &[Vec<u16>]| {
        let [one, next] = [&pair[0], &pair[1]].map(|list| &list[..list.len() - 1]);
        one.iter()
            .filter(|block| next.binary_search(block).is_ok())
            .count() as f64
            / one.len().max(1) as f64
    };
    lists.windows(2).map(common).sum::<f64>() / (rows - 1).max(1) as f64
}
