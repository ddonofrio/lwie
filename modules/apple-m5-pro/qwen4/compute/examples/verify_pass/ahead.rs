use super::time::{median, visit, Text, COLUMNS};
use crate::trees::Kind;
use lwie_qwen4_metal::engine::{Ahead, Engine, Form};
use std::io;

const ROUNDS: usize = 4;
const SIZES: [usize; 4] = [1, 4, 2, 8];
const MB: usize = 1_000_000;

/// A place, the amounts to try there, and how to set one.
type Place = (&'static str, &'static [usize], fn(&mut Ahead, usize));

/// Times trees with weights read ahead at one place of the pass, in several amounts. Then
/// it takes the amount of each place that won in every round, and times them together in
/// new rounds. The arms take turns in mirrored order, and `again` repeats the first.
pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("rows\tround\tarm\t{COLUMNS}");
    let none = Ahead::NONE;
    let places: [Place; 7] = [
        ("second", &[2 * MB], |ahead, bytes| ahead.second = bytes),
        ("input", &[3 * MB, 6 * MB], |ahead, bytes| ahead.input = bytes),
        ("output", &[5 * MB, 9 * MB], |ahead, bytes| ahead.output = bytes),
        ("router", &[3 * MB], |ahead, bytes| ahead.router = bytes),
        ("shared", &[2 * MB], |ahead, bytes| ahead.shared = bytes),
        ("next", &[3 * MB], |ahead, bytes| ahead.next = bytes),
        ("n-gram", &[9 * MB], |ahead, bytes| ahead.ngram = bytes),
    ];
    for rows in SIZES {
        let mut arms = vec![("none".to_owned(), none), ("again".to_owned(), none)];
        for (name, amounts, set) in &places {
            for &bytes in *amounts {
                let mut ahead = none;
                set(&mut ahead, bytes);
                arms.push((format!("{name} {} MB", bytes / MB), ahead));
            }
        }
        let gains = compare(engine, text, rows, &arms)?;
        let mut picked = none;
        let mut gains = gains.into_iter().skip(1);
        for (_, amounts, set) in &places {
            let best = amounts.iter().zip(gains.by_ref().take(amounts.len())).filter(|(_, (_, wins))| *wins)
                .max_by(|a, b| a.1.0.total_cmp(&b.1.0));
            if let Some((&bytes, _)) = best {
                set(&mut picked, bytes);
            }
        }
        println!("# {rows} rows, picked: {picked:?}");
        if picked != none {
            compare(engine, text, rows, &[("none".into(), none), ("again".into(), none), ("picked".into(), picked)])?;
        }
    }
    engine.form = Form::default();
    Ok(())
}

/// For each arm but the first, the milliseconds that it saves and whether it does in every round.
fn compare(engine: &mut Engine, text: &Text, rows: usize, arms: &[(String, Ahead)]) -> io::Result<Vec<(f64, bool)>> {
    let mut times = vec![Vec::new(); arms.len()];
    for round in 0..ROUNDS {
        let mut order: Vec<_> = (0..arms.len()).collect();
        order.rotate_left(round / 2 * arms.len() / 2);
        if round % 2 == 1 {
            order.reverse();
        }
        for arm in order {
            let found = visit(engine, text, Kind::Tree, rows, Form { ahead: arms[arm].1, ..Form::default() })?;
            println!("{rows}\t{round}\t{}\t{found}", arms[arm].0);
            times[arm].push((found.device, found.total));
        }
    }
    Ok(arms.iter().enumerate().skip(1).map(|(arm, (name, _))| {
        let less = |part: fn(&(f64, f64)) -> f64| {
            let differences: Vec<_> = times[0].iter().zip(&times[arm]).map(|(first, own)| part(first) - part(own)).collect();
            let wins = differences.iter().all(|one| *one > 0.0);
            let agree = wins || differences.iter().all(|one| *one < 0.0);
            (median(differences), wins, if agree { "every round agrees" } else { "rounds differ" })
        };
        let ((device, _, device_sign), (total, wins, total_sign)) = (less(|one| one.0), less(|one| one.1));
        println!("# {rows} rows, {name}\tdevice {device:+.3} ms less, {device_sign}\ttotal {total:+.3} ms less, {total_sign}");
        (total, wins)
    }).collect())
}
