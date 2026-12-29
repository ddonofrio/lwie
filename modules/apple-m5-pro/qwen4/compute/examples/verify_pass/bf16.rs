use super::time::{visit, Text, COLUMNS};
use crate::trees::Kind;
use lwie_qwen4_metal::engine::{Engine, Form, Rounded};
use std::io;

const ROUNDS: usize = 4;

/// Times trees with the rows of the dense products in f32 and in BF16, all of them
/// and each kind alone, and as the engine stores them (`module`). The arms take turns in mirrored order, and `again` repeats
/// the first. The last lines have the medians of the differences round by round.
pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("rows\tround\tarm\t{COLUMNS}");
    for rows in [2, 4, 6, 8, 12, 16] {
        let never = Rounded::NEVER;
        let arms = [
            ("f32", never),
            ("again", never),
            (
                "mixed",
                Rounded {
                    mixed: rows,
                    ..never
                },
            ),
            (
                "gated",
                Rounded {
                    gated: rows,
                    ..never
                },
            ),
            (
                "head",
                Rounded {
                    head: rows,
                    ..never
                },
            ),
            ("all", Rounded::from(rows)),
            ("module", Rounded::FASTEST),
        ];
        let mut times = [const { Vec::new() }; 7];
        for round in 0..ROUNDS {
            let forward = 0..arms.len();
            let order: Vec<_> = if round % 2 == 0 {
                forward.collect()
            } else {
                forward.rev().collect()
            };
            for arm in order {
                let (name, rounded) = arms[arm];
                let found = visit(
                    engine,
                    text,
                    Kind::Tree,
                    rows,
                    Form {
                        rounded,
                        ..Form::default()
                    },
                )?;
                println!("{rows}\t{round}\t{name}\t{found}");
                times[arm].push((found.device, found.total));
            }
        }
        for (arm, (name, _)) in arms.iter().enumerate().skip(1) {
            let less = |part: fn(&(f64, f64)) -> f64| {
                let differences = times[0]
                    .iter()
                    .zip(&times[arm])
                    .map(|(first, own)| part(first) - part(own))
                    .collect::<Vec<_>>();
                let agree = differences.iter().all(|one| *one > 0.0)
                    || differences.iter().all(|one| *one < 0.0);
                (
                    super::time::median(differences),
                    if agree {
                        "every round agrees"
                    } else {
                        "rounds differ"
                    },
                )
            };
            let ((device, device_sign), (total, total_sign)) =
                (less(|one| one.0), less(|one| one.1));
            println!("# {rows} rows, {name}\tdevice {device:+.3} ms less, {device_sign}\ttotal {total:+.3} ms less, {total_sign}");
        }
    }
    engine.form = Form::default();
    Ok(())
}
