use super::time::{compare, Text, COLUMNS};
use lwie_qwen4_metal::engine::{Engine, Form};
use std::io;

/// Times trees whose dispatches start on what the ones before them have finished.
pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("rows\tround\tarm\t{COLUMNS}");
    let one = Form::default();
    let arms = [
        ("one", one),
        ("again", one),
        ("early-mix", Form { early_mix: true, ..one }),
        ("early-state", Form { early_state: true, ..one }),
        ("early-inputs", Form { early_inputs: true, ..one }),
        ("early-output", Form { early_output: true, ..one }),
        ("early-route", Form { early_route: true, ..one }),
        ("same-bits", Form { early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..one }),
        ("both", Form { early_mix: true, early_state: true, ..one }),
        ("settle-beside", Form { settle_beside: true, ..one }),
        ("all", Form { early_mix: true, early_state: true, early_inputs: true, early_output: true, early_route: true, settle_beside: true, ..one }),
    ];
    for rows in [1, 2, 4, 8] {
        compare(engine, text, rows, &arms)?;
    }
    Ok(())
}
