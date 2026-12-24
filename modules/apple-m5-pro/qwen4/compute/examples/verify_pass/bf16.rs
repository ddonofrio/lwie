use super::time::{compare, Text, COLUMNS};
use lwie_qwen4_metal::engine::{Engine, Form, Rounded};
use std::io;

/// Times trees with the rows of the dense products in f32 and in BF16, all of them
/// and each kind alone.
pub fn run(engine: &mut Engine, text: &Text) -> io::Result<()> {
    println!("rows\tround\tarm\t{COLUMNS}");
    for rows in [2, 4, 6, 8, 12, 16] {
        let never = Rounded::NEVER;
        let arms = [
            ("f32", never),
            ("again", never),
            ("mixed", Rounded { mixed: rows, ..never }),
            ("gated", Rounded { gated: rows, ..never }),
            ("head", Rounded { head: rows, ..never }),
            ("all", Rounded::from(rows)),
        ];
        compare(engine, text, rows, &arms.map(|(name, rounded)| (name, Form { rounded, ..Form::default() })))?;
    }
    Ok(())
}
