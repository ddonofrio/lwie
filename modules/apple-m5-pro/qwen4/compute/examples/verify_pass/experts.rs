//! Times the forms of the expert products in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::engine::{self, Engine};
use lwie_qwen4_metal::expert_step::{ExpertStep, Form, Options};
use std::error::Error;

/// An expert step and whether its route starts beside the mix.
type Arm = (ExpertStep, bool);

/// With `--short`, the forms with less code against the usual one. Every form runs
/// the same passes, one after the other, with every expert in memory.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (plain, usual) = (Form::PLAIN, Form::default());
    let forms = if arguments.iter().any(|argument| argument == "--short") { vec![
        ("usual", usual, false),
        ("again", usual, false),
        ("short units", Form { short_units: true, ..usual }, false),
        ("short lanes", Form { short_lanes: true, ..usual }, false),
        ("short route", Form { short_route: true, ..usual }, false),
        ("short", Form { short_units: true, short_lanes: true, short_route: true, ..usual }, false),
    ] } else { vec![
        ("plain", plain, false),
        ("again", plain, false),
        ("narrow", Form { narrow: true, ..plain }, false),
        ("narrow-wide", Form { ahead: false, rounded: false, ..usual }, false),
        ("unrounded", Form { rounded: false, ..usual }, false),
        ("usual", usual, false),
        // Does something at 3 and 4 rows only.
        ("early route", usual, true),
    ] };
    let mut arms = forms.into_iter()
        .map(|(name, form, early)| Ok((name, (ExpertStep::new(engine.device(), &Options { form, ..Options::default() })?, early))))
        .collect::<Result<Vec<(&str, Arm)>, std::io::Error>>()?;
    compare(engine, text, &sizes(arguments)?, &mut arms, |engine, (experts, early), turned| {
        engine.form = engine::Form { early_route: turned && *early, ..engine::Form::default() };
        engine.exchange_experts(experts);
    })
}
