//! Times the forms of the expert products in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::expert_step::{ExpertStep, Form, Options};
use std::error::Error;

/// With `--short`, the forms with less code against the usual one. Every form runs
/// the same passes, one after the other, with every expert in memory.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (plain, usual) = (Form::PLAIN, Form::default());
    let forms = if arguments.iter().any(|argument| argument == "--short") { vec![
        ("usual", usual),
        ("again", usual),
        ("short units", Form { short_units: true, ..usual }),
        ("short lanes", Form { short_lanes: true, ..usual }),
        ("short route", Form { short_route: true, ..usual }),
        ("short", Form { short_units: true, short_lanes: true, short_route: true, ..usual }),
    ] } else { vec![
        ("plain", plain),
        ("again", plain),
        ("narrow", Form { narrow: true, ..plain }),
        ("narrow-wide", Form { ahead: false, rounded: false, ..usual }),
        ("unrounded", Form { rounded: false, ..usual }),
        ("usual", usual),
    ] };
    let mut arms = forms.into_iter()
        .map(|(name, form)| Ok((name, ExpertStep::new(engine.device(), &Options { form, ..Options::default() })?)))
        .collect::<Result<Vec<(&str, ExpertStep)>, std::io::Error>>()?;
    compare(engine, text, &sizes(arguments)?, &mut arms, |engine, experts, _| {
        engine.exchange_experts(experts);
    })
}
