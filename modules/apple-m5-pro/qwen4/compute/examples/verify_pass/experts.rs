//! Times the forms of the expert products in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::expert_step::{ExpertStep, Form, Options};
use std::error::Error;

/// Every form runs the same passes, one after the other, with every expert in memory.
/// The first of `--forms` is the one that the others are compared with.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (plain, usual) = (Form::PLAIN, Form::default());
    let forms = [
        ("plain", plain),
        ("again", plain),
        (
            "narrow",
            Form {
                narrow: true,
                ..plain
            },
        ),
        (
            "narrow-wide",
            Form {
                ahead: false,
                rounded: false,
                ..usual
            },
        ),
        (
            "unrounded",
            Form {
                rounded: false,
                ..usual
            },
        ),
        ("usual", usual),
        ("usual-again", usual),
        (
            "long-route",
            Form {
                short_route: false,
                ..usual
            },
        ),
    ];
    let chosen = match arguments.iter().position(|argument| argument == "--forms") {
        Some(at) => arguments
            .get(at + 1)
            .ok_or("--forms needs names")?
            .split(',')
            .map(|name| {
                forms
                    .into_iter()
                    .find(|form| form.0 == name)
                    .ok_or(format!("Unknown form {name}"))
            })
            .collect::<Result<_, _>>()?,
        None => forms.to_vec(),
    };
    let mut arms = chosen
        .into_iter()
        .map(|(name, form)| {
            Ok((
                name,
                ExpertStep::new(
                    engine.device(),
                    &Options {
                        form,
                        ..Options::default()
                    },
                )?,
            ))
        })
        .collect::<Result<Vec<(&str, ExpertStep)>, std::io::Error>>()?;
    compare(
        engine,
        text,
        &sizes(arguments)?,
        &mut arms,
        |engine, experts, _| {
            engine.exchange_experts(experts);
        },
    )
}
