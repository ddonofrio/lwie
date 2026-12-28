//! Times forms that are off until a measurement decides them, in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::expert_step::{ExpertStep, Options};
use lwie_qwen4_metal::recurrent::Recurrent;
use std::error::Error;

enum Arm {
    Usual,
    Recurrent([Recurrent; 2]),
    Experts(Box<ExpertStep>),
}

/// The wide tiles run only at sizes of more than 8 rows, which are the only ones that they change.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    for rows in sizes(arguments)? {
        let device = engine.device();
        let mut arms = vec![("usual", Arm::Usual), ("again", Arm::Usual), ("short recurrent", Arm::Recurrent(Recurrent::short(device)?))];
        if rows > 8 {
            for (name, wide_tiles) in [("same experts", false), ("wide tiles", true)] {
                arms.push((name, Arm::Experts(Box::new(ExpertStep::new(device, &Options { wide_tiles, ..Options::default() })?))));
            }
        }
        compare(engine, text, &[rows], &mut arms, |engine, arm, _| match arm {
            Arm::Usual => (),
            Arm::Recurrent(own) => engine.exchange_recurrent(own),
            Arm::Experts(own) => engine.exchange_experts(own),
        })?;
    }
    Ok(())
}
