//! Times the forms of the expert products in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::engine::{self, Engine};
use lwie_qwen4_metal::expert_step::{ExpertStep, Form, Options};
use std::error::Error;

/// The expert step and whether its route starts beside the mix.
type Arm = (ExpertStep, bool);

/// Every form runs the same passes, one after the other, with every expert in memory.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let (plain, usual) = (Form::PLAIN, Form::default());
    // Until this is decided: the shared expert in tiles, and when its lanes load early.
    let forms = if arguments.iter().any(|argument| argument == "--tiles") {
        let tiles = |shared_late| Form { tiled_shared: true, shared_late, ..usual };
        vec![("usual", usual, true), ("again", usual, true), ("tiles", tiles(0), true), ("tiles, late at one", tiles(1), true), ("tiles, late", tiles(2), true)]
    } else {
        vec![
            ("plain", plain, false),
            ("again", plain, false),
            ("narrow", Form { narrow: true, ..plain }, false),
            ("narrow-wide", Form { ahead: false, rounded: false, ..usual }, false),
            ("unrounded", Form { rounded: false, ..usual }, false),
            ("usual", usual, false),
            ("shared tiles", Form { tiled_shared: true, ..usual }, false),
            // Does something at 3 and 4 rows only.
            ("early route", usual, true),
        ]
    };
    let mut arms = forms.into_iter()
        .map(|(name, form, early)| Ok((name, (ExpertStep::new(engine.device(), &Options { form, ..Options::default() })?, early))))
        .collect::<Result<Vec<(&str, Arm)>, std::io::Error>>()?;
    let mut tiled = engine.tiled_shared()?;
    compare(engine, text, &sizes(arguments)?, &mut arms, |engine, (experts, early_route), turned| {
        let apart = if turned { experts.form() } else { engine.experts().form() }.tiled_shared;
        if apart {
            engine.exchange_matrices(&mut tiled);
        }
        engine.exchange_experts(experts);
        engine.form = engine::Form { early_route: turned && *early_route, ..engine::Form::default() };
    })
}
