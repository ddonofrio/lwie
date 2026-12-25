//! Times other sizes and orders of the threadgroups, and mixes in short code, in whole
//! passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::dense_product::{Choice, Sizes};
use lwie_qwen4_metal::engine::{Engine, Form, Grids};
use lwie_qwen4_metal::recurrent::Recurrent;
use lwie_qwen4_metal::stream_mix::{Half, Norm, StreamMixes};
use std::{error::Error, io};

/// The kernels that an arm puts in the place of the usual ones.
#[derive(Default)]
struct Arm {
    grids: Grids,
    recurrent: Option<[Recurrent; 2]>,
    mixes: Option<[StreamMixes; 2]>,
}

/// SIMD groups and parts of each half of a mix in short code. None leaves the usual kernel.
type Split = Option<(usize, usize)>;

/// Mixes in short code where the usual ones use the matrix units.
fn mixes(engine: &Engine, down: Split, up: Split) -> io::Result<Option<[StreamMixes; 2]>> {
    let build = |rounded| {
        let choose = |half: Half, norm: Norm, rows: usize| {
            let usual = half.choice(norm, Sizes::default().form(rows));
            let choice = match if half == Half::Down { down } else { up } {
                Some((simds, parts)) if usual.matrix => Choice { simds, parts, ..half.slim(norm, rows) },
                _ => usual,
            };
            Choice { rounded: rounded && half == Half::Up, ..choice }
        };
        StreamMixes::with(engine.device(), choose, |_| Norm::DEFAULT)
    };
    Ok(Some([build(false)?, build(true)?]))
}

pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let wide = |engine: &Engine| {
        let (device, sizes) = (engine.device(), Sizes::default());
        io::Result::Ok(Some([Recurrent::compile(device, 16, sizes)?, Recurrent::into_bf16(device, 16, sizes)?]))
    };
    let all = Grids { small_first: true, parted_add: true };
    let mut arms = vec![
        ("usual", Arm::default()),
        ("again", Arm::default()),
        ("small first", Arm { grids: Grids { small_first: true, ..Grids::default() }, ..Arm::default() }),
        ("parted add", Arm { grids: Grids { parted_add: true, ..Grids::default() }, ..Arm::default() }),
        ("wide state", Arm { recurrent: wide(engine)?, ..Arm::default() }),
    ];
    let (eight, sixteen) = (Some((8, 8)), Some((16, 16)));
    for (name, down, up) in [
        ("slim down", eight, None), ("slim down 16", sixteen, None),
        ("slim up", None, Some((8, 2))), ("slim up 4", None, Some((4, 1))), ("slim up 16", None, Some((16, 4))),
    ] {
        arms.push((name, Arm { mixes: mixes(engine, down, up)?, ..Arm::default() }));
    }
    arms.push(("all", Arm { grids: all, recurrent: wide(engine)?, mixes: mixes(engine, eight, Some((8, 2)))? }));
    compare(engine, text, &sizes(arguments)?, &mut arms, |engine, arm, turned| {
        if let Some(recurrent) = &mut arm.recurrent {
            engine.exchange_recurrent(recurrent);
        }
        if let Some(mixes) = &mut arm.mixes {
            engine.exchange_mixes(mixes);
        }
        engine.form = Form { grids: if turned { arm.grids } else { Grids::default() }, ..Form::default() };
    })
}
