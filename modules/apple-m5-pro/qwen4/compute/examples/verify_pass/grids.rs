//! Times other sizes and orders of the threadgroups, and mixes in short code, in whole
//! passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Shape, Sizes};
use lwie_qwen4_metal::engine::{Engine, Form, Grids};
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::qwen4::{MIX_RANK, STREAM_WIDTH};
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

/// Which mixes have short code.
#[derive(Default, Clone, Copy)]
struct Slim {
    /// SIMD groups and parts of each half in the matrix units. None leaves the usual kernel.
    down: Option<(usize, usize)>,
    up: Option<(usize, usize)>,
    /// Also at 1 and 2 rows, where the usual kernels use registers.
    small: bool,
    /// The second half in registers loops over its runs.
    looped: bool,
}

/// The matrix that a half of a block's mix reads.
fn shape(half: Half) -> Shape {
    let (inputs, outputs) = (MIX_RANK as usize, STREAM_WIDTH as usize);
    match half {
        Half::Down => Shape { format: Format::Q8_0, inputs: outputs, outputs: inputs },
        Half::Up => Shape { format: Format::Q6_K, inputs, outputs },
    }
}

fn mixes(device: &Device, slim: Slim) -> io::Result<Option<[StreamMixes; 2]>> {
    let build = |rounded| {
        let choose = |half: Half, norm: Norm, rows: usize| {
            let usual = half.choice(norm, Sizes::default().form(rows));
            let choice = match if half == Half::Down { slim.down } else { slim.up } {
                Some((simds, parts)) if usual.matrix || slim.small => {
                    // At 16 rows the sums of the largest split leave a group no memory for its rows.
                    Some(half.slim(simds, parts, norm, rows)).filter(|choice| half.valid(*choice, norm, shape(half), rows)).unwrap_or(usual)
                }
                _ if slim.looped && half == Half::Up && !usual.matrix => Choice { slim: true, ..usual },
                _ => usual,
            };
            Choice { rounded: rounded && half == Half::Up, ..choice }
        };
        StreamMixes::with(device, choose, |_| Norm::DEFAULT)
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
    let both = Slim { down: Some((8, 8)), up: Some((8, 2)), ..Slim::default() };
    let down = |split| Slim { down: Some(split), ..Slim::default() };
    let up = |split| Slim { up: Some(split), ..Slim::default() };
    for (name, slim) in [
        ("slim", both), ("slim, all rows", Slim { small: true, ..both }), ("looped", Slim { looped: true, ..Slim::default() }),
        ("slim down", down((8, 8))), ("slim down 16", down((16, 16))),
        ("slim up", up((8, 2))), ("slim up 4", up((4, 1))), ("slim up 16", up((16, 4))),
    ] {
        arms.push((name, Arm { mixes: mixes(engine.device(), slim)?, ..Arm::default() }));
    }
    arms.push(("all", Arm { grids: all, recurrent: wide(engine)?, mixes: mixes(engine.device(), both)? }));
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
