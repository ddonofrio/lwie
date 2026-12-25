//! Times other sizes and orders of the threadgroups, and mixes in short code, in whole
//! passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Decode, Shape, Sizes};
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
    decode: Decode,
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
                    Some(half.slim(simds, parts, norm, rows)).map(|choice| if slim.decode == Decode::Subnormal { choice.decode(slim.decode) } else { choice }).filter(|choice| half.valid(*choice, norm, shape(half), rows)).unwrap_or(usual)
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
    let split = |down, up| Slim { down, up, small: true, ..Slim::default() };
    let (eight, two) = (Some((8, 8)), Some((8, 2)));
    let mut arms = vec![("usual", Arm::default()), ("again", Arm::default())];
    for (name, slim) in [
        ("slim", split(eight, two)), ("slim, up 16", split(eight, Some((16, 4)))), ("slim, up 4", split(eight, Some((4, 1)))),
        ("slim, down 4", split(Some((4, 4)), two)), ("slim, down 16", split(Some((16, 16)), two)),
        ("slim, subnormal", Slim { decode: Decode::Subnormal, ..split(eight, two) }),
        ("only down", split(eight, None)), ("only up", split(None, two)),
    ] {
        arms.push((name, Arm { mixes: mixes(engine.device(), slim)?, ..Arm::default() }));
    }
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
