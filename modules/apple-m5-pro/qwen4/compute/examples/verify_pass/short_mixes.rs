//! Times the mixes in short code against the longer kernels before them, in whole passes.

use super::compare::{compare, sizes};
use super::time::Text;
use lwie_qwen4_metal::dense_product::{row_class, Choice};
use lwie_qwen4_metal::engine::Engine;
use lwie_qwen4_metal::metal::Device;
use lwie_qwen4_metal::stream_mix::{Half, Norm, StreamMixes};
use std::{error::Error, io};

/// The kernels of the engine before the short code.
fn longer(half: Half, rows: usize) -> Choice {
    match (half, row_class(rows)) {
        (Half::Down, 1 | 2) => Choice::lanes(4, 8).spread(),
        (Half::Down, _) => Choice::units(8, 8).spread(),
        (Half::Up, 1) => Choice::lanes(4, 1),
        (Half::Up, 2) => Choice::lanes(8, 1),
        (Half::Up, _) => Choice::units(8, 2),
    }
}

/// Mixes with the second half in another split for 3 rows and more, or all in longer code.
fn mixes(
    device: &Device,
    long: bool,
    up: Option<(usize, usize)>,
) -> io::Result<Option<[StreamMixes; 2]>> {
    let build = |rounded| {
        let choose = |half: Half, norm: Norm, rows: usize| {
            let choice = match up {
                _ if long => longer(half, rows),
                Some((simds, parts)) if half == Half::Up && (3..=8).contains(&rows) => {
                    half.slim(simds, parts, norm, rows)
                }
                _ => half.choice(norm, row_class(rows)),
            };
            Choice {
                rounded: rounded && half == Half::Up,
                ..choice
            }
        };
        StreamMixes::with(device, choose, |_| Norm::DEFAULT)
    };
    Ok(Some([build(false)?, build(true)?]))
}

/// `long` first, so each line says what an arm saves against it.
pub fn run(engine: &mut Engine, text: &Text, arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let device = engine.device();
    let mut arms = [
        ("long", mixes(device, true, None)?),
        ("long again", mixes(device, true, None)?),
        ("usual", None),
        ("up 8", mixes(device, false, Some((8, 2)))?),
        ("up 16", mixes(device, false, Some((16, 4)))?),
    ];
    compare(
        engine,
        text,
        &sizes(arguments)?,
        &mut arms,
        |engine, mixes, _| {
            if mixes.is_some() {
                let own = mixes
                    .take()
                    .expect("an arm keeps the mixes that it replaced");
                *mixes = Some(engine.replace_mixes(own));
            }
        },
    )
}
