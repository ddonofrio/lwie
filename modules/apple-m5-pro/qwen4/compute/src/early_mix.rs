//! The first half of a mix, started before the streams are complete.
//!
//! The kernel gives what `stream_mix::Half::Down` gives, with the sums in another
//! order. `../../tails.md` explains it.

use crate::dense_product::{Choice, Shape, MOST_ROWS};
use crate::qwen4::{STREAMS, WIDTH};
use crate::signals::COUNTED;

/// How the kernel cuts a mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cut {
    /// Columns of each stream that a threadgroup takes.
    pub columns: usize,
    pub choice: Choice,
}

impl Cut {
    /// Not measured yet: few and large groups as in the products alone.
    pub fn new(rows: usize) -> Self {
        let choice = if rows <= 2 { Choice::lanes(4, 4) } else { Choice::units(4, 4) };
        Self { columns: 256, choice }
    }

    pub fn valid(self, shape: Shape, rows: usize) -> bool {
        let (choice, streams) = (self.choice, STREAMS as usize);
        choice.tiles && !choice.direct && !choice.rounded && choice.ahead <= 1 && choice.valid(shape) && choice.fits(shape, rows)
            && (1..=MOST_ROWS).contains(&rows) && choice.parts.is_multiple_of(streams)
            && [COUNTED, 2 * COUNTED, 4 * COUNTED].contains(&self.columns)
            // Every part has a run of 64 columns, and a group for the squares of each stream.
            && choice.parts / streams <= self.columns / 64 && shape.outputs.div_ceil(choice.outputs()) >= streams
    }

    pub const fn tiles(self) -> usize {
        WIDTH as usize / self.columns
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::EarlyMix;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::Cut;
    use crate::decode::Format;
    use crate::dense_product::{row_class, Shape, MOST_ROWS};
    use crate::metal::{Command, Device, Pipeline, View, HARDWARE};
    use crate::qwen4::{MIX_RANK, STREAMS, STREAM_WIDTH};
    use crate::signals::{Signals, POLLS, SOURCE as SIGNALS};
    use crate::stream_mix::{source, MixWeights, Scratch};
    use std::io;

    const KERNEL: &str = include_str!("early_mix.metal");
    const FLOAT: usize = size_of::<f32>();
    const CLASSES: [usize; 5] = [1, 2, 4, 8, 16];

    /// The kernels for each class of rows, and the sums between their threadgroups.
    #[derive(Debug)]
    pub struct EarlyMix {
        kernels: [(Cut, Pipeline); 5],
        sums: View,
    }

    impl EarlyMix {
        pub fn new(device: &Device) -> io::Result<Self> {
            let units = device.name() == HARDWARE;
            Self::with(device, |rows| {
                let cut = Cut::new(rows);
                if units { cut } else { Cut { choice: cut.choice.in_registers(), ..cut } }
            })
        }

        pub fn with(device: &Device, cut: impl Fn(usize) -> Cut) -> io::Result<Self> {
            let source = &format!("{SIGNALS}{}{KERNEL}", source());
            let shape = Shape { format: Format::Q8_0, inputs: STREAM_WIDTH as usize, outputs: (MIX_RANK + STREAMS) as usize };
            let cuts = CLASSES.map(|rows| (rows, cut(rows)));
            let kernels = std::thread::scope(|scope| {
                cuts.map(|(rows, cut)| scope.spawn(move || {
                    if !cut.valid(shape, rows) {
                        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{cut:?} does not cut a mix of {rows} rows")));
                    }
                    let mut macros = cut.choice.macros(shape.format, rows, false).to_vec();
                    macros.push(("COLUMNS", cut.columns as i64));
                    Ok((cut, device.library(source, &macros)?.pipeline("lwie_mix_early", cut.choice.simds * 32)?))
                })).map(|one| one.join().expect("compilation does not panic"))
            });
            let tiles = cuts.iter().map(|(_, cut)| cut.tiles()).max().expect("there are five");
            let sums = MOST_ROWS * STREAMS as usize * tiles * (shape.outputs + 4) * FLOAT;
            let mut built = Vec::with_capacity(kernels.len());
            for kernel in kernels {
                built.push(kernel?);
            }
            Ok(Self { kernels: built.try_into().expect("there are five"), sums: device.buffer(sums)?.whole() })
        }

        /// As `StreamMixes::encode_down`, for the second halves of
        /// `StreamMixes::after_early`. No barrier has to stand between this and
        /// the dispatches that add into the streams, if `signals` counts them.
        pub fn encode(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, signals: &Signals, rows: usize) {
            let shape = mix.down_shape;
            let class = CLASSES.iter().position(|&class| class == row_class(rows)).expect("every class has a kernel");
            let (cut, pipeline) = &self.kernels[class];
            assert!(shape.format == Format::Q8_0 && cut.valid(shape, rows) && mix.down.length() == shape.bytes());
            assert!(mix.down.arranged() != Some(false), "A mix reads arranged matrices: is `prepare` missing?");
            assert!(rows * STREAM_WIDTH as usize * FLOAT <= streams.length());
            let [inputs, outputs, count] = [shape.inputs, shape.outputs, rows].map(|value| value as u32);
            command.dispatch(
                pipeline,
                &[&mix.down, streams, &mix.norm, &scratch.low, &scratch.weights, &scratch.scales, &self.sums, signals.whole()],
                // `Early` of the source.
                &[inputs, outputs, count, inputs, 0, signals.streams.wanted(), POLLS],
                shape.outputs.div_ceil(cut.choice.outputs()) * cut.tiles(),
            );
        }
    }
}
