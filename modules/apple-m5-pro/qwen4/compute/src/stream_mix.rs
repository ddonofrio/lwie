//! The mix of the four streams into the row that a mixer, the experts or the head reads.
//!
//! Two dispatches, the second after the first. `down` norms the streams as it
//! multiplies them, and gives the low-rank rows, the weights that add the block's
//! output back, and the scale of each stream. `up` gives the mixed row.

use crate::decode::Format;
use crate::dense_product::{Choice, Shape, SOURCE as PRODUCTS};
use crate::qwen4::{MIX_RANK, STREAMS, STREAM_WIDTH};

const KERNELS: &str = include_str!("stream_mix.metal");

/// The kernels follow the ones of the dense products, whose code they use.
pub fn source() -> String {
    format!("{PRODUCTS}\n{KERNELS}")
}

/// The two halves of a mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Half {
    Down,
    Up,
}

impl Half {
    /// How a pass of `rows` rows computes.
    pub fn choice(self, rows: usize) -> Choice {
        let base = Choice { tiles: true, matrix: false, simds: 8, parts: 32, spread: false, rounded: false, direct: false };
        match self {
            Self::Down if rows >= 8 => Choice { matrix: true, parts: 8, ..base },
            Self::Down => base,
            Self::Up => Choice { matrix: rows > 2, simds: 4, parts: 1, ..base },
        }
    }

    /// Without the matrix units, for devices that lack them.
    pub fn in_registers(self) -> Choice {
        self.choice(1)
    }

    pub fn valid(self, choice: Choice, shape: Shape) -> bool {
        let common = choice.tiles && !choice.spread && !choice.rounded && matches!(shape.format, Format::Q8_0 | Format::Q6_K);
        common && match self {
            Self::Down => shape.inputs == STREAM_WIDTH as usize && choice.valid(shape) && choice.parts.is_multiple_of(STREAMS as usize)
                && [MIX_RANK, MIX_RANK + STREAMS].contains(&(shape.outputs as u64)),
            Self::Up => shape.inputs == MIX_RANK as usize && shape.outputs == STREAM_WIDTH as usize
                && choice.parts == 1 && choice.simds.is_power_of_two() && choice.simds <= 8 && (!choice.matrix || choice.simds == 4),
        }
    }
}

/// Where the streams get their norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Norm {
    /// Every group of the first half computes the scales of all the streams.
    Each,
    /// The first half computes them once, and the second applies them.
    Once,
    /// Another kernel has normed the streams already.
    Before,
}

impl Norm {
    /// How a pass of `rows` rows norms.
    pub const fn of(_rows: usize) -> Self {
        Self::Each
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Kernel, MixWeights, Scratch, StreamMixes};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{source, Half, Norm};
    use crate::decode::Format;
    use crate::dense::Weights;
    use crate::dense_product::{row_class, Choice, Shape, MOST_ROWS};
    use crate::metal::{Command, Device, Pipeline, View, HARDWARE};
    use crate::qwen4::{Mix, MIX_RANK, STREAMS, STREAM_WIDTH, WIDTH};
    use std::collections::HashMap;
    use std::io;

    const FLOAT: usize = size_of::<f32>();

    /// The tensors of one mix. `prepare` has arranged both matrices.
    #[derive(Debug, Clone)]
    pub struct MixWeights {
        pub norm: View,
        pub down: View,
        pub down_shape: Shape,
        pub up: View,
        pub up_shape: Shape,
    }

    impl MixWeights {
        pub fn new(weights: &Weights, mix: &Mix<'_>) -> io::Result<Self> {
            Ok(Self {
                norm: weights.view(mix.norm)?.clone(),
                down: weights.view(mix.down)?.clone(),
                down_shape: Shape::of(mix.down),
                up: weights.view(mix.up)?.clone(),
                up_shape: Shape::of(mix.up),
            })
        }
    }

    /// What `down` leaves for later dispatches. The mixes of a pass can share one,
    /// because the output of a block is added before the next mix starts.
    #[derive(Debug, Clone)]
    pub struct Scratch {
        /// 256 values for each row.
        pub low: View,
        /// The sums of each stream, for kernels that norm once.
        pub sums: View,
        /// The weight of each stream of a row, for `DenseProducts::encode_add`.
        /// The output mix writes none.
        pub weights: View,
        /// The factor that norms each stream of a row.
        pub scales: View,
    }

    impl Scratch {
        pub fn new(device: &Device) -> io::Result<Self> {
            let rows = |values: u64| Ok::<_, io::Error>(device.buffer(MOST_ROWS * values as usize * FLOAT)?.whole());
            Ok(Self { low: rows(MIX_RANK)?, sums: rows(STREAMS * (MIX_RANK + STREAMS))?, weights: rows(STREAMS)?, scales: rows(STREAMS)? })
        }
    }

    /// One compiled half of a mix, for matrices of one format.
    #[derive(Debug)]
    pub struct Kernel {
        pipeline: Pipeline,
        half: Half,
        choice: Choice,
        format: Format,
        rows: usize,
        norm: Norm,
    }

    impl Kernel {
        /// For passes of up to `rows` rows. Both halves of a mix need the same `norm`.
        pub fn new(device: &Device, half: Half, shape: Shape, choice: Choice, rows: usize, norm: Norm) -> io::Result<Self> {
            if !half.valid(choice, shape) || !(1..=MOST_ROWS).contains(&rows) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{choice:?} does not compute {half:?} of {shape:?} for {rows} rows")));
            }
            let (own, name) = match half {
                Half::Down => ("MIX_DOWN", "lwie_mix_down"),
                Half::Up => ("MIX_UP", "lwie_mix_up"),
            };
            let mut macros = choice.macros(shape.format, rows, false).to_vec();
            macros.extend([(own, 1), ("LATE", (norm == Norm::Once).into()), ("NORMED", (norm == Norm::Before).into())]);
            let pipeline = device.library(&source(), &macros)?.pipeline(name, choice.simds * 32)?;
            Ok(Self { pipeline, half, choice, format: shape.format, rows, norm })
        }

        /// `streams` holds the four streams of each row, in f32.
        pub fn encode_down(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, rows: usize) {
            self.check(Half::Down, mix.down_shape, &mix.down, streams, rows);
            let shape = mix.down_shape;
            let products = shape.outputs.div_ceil(self.choice.outputs());
            let (low, scales) = if self.norm == Norm::Once { (&scratch.sums, rows * STREAMS as usize) } else { (&scratch.low, 0) };
            command.dispatch(
                &self.pipeline,
                &[&mix.down, streams, &mix.norm, low, &scratch.weights, &scratch.scales],
                &[shape.inputs, shape.outputs, rows, shape.inputs, 0].map(|value| value as u32),
                // The scales have a group for each stream of a row.
                products + scales,
            );
        }

        /// `mixed` takes 2,048 values for each row.
        pub fn encode_up(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, mixed: &View, rows: usize) {
            self.check(Half::Up, mix.up_shape, &mix.up, streams, rows);
            let (shape, width) = (mix.up_shape, WIDTH as usize);
            assert!(rows * width * FLOAT <= mixed.length());
            // The sums have the stride of the outputs of the first half.
            let (low, stride) = if self.norm == Norm::Once { (&scratch.sums, mix.down_shape.outputs) } else { (&scratch.low, shape.inputs) };
            command.dispatch(
                &self.pipeline,
                &[&mix.up, low, streams, &mix.norm, &scratch.scales, mixed, &scratch.weights],
                &[shape.inputs, shape.outputs, rows, stride, width].map(|value| value as u32),
                // A group computes a fourth of its threads in values of the row.
                width / (self.choice.simds * 32 / STREAMS as usize),
            );
        }

        fn check(&self, half: Half, shape: Shape, matrix: &View, streams: &View, rows: usize) {
            assert!(self.half == half && self.format == shape.format && half.valid(self.choice, shape));
            assert!(rows > 0 && rows <= self.rows && matrix.length() == shape.bytes());
            assert!(rows * STREAM_WIDTH as usize * FLOAT <= streams.length());
        }
    }

    /// The kernels of every mix of the trunk.
    #[derive(Debug)]
    pub struct StreamMixes(HashMap<(Half, Format, usize), Kernel>);

    impl StreamMixes {
        pub fn new(device: &Device) -> io::Result<Self> {
            let units = device.name() == HARDWARE;
            let choose = |half: Half, rows| if units { half.choice(rows) } else { half.in_registers() };
            Self::with(device, choose, Norm::of)
        }

        /// With a choice for each half and class of rows, and a norm for each class.
        pub fn with(device: &Device, choose: impl Fn(Half, usize) -> Choice, norm: impl Fn(usize) -> Norm) -> io::Result<Self> {
            let (rank, wide) = (MIX_RANK as usize, STREAM_WIDTH as usize);
            // The output mix has another format in its second half.
            let halves = [(Half::Down, Format::Q8_0, wide, rank), (Half::Up, Format::Q6_K, rank, wide), (Half::Up, Format::Q8_0, rank, wide)];
            let kernels = std::thread::scope(|scope| {
                let compiling: Vec<_> = halves.iter().flat_map(|half| [1, 2, 4, 8, 16].map(|rows| (half, rows))).map(|(half, rows)| {
                    let &(half, format, inputs, outputs) = half;
                    let (choice, norm) = (choose(half, rows), norm(rows));
                    scope.spawn(move || {
                        let shape = Shape { format, inputs, outputs };
                        Kernel::new(device, half, shape, choice, rows, norm).map(|kernel| ((half, format, rows), kernel))
                    })
                }).collect();
                compiling.into_iter().map(|one| one.join().expect("compilation does not panic")).collect::<io::Result<_>>()
            })?;
            Ok(Self(kernels))
        }

        /// The first half. The second waits for it.
        pub fn encode_down(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, rows: usize) {
            self.kernel(Half::Down, mix.down_shape, rows).encode_down(command, mix, streams, scratch, rows);
        }

        /// The second half, over the same streams. `mixed` takes 2,048 values of
        /// f32 for each row.
        pub fn encode_up(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, mixed: &View, rows: usize) {
            self.kernel(Half::Up, mix.up_shape, rows).encode_up(command, mix, streams, scratch, mixed, rows);
        }

        fn kernel(&self, half: Half, shape: Shape, rows: usize) -> &Kernel {
            self.0.get(&(half, shape.format, row_class(rows))).unwrap_or_else(|| panic!("No mix has {shape:?}"))
        }
    }
}
