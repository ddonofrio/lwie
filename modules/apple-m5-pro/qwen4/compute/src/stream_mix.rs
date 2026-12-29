//! The mix of the four streams into the row that a mixer, the experts or the head reads.
//!
//! Two halves, the second after the first. `down` gives the low-rank rows and the
//! weights that add the block's output back. `up` gives the mixed row. The halves norm
//! the streams as they multiply them, or a dispatch before them does (`Norm`).

use crate::decode::Format;
use crate::dense_product::{row_class, Choice, Decode, Shape, MOST_ROWS, SOURCE as PRODUCTS};
use crate::qwen4::{MIX_RANK, STREAMS, STREAM_WIDTH};

/// The most memory that the threads of a group share.
const GROUP_MEMORY: usize = 32 << 10;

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
    /// How a pass of `rows` rows computes. With `Once` these were the fastest in whole
    /// passes on an Apple M5 Pro, and with the other norms in a chain of the 80 mixes of
    /// the blocks.
    pub fn choice(self, norm: Norm, rows: usize) -> Choice {
        match (self, row_class(rows)) {
            (Self::Down, _) if norm == Norm::Once => self.slim(8, 8, norm, rows),
            (Self::Up, 4) if norm == Norm::Once => self.slim(16, 4, norm, rows),
            (Self::Up, _) if norm == Norm::Once => self.slim(8, 2, norm, rows),
            (Self::Down, 1 | 2) if norm == Norm::Each => Choice::lanes(8, 32).spread(),
            (Self::Down, 1 | 2) => Choice::lanes(4, 32).spread(),
            (Self::Down, 4) => Choice::units(32, 32).spread(),
            (Self::Down, 16) if norm == Norm::Each => Choice::units(8, 8).spread(),
            (Self::Down, _) => Choice::units(16, 16).spread(),
            (Self::Up, 1) => Choice::lanes(4, 1),
            (Self::Up, 2) => Choice::lanes(8, 1),
            (Self::Up, _) => Choice::units(8, 2),
        }
    }

    /// A split of the matrix units in short code, for passes of up to `rows` rows.
    pub fn slim(self, simds: usize, parts: usize, norm: Norm, rows: usize) -> Choice {
        let short = self == Self::Up && norm == Norm::Once && rows <= 8;
        Choice {
            slim: true,
            short,
            decode: Decode::Mantissa,
            ..Choice::units(simds, parts).spread()
        }
    }

    /// Without the matrix units, for devices that lack them.
    pub fn in_registers(self) -> Choice {
        match self {
            Self::Down => Choice::lanes(8, 32).spread(),
            Self::Up => Choice::lanes(4, 1),
        }
    }

    /// Over how many groups `choice` spreads the four streams of an output.
    pub fn splits(self, norm: Norm, rows: usize) -> usize {
        match (self, norm, row_class(rows)) {
            (Self::Down, Norm::Once, 16) => 2,
            (Self::Down, Norm::Once, _) => 4,
            _ => 1,
        }
    }

    /// Whether a kernel can spread them so.
    pub fn can_split(self, choice: Choice, norm: Norm, splits: usize) -> bool {
        // A part takes at least 64 of the 2,048 inputs of a stream.
        splits == 1
            || self == Self::Down
                && norm == Norm::Once
                && [2, 4].contains(&splits)
                && choice.parts * splits <= 4 * 32
    }

    /// Whether a kernel for up to `rows` rows can compute so. A rounded `Up` stores
    /// the mixed row in BF16.
    pub fn valid(self, choice: Choice, norm: Norm, shape: Shape, rows: usize) -> bool {
        // The short code of the mixes reads f32. In the second half with `Once` it reads
        // low-rank rows that the group stores in BF16, by whole tiles.
        let stored = self == Self::Up && norm == Norm::Once;
        let slim = !choice.slim
            || choice.matrix
                && choice.spread
                && matches!(choice.decode, Decode::Mantissa | Decode::Subnormal);
        let short = !choice.short || choice.slim && stored && rows <= 8;
        let plain = Choice {
            slim: false,
            short: false,
            ..choice
        };
        let common = slim
            && short
            && choice.tiles
            && !choice.direct
            && !choice.blocks
            && !choice.decode.late()
            && choice.ahead <= 1
            && matches!(shape.format, Format::Q8_0 | Format::Q6_K)
            && (1..=MOST_ROWS).contains(&rows);
        let float = size_of::<f32>();
        // The sums of the parts, by row.
        let sums = choice.simds * 32 * rows * float;
        let (fits_shape, memory) = match self {
            Self::Down => (
                shape.inputs == STREAM_WIDTH as usize
                    && plain.valid(shape)
                    && !choice.rounded
                    && choice.parts.is_multiple_of(STREAMS as usize)
                    && [MIX_RANK, MIX_RANK + STREAMS].contains(&(shape.outputs as u64)),
                sums + if norm == Norm::Each {
                    rows * STREAMS as usize * choice.simds * float
                } else {
                    0
                },
            ),
            Self::Up => (
                shape.inputs == MIX_RANK as usize
                    && shape.outputs == STREAM_WIDTH as usize
                    && if choice.matrix {
                        choice.simds == 4 * choice.parts && [1, 2, 4].contains(&choice.parts)
                    } else {
                        choice.parts == 1 && choice.simds.is_power_of_two() && choice.simds <= 8
                    },
                if choice.matrix { sums } else { 0 }
                    + match (norm, choice.slim) {
                        (Norm::Once, true) => {
                            2 * MIX_RANK as usize * if choice.short { 8 } else { MOST_ROWS }
                        }
                        (Norm::Once, false) => rows * MIX_RANK as usize * float,
                        _ => 0,
                    },
            ),
        };
        common && fits_shape && memory <= GROUP_MEMORY
    }
}

/// Where the streams get their norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Norm {
    /// Every group of the first half computes the scales of all the streams.
    Each,
    /// The first half computes them once, and the second applies them.
    Once,
    /// A dispatch before the first half leaves the scales. It can also add the output
    /// of the last block into the streams.
    Given,
    /// As `Given`, but the dispatch leaves a normed copy of the streams.
    Before,
}

impl Norm {
    /// How the passes norm: only here can the first half spread its streams over more
    /// groups. It was the fastest without a dispatch before the halves at 1 to 16 rows.
    pub const DEFAULT: Self = Self::Once;

    /// Whether the mix can add the output of the block before.
    pub const fn adds(self) -> bool {
        matches!(self, Self::Given | Self::Before)
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Kernel, MixWeights, Scratch, StreamMixes};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{source, Half, Norm};
    use crate::decode::Format;
    use crate::dense::Weights;
    use crate::dense_product::{row_class, Choice, Rows, Shape, MOST_ROWS};
    use crate::metal::{ByteOrder, Command, Device, Pipeline, View, HARDWARE};
    use crate::qwen4::{Mix, MIX_RANK, STREAMS, STREAM_WIDTH, WIDTH};
    use std::collections::HashMap;
    use std::io;

    const FLOAT: usize = size_of::<f32>();
    /// The threads of a group that computes a scale. The source needs the rest of a choice.
    const SCALES: Choice = Choice::lanes(8, 32);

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
        /// The normed streams, for `Norm::Before`.
        pub normed: View,
    }

    impl Scratch {
        pub fn new(device: &Device) -> io::Result<Self> {
            let rows = |values: u64| {
                Ok::<_, io::Error>(device.buffer(MOST_ROWS * values as usize * FLOAT)?.whole())
            };
            Ok(Self {
                low: rows(MIX_RANK)?,
                sums: rows(STREAMS * (MIX_RANK + STREAMS))?,
                weights: rows(STREAMS)?,
                scales: rows(STREAMS)?,
                normed: rows(STREAM_WIDTH)?,
            })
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
        splits: usize,
    }

    impl Kernel {
        /// For passes of up to `rows` rows. Both halves of a mix need the same `norm`.
        /// The streams are spread over the groups of `Half::splits` if `choice` can.
        pub fn new(
            device: &Device,
            half: Half,
            shape: Shape,
            choice: Choice,
            rows: usize,
            norm: Norm,
        ) -> io::Result<Self> {
            let splits = Some(half.splits(norm, rows))
                .filter(|&splits| half.can_split(choice, norm, splits));
            Self::split(device, half, shape, choice, rows, norm, splits.unwrap_or(1))
        }

        /// With the streams of each output spread over `splits` groups. More than one
        /// needs the first half of `Norm::Once`.
        #[allow(clippy::too_many_arguments)]
        pub fn split(
            device: &Device,
            half: Half,
            shape: Shape,
            choice: Choice,
            rows: usize,
            norm: Norm,
            splits: usize,
        ) -> io::Result<Self> {
            if !half.valid(choice, norm, shape, rows) || !half.can_split(choice, norm, splits) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{choice:?} does not compute {half:?} of {shape:?} for {rows} rows with the norm {norm:?}")));
            }
            let (own, name) = match half {
                Half::Down => ("MIX_DOWN", "lwie_mix_down"),
                Half::Up => ("MIX_UP", "lwie_mix_up"),
            };
            let mut macros = choice.macros(shape.format, rows, false).to_vec();
            macros.extend([
                (own, 1),
                ("LATE", (norm == Norm::Once).into()),
                ("GIVEN", (norm == Norm::Given).into()),
                ("NORMED", (norm == Norm::Before).into()),
                ("SPLITS", splits as i64),
            ]);
            let pipeline = device
                .library_alike(&source(), &macros)?
                .pipeline(name, choice.simds * 32)?;
            Ok(Self {
                pipeline,
                half,
                choice,
                format: shape.format,
                rows,
                norm,
                splits,
            })
        }

        /// `streams` holds the four streams of each row, in f32.
        pub fn encode_down(
            &self,
            command: &mut Command,
            mix: &MixWeights,
            streams: &View,
            scratch: &Scratch,
            rows: usize,
        ) {
            self.check(Half::Down, mix.down_shape, &mix.down, streams, rows);
            let shape = mix.down_shape;
            let products = shape.outputs.div_ceil(self.choice.outputs()) * self.splits;
            let (low, scales) = if self.norm == Norm::Once {
                (&scratch.sums, rows * STREAMS as usize)
            } else {
                (&scratch.low, 0)
            };
            command.dispatch(
                &self.pipeline,
                &[
                    &mix.down,
                    streams,
                    &mix.norm,
                    low,
                    &scratch.weights,
                    &scratch.scales,
                ],
                &[shape.inputs, shape.outputs, rows, shape.inputs, 0].map(|value| value as u32),
                // The scales have a group for each stream of a row.
                products + scales,
            );
        }

        /// `mixed` takes 2,048 values for each row, in BF16 if the choice rounds.
        pub fn encode_up(
            &self,
            command: &mut Command,
            mix: &MixWeights,
            streams: &View,
            scratch: &Scratch,
            mixed: Rows<'_>,
            rows: usize,
        ) {
            self.check(Half::Up, mix.up_shape, &mix.up, streams, rows);
            let (shape, width) = (mix.up_shape, WIDTH as usize);
            mixed.check(rows, width, if self.choice.rounded { 2 } else { FLOAT });
            // The sums have the stride of the outputs of the first half.
            let (low, stride) = if self.norm == Norm::Once {
                (&scratch.sums, mix.down_shape.outputs)
            } else {
                (&scratch.low, shape.inputs)
            };
            command.dispatch(
                &self.pipeline,
                &[
                    &mix.up,
                    low,
                    streams,
                    &mix.norm,
                    &scratch.scales,
                    mixed.view,
                    &scratch.weights,
                ],
                &[shape.inputs, shape.outputs, rows, stride, mixed.stride]
                    .map(|value| value as u32),
                // Four outputs give one value of the row.
                width / (self.choice.outputs() / STREAMS as usize),
            );
        }

        fn check(&self, half: Half, shape: Shape, matrix: &View, streams: &View, rows: usize) {
            assert!(
                self.half == half
                    && self.format == shape.format
                    && half.valid(self.choice, self.norm, shape, self.rows)
            );
            assert!(rows > 0 && rows <= self.rows && matrix.length() == shape.bytes());
            assert!(
                matches!(matrix.order(), None | Some(ByteOrder::Tiles)),
                "A mix reads arranged matrices: is `prepare` missing?"
            );
            assert!(rows * STREAM_WIDTH as usize * FLOAT <= streams.length());
        }
    }

    /// The kernels of every mix of the trunk.
    #[derive(Debug)]
    pub struct StreamMixes {
        kernels: HashMap<(Half, Format, usize), Kernel>,
        /// One kernel for passes of every size.
        alike: bool,
        /// The dispatches of `Norm::Given` and `Norm::Before`, without and with the add.
        scales: [Pipeline; 2],
        norms: [Pipeline; 2],
    }

    impl StreamMixes {
        pub fn new(device: &Device) -> io::Result<Self> {
            Self::storing(device, false)
        }

        /// The same with the mixed rows stored in BF16.
        pub fn into_bf16(device: &Device) -> io::Result<Self> {
            Self::storing(device, true)
        }

        fn storing(device: &Device, rounded: bool) -> io::Result<Self> {
            let units = device.name() == HARDWARE;
            let choose = |half: Half, norm, rows| {
                let choice = if units {
                    half.choice(norm, rows)
                } else {
                    half.in_registers()
                };
                Choice {
                    rounded: rounded && half == Half::Up,
                    ..choice
                }
            };
            Self::with(device, choose, |_| Norm::DEFAULT)
        }

        /// With a choice for each half and class of rows, and a norm for each class.
        pub fn with(
            device: &Device,
            choose: impl Fn(Half, Norm, usize) -> Choice,
            norm: impl Fn(usize) -> Norm,
        ) -> io::Result<Self> {
            Self::build(device, choose, norm, false)
        }

        /// In registers with one kernel for passes of every size, which then have the
        /// same bits.
        pub fn alike(device: &Device) -> io::Result<Self> {
            Self::build(
                device,
                |half, _, _| half.in_registers(),
                |_| Norm::DEFAULT,
                true,
            )
        }

        fn build(
            device: &Device,
            choose: impl Fn(Half, Norm, usize) -> Choice,
            norm: impl Fn(usize) -> Norm,
            alike: bool,
        ) -> io::Result<Self> {
            let classes: &[usize] = if alike {
                &[MOST_ROWS]
            } else {
                &[1, 2, 4, 8, 16]
            };
            let (rank, wide) = (MIX_RANK as usize, STREAM_WIDTH as usize);
            // The output mix has another format in its second half.
            let halves = [
                (Half::Down, Format::Q8_0, wide, rank),
                (Half::Up, Format::Q6_K, rank, wide),
                (Half::Up, Format::Q8_0, rank, wide),
            ];
            let kernels = std::thread::scope(|scope| {
                let compiling: Vec<_> = halves
                    .iter()
                    .flat_map(|half| classes.iter().map(move |&rows| (half, rows)))
                    .map(|(half, rows)| {
                        let &(half, format, inputs, outputs) = half;
                        let norm = norm(rows);
                        let choice = choose(half, norm, rows);
                        scope.spawn(move || {
                            let shape = Shape {
                                format,
                                inputs,
                                outputs,
                            };
                            Kernel::new(device, half, shape, choice, rows, norm)
                                .map(|kernel| ((half, format, rows), kernel))
                        })
                    })
                    .collect();
                compiling
                    .into_iter()
                    .map(|one| one.join().expect("compilation does not panic"))
                    .collect::<io::Result<_>>()
            })?;
            let library = |adds| {
                let mut macros = SCALES.macros(Format::Q8_0, 1, false).to_vec();
                macros.extend([("MIX_SCALE", 1), ("ADDS", adds)]);
                device.library_alike(&source(), &macros)
            };
            let (plain, adding) = (library(0)?, library(1)?);
            let both = |name| {
                io::Result::Ok([
                    plain.pipeline(name, SCALES.simds * 32)?,
                    adding.pipeline(name, SCALES.simds * 32)?,
                ])
            };
            Ok(Self {
                kernels,
                alike,
                scales: both("lwie_mix_scale")?,
                norms: both("lwie_mix_norm")?,
            })
        }

        /// Whether `encode_down` takes the output of the block before in a pass of
        /// `rows` rows. If not, the product that ends the block adds it.
        pub fn adds(&self, rows: usize) -> bool {
            self.kernels[&(Half::Down, Format::Q8_0, self.class(rows))]
                .norm
                .adds()
        }

        /// The first half, after the dispatch that norms if there is one. The second
        /// half waits for it. If `adds` says so, `added` can hold the output of the
        /// block before, 2,048 values for each row. The mix adds it into the streams
        /// first, with the weights that the last mix left in `scratch`.
        #[allow(clippy::too_many_arguments)]
        pub fn encode_down(
            &self,
            command: &mut Command,
            mix: &MixWeights,
            streams: &View,
            added: Option<&View>,
            scratch: &Scratch,
            rows: usize,
        ) {
            let kernel = self.kernel(Half::Down, mix.down_shape, rows);
            let (count, row) = (rows * STREAMS as usize, WIDTH as usize * FLOAT);
            assert!(
                count * row <= streams.length()
                    && added.is_none_or(|added| rows * row <= added.length())
            );
            assert!(
                added.is_none() || kernel.norm.adds(),
                "The product that ends a block adds its output in a pass of {rows} rows"
            );
            let (before, own) = match kernel.norm {
                Norm::Each | Norm::Once => {
                    return kernel.encode_down(command, mix, streams, scratch, rows)
                }
                Norm::Given => (&self.scales, vec![&scratch.scales]),
                Norm::Before => (&self.norms, vec![&mix.norm, &scratch.normed]),
            };
            let views = [
                vec![streams, added.unwrap_or(streams), &scratch.weights],
                own,
            ]
            .concat();
            command.dispatch(
                &before[usize::from(added.is_some())],
                &views,
                &[] as &[u32],
                count,
            );
            command.barrier();
            kernel.encode_down(
                command,
                mix,
                Self::read(kernel, streams, scratch),
                scratch,
                rows,
            );
        }

        /// The second half, over the same streams. `mixed` takes 2,048 values for
        /// each row, of f32, or of BF16 after `into_bf16`.
        pub fn encode_up(
            &self,
            command: &mut Command,
            mix: &MixWeights,
            streams: &View,
            scratch: &Scratch,
            mixed: Rows<'_>,
            rows: usize,
        ) {
            let kernel = self.kernel(Half::Up, mix.up_shape, rows);
            kernel.encode_up(
                command,
                mix,
                Self::read(kernel, streams, scratch),
                scratch,
                mixed,
                rows,
            );
        }

        fn class(&self, rows: usize) -> usize {
            if self.alike {
                MOST_ROWS
            } else {
                row_class(rows)
            }
        }

        /// The streams that a kernel reads.
        fn read<'a>(kernel: &Kernel, streams: &'a View, scratch: &'a Scratch) -> &'a View {
            if kernel.norm == Norm::Before {
                &scratch.normed
            } else {
                streams
            }
        }

        /// The kernel for matrices of a shape in passes of `rows` rows.
        pub fn kernel(&self, half: Half, shape: Shape, rows: usize) -> &Kernel {
            self.kernels
                .get(&(half, shape.format, self.class(rows)))
                .unwrap_or_else(|| panic!("No mix has {shape:?}"))
        }
    }
}
