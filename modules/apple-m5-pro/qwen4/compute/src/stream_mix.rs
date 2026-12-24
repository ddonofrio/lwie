//! The mix of the four streams into the row that a mixer, the experts or the head reads.
//!
//! Two dispatches, the second after the first. `down` norms the streams as it
//! multiplies them, and gives the low-rank rows, the weights that add the block's
//! output back, and the scale of each stream. `up` gives the mixed row.

use crate::decode::Format;
use crate::dense_product::{operands, row_class, Choice, Shape, MOST_ROWS, SOURCE as PRODUCTS};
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
    /// How a pass of `rows` rows computes. These were the fastest in a chain of the
    /// 80 mixes of the blocks on an Apple M5 Pro.
    pub fn choice(self, norm: Norm, rows: usize) -> Choice {
        match (self, row_class(rows)) {
            (Self::Down, 1 | 2) if norm == Norm::Each => Choice::lanes(8, 32).spread(),
            (Self::Down, 1 | 2) => Choice::lanes(4, 32).spread(),
            (Self::Down, 4) => Choice::units(32, 32).spread(),
            (Self::Down, 16) if norm == Norm::Each => Choice::units(8, 8).spread(),
            (Self::Down, _) => Choice::units(16, 16).spread(),
            (Self::Up, 1) => Choice::lanes(4, 1),
            (Self::Up, 2) => Choice::lanes(8, 1),
            (Self::Up, _) => {
                let shape = Shape { format: Format::Q6_K, inputs: MIX_RANK as usize, outputs: STREAM_WIDTH as usize };
                // The kernel of a mix multiplies weights and not codes.
                match operands(shape, rows, false).decode {
                    decode if decode.late() => Choice::units(8, 2),
                    decode => Choice { decode, ..Choice::units(8, 2) },
                }
            }
        }
    }

    /// Without the matrix units, for devices that lack them.
    pub fn in_registers(self) -> Choice {
        match self {
            Self::Down => Choice::lanes(8, 32).spread(),
            Self::Up => Choice::lanes(4, 1),
        }
    }

    /// Whether a kernel for up to `rows` rows can compute so. A rounded `Up` stores
    /// the mixed row in BF16.
    pub fn valid(self, choice: Choice, norm: Norm, shape: Shape, rows: usize) -> bool {
        let common = choice.tiles && !choice.direct && !choice.blocks && !choice.decode.late() && choice.ahead <= 1 && matches!(shape.format, Format::Q8_0 | Format::Q6_K)
            && (1..=MOST_ROWS).contains(&rows);
        let float = size_of::<f32>();
        // The sums of the parts, by row.
        let sums = choice.simds * 32 * rows * float;
        let (fits_shape, memory) = match self {
            Self::Down => (
                shape.inputs == STREAM_WIDTH as usize && choice.valid(shape) && !choice.rounded
                    && choice.parts.is_multiple_of(STREAMS as usize)
                    && [MIX_RANK, MIX_RANK + STREAMS].contains(&(shape.outputs as u64)),
                sums + if norm == Norm::Each { rows * STREAMS as usize * choice.simds * float } else { 0 },
            ),
            Self::Up => (
                shape.inputs == MIX_RANK as usize && shape.outputs == STREAM_WIDTH as usize
                    && if choice.matrix {
                        choice.simds == 4 * choice.parts && [1, 2, 4].contains(&choice.parts)
                    } else {
                        choice.parts == 1 && choice.simds.is_power_of_two() && choice.simds <= 8
                    },
                if choice.matrix { sums } else { 0 } + if norm == Norm::Once { rows * MIX_RANK as usize * float } else { 0 },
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
    /// `StreamMixes::encode_scales` has left them in a dispatch before the first half,
    /// which can also add the output of the last block into the streams.
    Given,
    /// Another kernel has normed the streams already.
    Before,
}

impl Norm {
    /// How a pass of `rows` rows norms. At one row the second half loses more than
    /// the first gains by computing the scales once. From two rows on it is faster.
    pub const fn of(rows: usize) -> Self {
        if rows == 1 { Self::Each } else { Self::Once }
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
    use crate::metal::{Command, Device, Pipeline, View, HARDWARE};
    use crate::qwen4::{Mix, MIX_RANK, STREAMS, STREAM_WIDTH, WIDTH};
    use crate::signals::SOURCE as SIGNALS;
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
        counted: bool,
    }

    impl Kernel {
        /// For passes of up to `rows` rows. Both halves of a mix need the same `norm`.
        pub fn new(device: &Device, half: Half, shape: Shape, choice: Choice, rows: usize, norm: Norm) -> io::Result<Self> {
            Self::compile(device, half, shape, choice, rows, norm, false)
        }

        /// As `new`. With `counted`, a second half counts the columns that it finishes.
        #[allow(clippy::too_many_arguments)] // One compiled form.
        pub fn compile(
            device: &Device, half: Half, shape: Shape, choice: Choice, rows: usize, norm: Norm, counted: bool,
        ) -> io::Result<Self> {
            let counted = counted && half == Half::Up;
            if !half.valid(choice, norm, shape, rows) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{choice:?} does not compute {half:?} of {shape:?} for {rows} rows with the norm {norm:?}")));
            }
            let (own, name) = match half {
                Half::Down => ("MIX_DOWN", "lwie_mix_down"),
                Half::Up => ("MIX_UP", "lwie_mix_up"),
            };
            let mut macros = choice.macros(shape.format, rows, false).to_vec();
            macros.extend([(own, 1), ("LATE", (norm == Norm::Once).into()), ("GIVEN", (norm == Norm::Given).into()), ("NORMED", (norm == Norm::Before).into()), ("COUNTS", counted.into())]);
            let signals = if counted { SIGNALS } else { "" };
            let pipeline = device.library(&format!("{signals}{}", source()), &macros)?.pipeline(name, choice.simds * 32)?;
            Ok(Self { pipeline, half, choice, format: shape.format, rows, norm, counted })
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

        /// `mixed` takes 2,048 values for each row, in BF16 if the choice rounds.
        /// A kernel that counts takes `counts`.
        #[allow(clippy::too_many_arguments)] // The operands of one mix.
        pub fn encode_up(
            &self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, mixed: Rows<'_>, counts: Option<&View>, rows: usize,
        ) {
            assert_eq!(self.counted, counts.is_some(), "Only a mix that counts takes counts");
            self.check(Half::Up, mix.up_shape, &mix.up, streams, rows);
            let (shape, width) = (mix.up_shape, WIDTH as usize);
            mixed.check(rows, width, if self.choice.rounded { 2 } else { FLOAT });
            // The sums have the stride of the outputs of the first half.
            let (low, stride) = if self.norm == Norm::Once { (&scratch.sums, mix.down_shape.outputs) } else { (&scratch.low, shape.inputs) };
            command.dispatch(
                &self.pipeline,
                &[&mix.up, low, streams, &mix.norm, &scratch.scales, mixed.view, &scratch.weights].into_iter().chain(counts).collect::<Vec<_>>(),
                &[shape.inputs, shape.outputs, rows, stride, mixed.stride].map(|value| value as u32),
                // Four outputs give one value of the row.
                width / (self.choice.outputs() / STREAMS as usize),
            );
        }

        fn check(&self, half: Half, shape: Shape, matrix: &View, streams: &View, rows: usize) {
            assert!(self.half == half && self.format == shape.format && half.valid(self.choice, self.norm, shape, self.rows));
            assert!(rows > 0 && rows <= self.rows && matrix.length() == shape.bytes());
            assert!(matrix.arranged() != Some(false), "A mix reads arranged matrices: is `prepare` missing?");
            assert!(rows * STREAM_WIDTH as usize * FLOAT <= streams.length());
        }
    }

    /// The kernels of every mix of the trunk.
    #[derive(Debug)]
    pub struct StreamMixes {
        kernels: HashMap<(Half, Format, usize), Kernel>,
        /// One kernel for passes of every size.
        alike: bool,
        scales: Pipeline,
        adding: Pipeline,
    }

    impl StreamMixes {
        pub fn new(device: &Device) -> io::Result<Self> {
            Self::storing(device, false)
        }

        /// The same with second halves that count the columns that they finish.
        pub fn counted(device: &Device) -> io::Result<Self> {
            Self::build(device, |half, norm, rows| Self::best(device, half, norm, rows), Norm::of, false, true)
        }

        /// The same for the first half of `EarlyMix`, which applies the scales itself at
        /// every size of a pass.
        pub fn after_early(device: &Device, counted: bool) -> io::Result<Self> {
            Self::build(device, |half, norm, rows| Self::best(device, half, norm, rows), |_| Norm::Each, false, counted)
        }

        fn best(device: &Device, half: Half, norm: Norm, rows: usize) -> Choice {
            if device.name() == HARDWARE { half.choice(norm, rows) } else { half.in_registers() }
        }

        /// The same with the mixed rows stored in BF16.
        pub fn into_bf16(device: &Device) -> io::Result<Self> {
            Self::storing(device, true)
        }

        fn storing(device: &Device, rounded: bool) -> io::Result<Self> {
            let choose = |half: Half, norm, rows| Choice { rounded: rounded && half == Half::Up, ..Self::best(device, half, norm, rows) };
            Self::with(device, choose, Norm::of)
        }

        /// With a choice for each half and class of rows, and a norm for each class.
        pub fn with(device: &Device, choose: impl Fn(Half, Norm, usize) -> Choice, norm: impl Fn(usize) -> Norm) -> io::Result<Self> {
            Self::build(device, choose, norm, false, false)
        }

        /// In registers with one kernel for passes of every size, which then have the
        /// same bits.
        pub fn alike(device: &Device) -> io::Result<Self> {
            Self::build(device, |half, _, _| half.in_registers(), |_| Norm::of(1), true, false)
        }

        fn build(
            device: &Device, choose: impl Fn(Half, Norm, usize) -> Choice, norm: impl Fn(usize) -> Norm, alike: bool, counted: bool,
        ) -> io::Result<Self> {
            let classes: &[usize] = if alike { &[MOST_ROWS] } else { &[1, 2, 4, 8, 16] };
            let (rank, wide) = (MIX_RANK as usize, STREAM_WIDTH as usize);
            // The output mix has another format in its second half.
            let halves = [(Half::Down, Format::Q8_0, wide, rank), (Half::Up, Format::Q6_K, rank, wide), (Half::Up, Format::Q8_0, rank, wide)];
            let kernels = std::thread::scope(|scope| {
                let compiling: Vec<_> = halves.iter().flat_map(|half| classes.iter().map(move |&rows| (half, rows))).map(|(half, rows)| {
                    let &(half, format, inputs, outputs) = half;
                    let norm = norm(rows);
                    let choice = choose(half, norm, rows);
                    scope.spawn(move || {
                        let shape = Shape { format, inputs, outputs };
                        Kernel::compile(device, half, shape, choice, rows, norm, counted).map(|kernel| ((half, format, rows), kernel))
                    })
                }).collect();
                compiling.into_iter().map(|one| one.join().expect("compilation does not panic")).collect::<io::Result<_>>()
            })?;
            let scales = |adds| {
                let mut macros = SCALES.macros(Format::Q8_0, 1, false).to_vec();
                macros.extend([("MIX_SCALE", 1), ("ADDS", adds)]);
                device.library(&source(), &macros)?.pipeline("lwie_mix_scale", SCALES.simds * 32)
            };
            Ok(Self { kernels, alike, scales: scales(0)?, adding: scales(1)? })
        }

        /// The scales of the streams, for the kernels of `Norm::Given`, which wait for
        /// them. It first adds the output of the block before, `added`, with the stream
        /// weights that its mix left in `scratch`.
        pub fn encode_scales(&self, command: &mut Command, streams: &View, added: Option<&View>, scratch: &Scratch, rows: usize) {
            let (count, row) = (rows * STREAMS as usize, WIDTH as usize * FLOAT);
            assert!((1..=MOST_ROWS).contains(&rows) && count * row <= streams.length());
            assert!(added.is_none_or(|added| rows * row <= added.length()));
            let pipeline = if added.is_some() { &self.adding } else { &self.scales };
            command.dispatch(pipeline, &[streams, added.unwrap_or(streams), &scratch.weights, &scratch.scales], &[] as &[u32], count);
        }

        /// The first half. The second waits for it.
        pub fn encode_down(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, rows: usize) {
            self.kernel(Half::Down, mix.down_shape, rows).encode_down(command, mix, streams, scratch, rows);
        }

        /// The second half, over the same streams. `mixed` takes 2,048 values for
        /// each row, of f32, or of BF16 after `into_bf16`.
        pub fn encode_up(&self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, mixed: Rows<'_>, rows: usize) {
            self.kernel(Half::Up, mix.up_shape, rows).encode_up(command, mix, streams, scratch, mixed, None, rows);
        }

        /// As `encode_up`, for a set from `counted`.
        #[allow(clippy::too_many_arguments)] // The operands of one mix.
        pub fn encode_up_counted(
            &self, command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, mixed: Rows<'_>, counts: &View, rows: usize,
        ) {
            self.kernel(Half::Up, mix.up_shape, rows).encode_up(command, mix, streams, scratch, mixed, Some(counts), rows);
        }

        fn kernel(&self, half: Half, shape: Shape, rows: usize) -> &Kernel {
            let class = if self.alike { MOST_ROWS } else { row_class(rows) };
            self.kernels.get(&(half, shape.format, class)).unwrap_or_else(|| panic!("No mix has {shape:?}"))
        }
    }
}
