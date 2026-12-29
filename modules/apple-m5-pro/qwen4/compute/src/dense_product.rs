//! Products of a stored dense matrix with the 1 to 16 rows of a pass.

pub mod arrange;

use crate::decode::Format;
use crate::gguf::Tensor;
use crate::qwen4::{Mix, Mixer, Trunk};

/// The most rows of a pass.
pub const MOST_ROWS: usize = 16;

pub const SOURCE: &str = include_str!("dense_product.metal");

/// The dense matrices that a pass multiplies, in its order. The n-gram embedding
/// has its own.
pub fn matrices<'a>(trunk: &Trunk<'a>) -> Vec<&'a Tensor> {
    let mix = |mix: &Mix<'a>| [mix.down, mix.up];
    let mut all = Vec::new();
    for layer in &trunk.layers {
        all.extend(mix(&layer.mixer_mix));
        match &layer.mixer {
            Mixer::Recurrent(own) => all.extend([own.qkv_gate, own.beta_alpha, own.output]),
            Mixer::Attention(own) => all.extend([
                own.q,
                own.k,
                own.v,
                own.indexer_q,
                own.indexer_k,
                own.output,
            ]),
        }
        all.extend(mix(&layer.expert_mix));
        let experts = &layer.experts;
        all.extend([
            experts.router,
            experts.shared_gate,
            experts.shared_up,
            experts.shared_down,
        ]);
    }
    all.extend(mix(&trunk.output_mix));
    all.push(trunk.output);
    all
}

/// The format and the size of a matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    pub format: Format,
    pub inputs: usize,
    pub outputs: usize,
}

impl Shape {
    /// Panics on a tensor that is not a matrix.
    pub fn of(tensor: &Tensor) -> Self {
        let &[inputs, outputs] = tensor.dimensions.as_slice() else {
            panic!("Tensor {} is not a matrix", tensor.name)
        };
        Self {
            format: tensor.format,
            inputs: inputs as usize,
            outputs: outputs as usize,
        }
    }

    pub const fn bytes(&self) -> usize {
        self.outputs * self.inputs / self.format.block_values() * self.format.block_bytes()
    }
}

/// How a kernel computes. The source explains each choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Choice {
    /// Whether the matrix has the order of `arrange`.
    pub tiles: bool,
    /// In the matrix units of the M5, with rows rounded to BF16.
    pub matrix: bool,
    pub simds: usize,
    pub parts: usize,
    pub spread: bool,
    /// Whether the rows are stored in BF16.
    pub rounded: bool,
    /// Whether the matrix units read the stored rows from memory. The rows then
    /// need room for 16.
    pub direct: bool,
    /// How a lane loads arranged codes: 0 four at a time, 1 a run at once, 2 the
    /// next run while it multiplies this one, 3 four at a time with the rows in
    /// threadgroup memory.
    pub ahead: u8,
    /// Whether the matrix units multiply tiles of 8 rows. With `direct` or where `decode` is late.
    pub short: bool,
    /// Whether a part takes 256 inputs at a time.
    pub blocks: bool,
    /// Whether a part takes 32 inputs at a time, in the shortest code.
    pub slim: bool,
    pub decode: Decode,
    pub bits: Bits,
}

/// Where the bits of a code are, and which of them a kernel reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Bits {
    /// All of them, in the order of `arrange`.
    #[default]
    Together,
    /// All of them, in the two parts of `output::parts`. Only Q6_K.
    Apart,
    /// The four high ones of the same order. The others count as their middle.
    High,
}

/// How the matrix units get their weights from the codes of Q8_0, Q5_K or Q6_K.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Decode {
    /// Takes the zero point off the code before the scale.
    #[default]
    Centred,
    /// Leaves the zero point to the minimum.
    Offset,
    /// The same, with four codes unpacked at once.
    Unpacked,
    /// In FP16. Q8_0 keeps its bits, and the others round their scale once more.
    Half,
    /// Decodes and multiplies nothing. For measurements only.
    Alone,
    /// Multiplies bytes that it does not decode. For measurements only.
    Skipped,
    /// Multiplies the codes themselves, as int8, and applies the scales to the sums.
    /// The weights then do not round.
    Late,
    /// The same with the codes in registers and not in threadgroup memory.
    LateHeld,
    /// Puts each code into the mantissa of an FP16 value, which converts no integer. In
    /// registers too.
    Mantissa,
    /// The same with the code as a subnormal value. The GPU has to keep subnormal FP16
    /// numbers. The M5 Pro does. One that takes them for zero gives wrong weights, so a port
    /// to another GPU has to check this first, or take `Mantissa`.
    Subnormal,
}

impl Decode {
    /// What registers can take of it. It changes no value there.
    const fn in_registers(self) -> Self {
        if matches!(self, Self::Mantissa) {
            self
        } else {
            Self::Centred
        }
    }

    /// What the timing programs add to the name of a choice.
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Centred => "",
            Self::Offset => "-offset",
            Self::Unpacked => "-unpacked",
            Self::Half => "-half",
            Self::Alone => "-decode-only",
            Self::Skipped => "-undecoded",
            Self::Late => "-late",
            Self::LateHeld => "-late-held",
            Self::Mantissa => "-mantissa",
            Self::Subnormal => "-subnormal",
        }
    }

    /// Whether the units multiply the codes and not the weights.
    pub const fn late(self) -> bool {
        matches!(self, Self::Late | Self::LateHeld)
    }
}

/// What a choice of the matrix units can change without another split of the work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Operands {
    pub decode: Decode,
    pub blocks: bool,
    /// Only over rows stored in BF16.
    pub direct: bool,
    pub short: bool,
}

impl Choice {
    /// In registers, with rows of f32.
    pub const fn lanes(simds: usize, parts: usize) -> Self {
        Self {
            tiles: true,
            matrix: false,
            simds,
            parts,
            spread: false,
            rounded: false,
            direct: false,
            ahead: 0,
            short: false,
            blocks: false,
            slim: false,
            decode: Decode::Centred,
            bits: Bits::Together,
        }
    }

    /// In the matrix units, with rows of f32.
    pub const fn units(simds: usize, parts: usize) -> Self {
        Self {
            matrix: true,
            ..Self::lanes(simds, parts)
        }
    }

    /// Over rows stored in BF16.
    pub const fn rounded(self) -> Self {
        Self {
            rounded: true,
            ..self
        }
    }

    /// With each of `operands` that the choice allows for the matrix and for passes of
    /// up to `rows` rows. Registers stay as they are.
    pub fn with(self, operands: Operands, shape: Shape, rows: usize) -> Self {
        let changes: [fn(&mut Self, Operands); 4] = [
            |choice, to| choice.direct = to.direct,
            |choice, to| choice.blocks = to.blocks,
            |choice, to| choice.decode = to.decode,
            |choice, to| choice.short = to.short,
        ];
        let mut choice = Self {
            direct: false,
            blocks: false,
            slim: false,
            decode: Decode::Centred,
            short: false,
            ..self
        };
        for change in changes {
            let mut next = choice;
            change(&mut next, operands);
            if next.valid(shape) && next.fits(shape, rows) {
                choice = next;
            }
        }
        choice
    }

    pub const fn spread(self) -> Self {
        Self {
            spread: true,
            ..self
        }
    }

    pub const fn ahead(self, ahead: u8) -> Self {
        Self { ahead, ..self }
    }

    pub const fn decode(self, decode: Decode) -> Self {
        Self { decode, ..self }
    }

    /// Over rows stored in BF16 that the matrix units read themselves.
    const fn direct(self) -> Self {
        Self {
            rounded: true,
            direct: true,
            ..self
        }
    }

    const fn short(self) -> Self {
        Self {
            short: true,
            ..self
        }
    }

    /// Short code over stored rows that the units read themselves.
    const fn slim(self) -> Self {
        Self {
            slim: true,
            ..self.direct()
        }
    }

    const fn blocks(self) -> Self {
        Self {
            blocks: true,
            ..self
        }
    }

    /// The fastest choice for a pass of `rows` rows. For the matrices of the model
    /// it comes from the timing in `dense-products.md`, where each product waits
    /// for the one before. Registers win for one and two rows and matrix units from
    /// eight. A pass of three rows takes the choice
    /// of four.
    pub fn new(shape: Shape, rows: usize) -> Self {
        const fn lanes(simds: usize, parts: usize) -> Choice {
            Choice::lanes(simds, parts)
        }
        const fn units(simds: usize, parts: usize) -> Choice {
            Choice::units(simds, parts)
        }
        const M: Decode = Decode::Mantissa;
        const N: Decode = Decode::Subnormal;
        use Format::{BF16, F32, Q5_K, Q6_K, Q8_0};
        // For 1, 2, 4, 8 and 16 rows.
        let choices = match (shape.format, shape.inputs, shape.outputs) {
            (Q8_0, 8192, 260) => [
                lanes(4, 16),
                lanes(8, 32).spread().ahead(1).decode(M),
                units(32, 32).spread().decode(N),
                units(32, 32).spread().decode(N),
                units(16, 16).spread().decode(N),
            ],
            (Q6_K, 256, 8192) => [
                lanes(4, 1).ahead(1).decode(M),
                lanes(4, 1).ahead(1),
                units(4, 4).spread().decode(N),
                units(4, 4).spread().decode(N),
                units(4, 4).spread().decode(N),
            ],
            (Q5_K, 2048, 12288) => [
                lanes(4, 16).ahead(2).decode(M),
                lanes(4, 8).spread().ahead(1).decode(M),
                units(4, 4).spread().decode(N),
                units(8, 8).spread().decode(N),
                units(8, 8).spread().decode(N),
            ],
            (Q8_0, 2048, 64) => [
                lanes(8, 32),
                lanes(8, 32).spread().ahead(1).decode(M),
                lanes(8, 32).spread(),
                units(32, 32).spread().decode(N),
                units(16, 16).spread().decode(N),
            ],
            (Q8_0, 4096, 2048) => [
                lanes(8, 16).spread(),
                lanes(8, 4).spread().ahead(1).decode(M),
                units(8, 8).spread().decode(N),
                units(8, 8).spread().decode(N),
                units(8, 8).spread().decode(N),
            ],
            (F32, 2048, 256) => [
                lanes(4, 16).spread(),
                lanes(8, 32),
                units(16, 16).spread(),
                units(16, 16).spread(),
                units(16, 16).spread(),
            ],
            (Q8_0, 2048, 512) => [
                lanes(8, 16).spread(),
                lanes(8, 16).spread().ahead(1).decode(M),
                units(16, 16).decode(N),
                units(16, 16),
                units(16, 16),
            ],
            (Q8_0, 512, 2048) => [
                lanes(4, 4).spread(),
                lanes(4, 4).spread().decode(M),
                units(4, 4).decode(N),
                units(8, 8).spread().decode(N),
                units(4, 4),
            ],
            (Q8_0, 2048, 8192) => [
                lanes(4, 16).spread(),
                lanes(8, 4).spread().ahead(3).decode(M),
                units(8, 8).spread().decode(N),
                units(4, 4).decode(N),
                units(8, 8).spread().decode(N),
            ],
            (BF16, 2048, 512) => [
                lanes(8, 16).spread(),
                lanes(4, 16).spread(),
                units(16, 16),
                units(16, 16),
                units(16, 16),
            ],
            (BF16, 2048, 128) => [
                lanes(8, 32).spread(),
                lanes(8, 32).spread(),
                units(32, 32).spread(),
                units(32, 32).spread(),
                units(16, 16).spread(),
            ],
            (Q8_0, 8192, 256) => [
                lanes(8, 64).spread(),
                lanes(32, 64).spread(),
                lanes(16, 64).spread(),
                units(32, 32).spread().decode(N),
                units(16, 16).spread(),
            ],
            (Q8_0, 256, 8192) => [
                lanes(4, 4).spread(),
                lanes(4, 1).ahead(3),
                units(4, 4),
                units(4, 4),
                units(4, 4),
            ],
            (Q6_K, 2048, 248_320) => [
                lanes(8, 16).spread().ahead(2),
                lanes(8, 8).spread().ahead(2).decode(M),
                units(4, 4).spread().decode(M),
                units(4, 4).decode(N),
                units(4, 4).spread().decode(N),
            ],
            // No other matrix has a timing: few outputs take many parts.
            (_, inputs, outputs) => {
                let few = outputs <= 512;
                let most = if few { 16 } else { 4 }.min(inputs / 64);
                let (lanes, units) = (
                    lanes(8, if few { 32.min(inputs / 64) } else { most }),
                    units(most.max(4), most),
                );
                [lanes, lanes, units, units, units]
            }
        };
        choices[row_class(rows).ilog2() as usize]
    }

    /// The fastest choice over rows stored in BF16, from the modes `decode`,
    /// `mantissa`, `cold` and `slim` of `dense_time`. At one row, and
    /// at two for a matrix that gains nothing, it is the kernel of `new`, whose registers
    /// then lose precision.
    pub fn over_bf16(shape: Shape, rows: usize) -> Self {
        use Decode::{Late, LateHeld, Mantissa, Subnormal};
        use Format::{Q5_K, Q6_K, Q8_0};
        const fn units(simds: usize, parts: usize) -> Choice {
            Choice::units(simds, parts).spread()
        }
        let before = Self::new(shape, rows);
        // For 2, 4, 8 and 16 rows.
        let choices = match (shape.format, shape.inputs, shape.outputs) {
            (Q8_0, 8192, 260) => [
                before,
                units(32, 32).decode(Subnormal),
                units(32, 32).decode(Subnormal),
                units(16, 16).direct().decode(Subnormal),
            ],
            (Q6_K, 256, 8192) => [
                before,
                Self::units(4, 1).direct().short().blocks().decode(LateHeld),
                Self::units(4, 1).direct().short().decode(LateHeld),
                units(4, 4).direct().decode(Subnormal),
            ],
            (Q5_K, 2048, 12288) => [
                units(16, 16).slim().decode(Subnormal),
                units(16, 16).slim().decode(Subnormal),
                units(16, 16).slim().decode(Subnormal),
                units(8, 8).slim().decode(Subnormal),
            ],
            (Q8_0, 2048, 64) => [
                before,
                units(16, 16).slim().short().decode(Subnormal),
                units(16, 16).slim().short().decode(Subnormal),
                units(16, 16).slim().decode(Subnormal),
            ],
            (Q8_0, 4096, 2048) => [
                units(4, 4).slim().short().decode(Subnormal),
                units(16, 4).slim().decode(Subnormal),
                units(4, 4).slim().short().decode(Subnormal),
                units(8, 4).slim().decode(Mantissa),
            ],
            (Q8_0, 2048, 512) => [
                units(16, 16).slim().short().decode(Subnormal),
                units(16, 16).slim().short().decode(Subnormal),
                units(16, 16).slim().decode(Subnormal),
                units(16, 16).slim().decode(Subnormal),
            ],
            (Q8_0, 512, 2048) => [
                units(4, 4).slim().short().decode(Subnormal),
                units(4, 4).slim().decode(Subnormal),
                units(8, 8).slim().decode(Subnormal),
                units(8, 8).slim().decode(Mantissa),
            ],
            (Q8_0, 2048, 8192) => [
                units(8, 8).slim().short().decode(Mantissa),
                units(8, 8).slim().short().decode(Subnormal),
                units(8, 8).slim().short().decode(Subnormal),
                units(8, 8).slim().decode(Subnormal),
            ],
            (Q8_0, 8192, 256) => [
                before,
                Self::lanes(32, 64).spread().ahead(1).decode(Mantissa),
                units(16, 16).direct().short().blocks().decode(Late),
                units(16, 16).direct().decode(Subnormal),
            ],
            (Q8_0, 256, 8192) => [
                units(4, 4).slim().short().decode(Mantissa),
                units(4, 4).slim().short().decode(Mantissa),
                units(4, 4).slim().short().decode(Mantissa),
                units(16, 4).slim().decode(Mantissa),
            ],
            (Q6_K, 2048, 248_320) => [
                before,
                units(8, 8).slim().short().decode(Mantissa),
                units(8, 8).slim().short().decode(Mantissa),
                units(4, 4).slim().decode(Mantissa),
            ],
            _ => [before; 4],
        };
        match row_class(rows) {
            1 => before,
            class => choices[class.ilog2() as usize - 1],
        }
        .rounded()
    }

    pub const fn bits(self, bits: Bits) -> Self {
        Self { bits, ..self }
    }

    /// The fastest choice for the four high bits of the head.
    pub fn estimating(shape: Shape, rows: usize, rounded: bool) -> Self {
        let choice = match (shape.inputs, shape.outputs, row_class(rows)) {
            (2048, 248_320, 1) => Self::lanes(4, 16).ahead(2),
            (2048, 248_320, 2) => Self::lanes(8, 8).spread().ahead(2).decode(Decode::Mantissa),
            _ if rounded => Self::over_bf16(shape, rows),
            (2048, 248_320, 4) => Self::units(4, 4).spread().decode(Decode::Mantissa),
            (2048, 248_320, _) => Self::units(4, 4).spread().decode(Decode::Subnormal),
            _ => Self::new(shape, rows),
        };
        Self {
            rounded,
            bits: Bits::High,
            ..choice
        }
    }

    /// The same without the matrix units, for devices that lack them. Such a device
    /// can also refuse groups of more than 256 threads.
    pub fn in_registers(self) -> Self {
        Self {
            matrix: false,
            direct: false,
            short: false,
            blocks: false,
            slim: false,
            decode: self.decode.in_registers(),
            simds: self.simds.min(8),
            ..self
        }
    }

    /// One choice for passes of every size, in registers. The size then changes
    /// neither the rounding of the rows nor the order of the sums, which checks for
    /// equal results need. It is slower.
    pub fn alike(shape: Shape) -> Self {
        Self::new(shape, 1).in_registers()
    }

    /// Whether the sums of the parts fit the 32 KiB of a threadgroup.
    pub fn fits(&self, shape: Shape, rows: usize) -> bool {
        let sums = if self.parts == 1 {
            0
        } else {
            self.simds * 32 * rows * size_of::<f32>()
        };
        // Rows of 2,048 inputs, and the sums of a kernel for Q5_K.
        let held = if self.ahead == 3 {
            rows * (8 << 10) + rows * 256
        } else {
            0
        };
        // What a late decoding prepares for the units: codes, scales and minimums, and rows. And
        // the sums of the rows, which a minimum multiplies.
        let late = if self.decode.late() {
            let columns = match shape.format {
                Format::Q8_0 => 256,
                _ if self.decode == Decode::LateHeld => 512,
                _ => 2048 + 512,
            };
            let tile = if self.short { 8 } else { MOST_ROWS };
            self.simds * (columns + if self.direct { 0 } else { tile * 128 })
                + if shape.format == Format::Q5_K {
                    rows * 256
                } else {
                    0
                }
        } else {
            0
        };
        sums + held + late <= 32 << 10 && (!self.short || rows <= 8)
    }

    /// Outputs that a threadgroup computes.
    pub const fn outputs(&self) -> usize {
        self.simds * 32 / self.parts
    }

    pub fn valid(&self, shape: Shape) -> bool {
        let threads = self.simds * 32;
        self.simds.is_power_of_two() && self.simds <= 32 && self.parts.is_power_of_two() && self.parts <= threads
            && shape.inputs.is_multiple_of(256) && self.parts <= shape.inputs / 64
            && (!self.matrix || self.parts <= self.simds)
            && (!self.direct || self.matrix && self.rounded)
            && (!self.short || self.direct || self.decode.late())
            && (!self.slim || self.direct && self.spread && !self.blocks && matches!(self.decode, Decode::Mantissa | Decode::Subnormal) && shape.outputs.is_multiple_of(32))
            && (!self.blocks || (shape.inputs / 256).is_multiple_of(self.parts))
            && (!self.blocks && self.decode == Decode::Centred
                || (self.matrix || !self.blocks && self.decode == Decode::Mantissa) && self.tiles && !matches!(shape.format, Format::F32 | Format::BF16))
            && (shape.format != Format::Q8_0 || !matches!(self.decode, Decode::Offset | Decode::Unpacked))
            // The units read whole tiles of 32 columns.
            && (!self.decode.late() || shape.outputs.is_multiple_of(32))
            && (self.ahead == 0 || self.ahead <= 3 && (self.ahead < 3 || shape.inputs <= 2048) && self.tiles && !self.matrix && !matches!(shape.format, Format::F32 | Format::BF16))
            && arrange::supported(shape.format)
            && (self.bits == Bits::Together || self.tiles && shape.format == Format::Q6_K)
            && (self.bits != Bits::High || !self.decode.late())
            && (self.tiles || !matches!(shape.format, Format::Q5_K | Format::Q6_K))
            && (shape.format != Format::Q5_K || shape.inputs <= 2048)
    }

    /// The order of the matrix that the kernel reads.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) const fn order(&self) -> crate::metal::ByteOrder {
        use crate::metal::ByteOrder;
        match self.bits {
            Bits::Together if !self.tiles => ByteOrder::File,
            Bits::Together => ByteOrder::Tiles,
            Bits::Apart | Bits::High => ByteOrder::Parts,
        }
    }

    /// The macros of the source for passes of up to `rows` rows.
    pub fn macros(&self, format: Format, rows: usize, add: bool) -> [(&'static str, i64); 16] {
        let format = match format {
            Format::F32 => 0,
            Format::BF16 => 1,
            Format::Q8_0 => 2,
            Format::Q5_K => 3,
            Format::Q6_K if self.bits == Bits::High => 5,
            Format::Q6_K => 4,
            _ => panic!("No dense product reads {format:?}"),
        };
        [
            ("FORMAT", format),
            ("SPLIT", (self.bits != Bits::Together).into()),
            ("TILES", self.tiles.into()),
            ("ROWS", rows as i64),
            ("SIMDS", self.simds as i64),
            ("PARTS", self.parts as i64),
            ("SPREAD", self.spread.into()),
            ("MATRIX", self.matrix.into()),
            ("ROUNDED", self.rounded.into()),
            ("DIRECT", self.direct.into()),
            ("AHEAD", self.ahead.into()),
            ("SHORT", self.short.into()),
            ("BLOCKS", self.blocks.into()),
            ("SLIM", self.slim.into()),
            ("DECODE", self.decode as i64),
            ("ADD", add.into()),
        ]
    }
}

/// The rows that the kernel for a pass of `rows` is compiled for.
pub fn row_class(rows: usize) -> usize {
    assert!(
        (1..=MOST_ROWS).contains(&rows),
        "A pass has 1 to {MOST_ROWS} rows, and this one {rows}"
    );
    rows.next_power_of_two()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{prepare, DenseProducts, Kernel, Rows};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{arrange, row_class, Bits, Choice, Shape, MOST_ROWS, SOURCE};
    use crate::dense::Weights;
    use crate::gguf::Tensor;
    use crate::metal::{ByteOrder, Command, Device, Pipeline, View, HARDWARE};
    use crate::qwen4::STREAMS;
    use std::collections::{HashMap, HashSet};
    use std::io;

    /// Rewrites matrices in the order that the products read, and marks them. A
    /// matrix that has the mark stays as it is.
    ///
    /// # Safety
    /// No command and no other thread uses the matrices during the call.
    pub unsafe fn prepare(weights: &Weights, matrices: &[&Tensor]) -> io::Result<()> {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        for tensor in matrices {
            let view = weights.view(tensor)?;
            match view.order() {
                Some(ByteOrder::Tiles) => continue,
                Some(ByteOrder::Parts) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Tensor {} is in two parts", tensor.name),
                    ))
                }
                _ => {}
            }
            // SAFETY: the caller leaves the matrix to this call.
            let bytes = unsafe { view.bytes_mut() };
            arrange::arrange(tensor.format, Shape::of(tensor).inputs, bytes, threads)?;
            view.mark(ByteOrder::Tiles);
        }
        Ok(())
    }

    /// Consecutive rows in a view, with `stride` values from one to the next.
    /// Rows start at a multiple of 16 bytes.
    #[derive(Debug, Clone, Copy)]
    pub struct Rows<'a> {
        pub view: &'a View,
        pub stride: usize,
    }

    impl Rows<'_> {
        /// Panics when `rows` of `width` values are not in the view.
        pub(crate) fn check(&self, rows: usize, width: usize, bytes: usize) {
            assert!(
                self.stride >= width && self.stride.is_multiple_of(4),
                "Rows of {width} values have a stride of {}",
                self.stride
            );
            assert!(
                ((rows - 1) * self.stride + width) * bytes <= self.view.length(),
                "{rows} rows are not in their view"
            );
        }
    }

    /// One compiled choice for matrices of one format.
    #[derive(Debug)]
    pub struct Kernel {
        pipeline: Pipeline,
        choice: Choice,
        rows: usize,
        add: bool,
    }

    impl Kernel {
        /// For passes of up to `rows` rows. With `add`, the outputs go into the streams.
        pub fn new(
            device: &Device,
            shape: Shape,
            choice: Choice,
            rows: usize,
            add: bool,
        ) -> io::Result<Self> {
            if !choice.valid(shape) || !(1..=MOST_ROWS).contains(&rows) || !choice.fits(shape, rows)
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{choice:?} does not multiply {shape:?} by {rows} rows"),
                ));
            }
            let library = device.library_alike(SOURCE, &choice.macros(shape.format, rows, add))?;
            let pipeline = library.pipeline("lwie_dense", choice.simds * 32)?;
            Ok(Self {
                pipeline,
                choice,
                rows,
                add,
            })
        }

        /// How large its code is, to compare choices (`Library::code_bytes`).
        pub fn code_bytes(
            device: &Device,
            shape: Shape,
            choice: Choice,
            rows: usize,
            add: bool,
        ) -> io::Result<u64> {
            device
                .library(SOURCE, &choice.macros(shape.format, rows, add))?
                .code_bytes("lwie_dense", &[])
        }

        pub fn choice(&self) -> Choice {
            self.choice
        }

        /// `output` takes `rows` rows of the outputs of `matrix`. A kernel that adds
        /// takes the streams there, and in `weights` the four of each row. The rest
        /// is as in `DenseProducts::encode`. Panics on a matrix marked with an order
        /// that the kernel does not read.
        #[allow(clippy::too_many_arguments)] // The operands of one product.
        pub fn encode(
            &self,
            command: &mut Command,
            shape: Shape,
            matrix: &View,
            input: Rows<'_>,
            output: Rows<'_>,
            weights: Option<&View>,
            rows: usize,
        ) {
            assert!(
                rows > 0
                    && rows <= self.rows
                    && self.choice.valid(shape)
                    && matrix.length() == shape.bytes()
            );
            assert!(
                matrix.order().is_none_or(|order| order == self.choice.order()),
                "A kernel got a matrix of {shape:?} in an order that it does not read: is `prepare` missing?"
            );
            let read = if !self.choice.direct {
                rows
            } else if self.choice.short {
                8
            } else {
                MOST_ROWS
            };
            input.check(read, shape.inputs, if self.choice.rounded { 2 } else { 4 });
            assert_eq!(
                self.add,
                weights.is_some(),
                "Only a kernel that adds takes stream weights"
            );
            let streams = STREAMS as usize;
            match weights {
                Some(weights) => {
                    assert!(
                        output.stride == shape.outputs
                            && rows * streams * size_of::<f32>() <= weights.length()
                    );
                    output.check(rows * streams, shape.outputs, size_of::<f32>());
                }
                None => output.check(rows, shape.outputs, size_of::<f32>()),
            }
            let constants = [
                shape.inputs,
                shape.outputs,
                rows,
                input.stride,
                output.stride,
            ]
            .map(|value| value as u32);
            command.dispatch(
                &self.pipeline,
                // The place of the weights is never empty.
                &[
                    matrix,
                    input.view,
                    output.view,
                    weights.unwrap_or(output.view),
                ],
                &constants,
                shape.outputs.div_ceil(self.choice.outputs()),
            );
        }
    }

    /// The kernels for a set of matrices, each with the fastest choice for its
    /// shape and the rows of the pass.
    #[derive(Debug)]
    pub struct DenseProducts {
        kernels: HashMap<(Choice, crate::decode::Format, usize, bool), Kernel>,
        kind: Kind,
        bits: Bits,
    }

    impl DenseProducts {
        /// Compiles for matrices that `prepare` has arranged. `add` marks those
        /// whose outputs go into the streams.
        pub fn new(device: &Device, matrices: &[(Shape, bool)]) -> io::Result<Self> {
            Self::build(
                device,
                matrices,
                Kind::fastest(device, false),
                Bits::Together,
            )
        }

        /// The same for rows stored in BF16.
        pub fn over_bf16(device: &Device, matrices: &[(Shape, bool)]) -> io::Result<Self> {
            Self::build(
                device,
                matrices,
                Kind::fastest(device, true),
                Bits::Together,
            )
        }

        /// The same with `Choice::alike`, and one kernel for passes of every size.
        pub fn alike(device: &Device, matrices: &[(Shape, bool)]) -> io::Result<Self> {
            Self::build(device, matrices, Kind::Alike, Bits::Together)
        }

        /// For a matrix in two parts, over rows of f32 or of BF16. `alike` is as in the function above.
        pub(crate) fn of_parts(
            device: &Device,
            shape: Shape,
            bits: Bits,
            alike: bool,
            rounded: bool,
        ) -> io::Result<Self> {
            let kind = if alike {
                Kind::Alike
            } else {
                Kind::fastest(device, rounded)
            };
            Self::build(device, &[(shape, false)], kind, bits)
        }

        fn build(
            device: &Device,
            matrices: &[(Shape, bool)],
            kind: Kind,
            bits: Bits,
        ) -> io::Result<Self> {
            let mut wanted = HashSet::new();
            for &(shape, add) in matrices {
                for rows in [1, 2, 4, 8, 16].map(|rows| kind.class(rows)) {
                    wanted.insert((kind.choice(shape, rows, bits), shape.format, rows, add));
                    // Three rows share the kernel class of four, whose choice is the same.
                }
            }
            let kernels = std::thread::scope(|scope| {
                let compiling: Vec<_> = wanted
                    .into_iter()
                    .map(|key| {
                        scope.spawn(move || {
                            let (choice, format, rows, add) = key;
                            // The inputs only bound the choice, which has fitted a shape above.
                            let inputs = if choice.blocks {
                                256 * choice.parts
                            } else {
                                64 * choice.parts.max(4)
                            };
                            let shape = Shape {
                                format,
                                inputs,
                                outputs: 32,
                            };
                            Kernel::new(device, shape, choice, rows, add)
                                .map(|kernel| (key, kernel))
                        })
                    })
                    .collect();
                compiling
                    .into_iter()
                    .map(|one| one.join().expect("compilation does not panic"))
                    .collect::<io::Result<_>>()
            })?;
            Ok(Self {
                kernels,
                kind,
                bits,
            })
        }

        /// Multiplies `rows` rows of f32, or of BF16 after `over_bf16`. `matrix` has the arranged order, and
        /// `shape` is one of those given to `new`.
        pub fn encode(
            &self,
            command: &mut Command,
            shape: Shape,
            matrix: &View,
            input: Rows<'_>,
            output: Rows<'_>,
            rows: usize,
        ) {
            self.kernel(shape, rows, false)
                .encode(command, shape, matrix, input, output, None, rows);
        }

        /// As `encode`, and adds each output into the four streams of its row,
        /// times the weight of the stream.
        #[allow(clippy::too_many_arguments)] // The operands of one product.
        pub fn encode_add(
            &self,
            command: &mut Command,
            shape: Shape,
            matrix: &View,
            input: Rows<'_>,
            streams: &View,
            weights: &View,
            rows: usize,
        ) {
            let streams = Rows {
                view: streams,
                stride: shape.outputs,
            };
            self.kernel(shape, rows, true).encode(
                command,
                shape,
                matrix,
                input,
                streams,
                Some(weights),
                rows,
            );
        }

        fn kernel(&self, shape: Shape, rows: usize, add: bool) -> &Kernel {
            let class = self.kind.class(rows);
            self.kernels
                .get(&(
                    self.kind.choice(shape, class, self.bits),
                    shape.format,
                    class,
                    add,
                ))
                .unwrap_or_else(|| panic!("No kernel was compiled for {shape:?}"))
        }
    }

    /// What decides the choice of each kernel.
    #[derive(Debug, Clone, Copy)]
    enum Kind {
        Fastest,
        /// For devices that lack the matrix units.
        Registers,
        /// Over rows stored in BF16.
        Rounded,
        RoundedRegisters,
        Alike,
    }

    impl Kind {
        fn fastest(device: &Device, rounded: bool) -> Self {
            match (device.name() == HARDWARE, rounded) {
                (true, false) => Self::Fastest,
                (false, false) => Self::Registers,
                (true, true) => Self::Rounded,
                (false, true) => Self::RoundedRegisters,
            }
        }

        /// The rows that the kernel of a pass is compiled for. One kernel for every
        /// size: fast math can order the same sums in another way in each of several.
        fn class(self, rows: usize) -> usize {
            if matches!(self, Self::Alike) {
                MOST_ROWS
            } else {
                row_class(rows)
            }
        }

        fn choice(self, shape: Shape, rows: usize, bits: Bits) -> Choice {
            if bits == Bits::High {
                return match self {
                    Self::Fastest => Choice::estimating(shape, rows, false),
                    Self::Registers => Choice::estimating(shape, rows, false).in_registers(),
                    Self::Rounded => Choice::estimating(shape, rows, true),
                    Self::RoundedRegisters => Choice::estimating(shape, rows, true).in_registers(),
                    Self::Alike => Choice::estimating(shape, 1, false).in_registers(),
                };
            }
            match self {
                Self::Fastest => Choice::new(shape, rows),
                Self::Registers => Choice::new(shape, rows).in_registers(),
                Self::Rounded => Choice::over_bf16(shape, rows),
                Self::RoundedRegisters => Choice::over_bf16(shape, rows).in_registers(),
                Self::Alike => Choice::alike(shape),
            }
            .bits(bits)
        }
    }
}
