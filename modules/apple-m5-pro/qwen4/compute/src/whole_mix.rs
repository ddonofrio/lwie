//! A whole mix in one dispatch: the scales, which can first add the output of the
//! last block into the streams, the first half and the second half.
//!
//! The groups wait for each other in the dispatch, as `whole_mix.metal` tells. The
//! arithmetic is that of `stream_mix`.

use crate::dense_product::{row_class, Choice, Shape, SOURCE as PRODUCTS};
use crate::qwen4::STREAMS;
use crate::stream_mix::{Half, Norm, SOURCE as HALVES};

const KERNEL: &str = include_str!("whole_mix.metal");

/// The headers of the shared sources.
const HEADERS: &str = "#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n";

/// How a whole mix computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Form {
    pub down: Choice,
    /// With as many threads in a group as `down`.
    pub up: Choice,
    /// A stage before the first half computes the scales and can add an output.
    /// Without it each group of the first half computes them.
    pub scales: bool,
    /// The groups of the second half read their weights before they wait.
    pub preload: bool,
}

impl Form {
    /// A form for passes of `rows` rows. No device has timed it yet, so it takes the
    /// fastest choices of the halves among those with groups of one size.
    pub fn new(scales: bool, rows: usize) -> Self {
        let (down, up) = match row_class(rows) {
            1 | 2 if scales => (Choice::lanes(4, 32), Choice::lanes(4, 1)),
            1 | 2 => (Choice::lanes(8, 32), Choice::lanes(8, 1)),
            _ => (Choice::units(8, 8), Choice::units(8, 2)),
        };
        Self { down: down.spread(), up, scales, preload: true }
    }

    /// The norm that the halves are compiled for.
    pub fn norm(&self) -> Norm {
        if self.scales { Norm::Given } else { Norm::Each }
    }

    /// Whether a kernel for up to `rows` rows can compute so.
    pub fn valid(&self, down: Shape, up: Shape, rows: usize) -> bool {
        let threads = self.down.simds * 32;
        // The sums of the parts, the squares of each stream and the marks.
        let squares = self.down.simds * if self.scales { 1 } else { rows * STREAMS as usize };
        let memory = (threads * rows + squares + 66) * size_of::<f32>();
        Half::Down.valid(self.down, self.norm(), down, rows) && Half::Up.valid(self.up, self.norm(), up, rows)
            && self.down.simds == self.up.simds && self.up.simds >= 4 && !self.up.rounded
            && self.down.outputs() >= 4 && memory <= 32 << 10
    }

    /// The source of a kernel for matrices of these formats.
    pub fn source(&self, down: Shape, up: Shape, rows: usize) -> String {
        // Metal refuses a header inside a namespace, also one that is open already.
        let shared: String = PRODUCTS.lines().chain(HALVES.lines()).filter(|line| !line.starts_with("#include"))
            .flat_map(|line| [line, "\n"]).collect();
        let flags = [("GIVEN", i64::from(self.scales)), ("NORMED", 0), ("LATE", 0)];
        let half = |space: &str, choice: Choice, shape: Shape, parts: &[&str]| {
            let macros: Vec<_> = choice.macros(shape.format, rows, false).into_iter().chain(flags)
                .chain(parts.iter().map(|part| (*part, 1))).collect();
            let define: String = macros.iter().map(|(name, value)| format!("#define {name} {value}\n")).collect();
            let undefine: String = macros.iter().map(|(name, _)| format!("#undef {name}\n")).collect();
            format!("{define}namespace {space} {{\n{shared}}}\n{undefine}#undef FLOATS\n")
        };
        let own = [
            ("GIVEN", self.scales.into()), ("PRELOAD", self.preload.into()), ("UP_MATRIX", self.up.matrix.into()),
            ("ROWS", rows), ("SIMDS", self.down.simds),
        ];
        let own: String = own.iter().map(|(name, value)| format!("#define {name} {value}\n")).collect();
        [
            HEADERS, "#define WITHOUT_KERNELS\n#define HANDOFF device coherent(device)\n",
            &half("down_half", self.down, down, &["MIX_SCALE", "ADDS", "MIX_DOWN"]), &half("up_half", self.up, up, &["MIX_UP"]),
            &own, KERNEL,
        ].concat()
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::WholeMix;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::Form;
    use crate::dense_product::Shape;
    use crate::metal::{Command, Device, Pipeline, View};
    use crate::qwen4::{STREAMS, STREAM_WIDTH, WIDTH};
    use crate::stream_mix::{MixWeights, Scratch};
    use std::io;

    const FLOAT: usize = size_of::<f32>();
    /// Counts of the stages, then a mark for each group of the halves, at most.
    const STATES: usize = 4 + 65 + 64;

    /// One compiled form, for matrices of two formats.
    #[derive(Debug)]
    pub struct WholeMix {
        pipeline: Pipeline,
        form: Form,
        shapes: [Shape; 2],
        rows: usize,
        /// Zeros between two mixes.
        states: View,
    }

    impl WholeMix {
        /// For passes of up to `rows` rows.
        pub fn new(device: &Device, form: Form, down: Shape, up: Shape, rows: usize) -> io::Result<Self> {
            if !form.valid(down, up, rows) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{form:?} does not compute {down:?} and {up:?} for {rows} rows")));
            }
            let pipeline = device.library(&form.source(down, up, rows), &[])?.pipeline("lwie_whole_mix", form.down.simds * 32)?;
            let states = device.buffer(STATES * size_of::<u32>())?.whole();
            Ok(Self { pipeline, form, shapes: [down, up], rows, states })
        }

        /// `streams` holds the four streams of each row and `mixed` takes 2,048 values
        /// for each, in f32. `added` is the output of the block before, with the stream
        /// weights that its mix left in `scratch`. Only a form with the stage of the
        /// scales takes it. A mix waits for the one before.
        pub fn encode(&self, command: &mut Command, mix: &MixWeights, [streams, mixed]: [&View; 2], added: Option<&View>, scratch: &Scratch, rows: usize) {
            let width = WIDTH as usize;
            assert!([mix.down_shape, mix.up_shape] == self.shapes && (1..=self.rows).contains(&rows));
            assert!(mix.down.length() == mix.down_shape.bytes() && mix.up.length() == mix.up_shape.bytes());
            assert!(mix.down.arranged() != Some(false) && mix.up.arranged() != Some(false), "A mix reads arranged matrices: is `prepare` missing?");
            assert!(rows * STREAM_WIDTH as usize * FLOAT <= streams.length() && rows * width * FLOAT <= mixed.length());
            assert!(added.is_none_or(|added| self.form.scales && rows * width * FLOAT <= added.length()));
            let scales = if self.form.scales { rows * STREAMS as usize } else { 0 };
            let downs = mix.down_shape.outputs.div_ceil(self.form.down.outputs());
            // Four outputs give one value of the row.
            let ups = width / (self.form.up.outputs() / STREAMS as usize);
            assert!(4 + downs + ups <= STATES);
            let shape = |shape: Shape, output| [shape.inputs, shape.outputs, rows, shape.inputs, output];
            let constants = shape(mix.down_shape, 0).into_iter().chain(shape(mix.up_shape, width))
                .chain([scales, downs, ups, added.is_some().into()]).map(|value| value as u32).collect::<Vec<_>>();
            command.dispatch(
                &self.pipeline,
                &[
                    &mix.down, &mix.up, &mix.norm, streams, added.unwrap_or(mixed), &scratch.low, &scratch.weights,
                    &scratch.scales, mixed, &self.states,
                ],
                &constants,
                scales + downs + ups,
            );
        }
    }
}
