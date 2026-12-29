//! The products of a prompt chunk with the dense matrices of the model.

use crate::decode::Format;
use crate::dense_product::{self, Choice, Decode, Shape, MOST_ROWS};

/// Rows of a chunk that have memory come in multiples of this, so a product of whole
/// tiles can read past the last row.
pub const ROOM_ROWS: usize = 64;

/// How a product divides its work. The results do not depend on it beyond rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Form {
    /// Weights and rows in registers. So many sets of 16 rows share one decode: 1, 2, 4
    /// or 8.
    Sets(usize),
    /// Weights in threadgroup memory and rows read by the matrix units.
    Staged(Staged),
    /// Weights that stay in the operands of the matrix units.
    Held(Held),
}

/// The choices of `held.metal`, which explains each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Held {
    /// Sets of 16 rows that take the same weights, 1 to 4.
    pub sets: usize,
    /// SIMD groups of a threadgroup, 1, 2 or 4.
    pub simds: usize,
    /// Inputs whose weights wait in the operands, 32 or 64.
    pub inputs: usize,
    /// Whether a lane decodes the scales of an output for the four that use them.
    pub once: bool,
    /// Whether the matrix units read the rows from the buffer.
    pub direct: bool,
    /// Threadgroups of rows side by side for the same outputs. 0 is all of them.
    pub walk: usize,
    /// As in `Staged`.
    pub decode: Decode,
}

impl Held {
    pub const fn new(sets: usize) -> Self {
        Self {
            sets,
            simds: 1,
            inputs: 32,
            once: false,
            direct: false,
            walk: 2,
            decode: Decode::Centred,
        }
    }
}

/// The choices of `staged.metal`, which explains each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Staged {
    /// Rows of a product: 16, 32, 48 or 64.
    pub height: usize,
    /// SIMD groups of a threadgroup: 1, 2 or 4.
    pub simds: usize,
    /// SIMD groups that share the inputs of the same outputs: 1, 2 or 4.
    pub parts: usize,
    /// Inputs that a decode takes, 64 or 32.
    pub batch: usize,
    /// Inputs of a product, 32 or 64, and no more than `batch`.
    pub step: usize,
    /// Whether the outputs of a SIMD group meet in threadgroup memory before it stores them.
    pub gather: bool,
    /// Threadgroups of rows side by side for the same outputs. 0 is all of them.
    pub walk: usize,
    /// `Centred`, `Mantissa` or `Subnormal`. The last two count only for arranged codes.
    pub decode: Decode,
    /// For measurements only, with wrong outputs: 1 decodes one run of weights, and 2 also
    /// multiplies the same rows again and again.
    pub peak: usize,
}

impl Staged {
    /// The one that won on whole prompts.
    pub const BEST: Self = Self {
        simds: 1,
        batch: 32,
        gather: true,
        decode: Decode::Subnormal,
        ..Self::new(48)
    };

    pub const fn new(height: usize) -> Self {
        Self {
            height,
            simds: 2,
            parts: 1,
            batch: 64,
            step: 32,
            gather: false,
            walk: 2,
            decode: Decode::Centred,
            peak: 0,
        }
    }
}

/// Which form each matrix of a prompt takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Selection {
    One(Form),
    /// The fastest one of each matrix, as QWEN4-74 timed them.
    ByMatrix,
    /// The same with another form for the output matrices of the mixers.
    WithOutputs(Form),
}

impl Selection {
    /// Why there is no kernel for some matrix, if there is none.
    pub fn problem(self) -> Option<&'static str> {
        match self {
            Self::One(form) | Self::WithOutputs(form) => form.problem(),
            Self::ByMatrix => None,
        }
    }

    pub fn of(self, shape: Shape) -> Form {
        match self {
            Self::One(form) => form,
            Self::WithOutputs(form) if shape.format == Format::Q8_0 && shape.inputs == 4096 => form,
            Self::ByMatrix | Self::WithOutputs(_) => match shape.format {
                Format::BF16 => Form::NARROW,
                _ if shape.outputs <= 256 => Form::NARROW,
                Format::Q8_0 if shape.inputs == 4096 => Form::OUTPUTS,
                _ => Form::BEST,
            },
        }
    }
}

impl From<Form> for Selection {
    fn from(form: Form) -> Self {
        Self::One(form)
    }
}

impl Default for Form {
    fn default() -> Self {
        Self::BEST
    }
}

impl Form {
    /// The one that won on whole prompts.
    pub const BEST: Self = Self::Staged(Staged::BEST);

    /// The one for the output matrices of the mixers.
    pub const OUTPUTS: Self = Self::Staged(Staged {
        simds: 4,
        ..Staged::BEST
    });

    /// The one for BF16 weights and for few outputs.
    pub const NARROW: Self = Self::Held(Held {
        decode: Decode::Subnormal,
        ..Held::new(2)
    });

    /// Why no kernel has this form, if none has.
    pub fn problem(&self) -> Option<&'static str> {
        match *self {
            Self::Sets(1 | 2 | 4 | 8) => None,
            Self::Sets(_) => {
                Some("A prompt product shares a decode among 1, 2, 4 or 8 sets of rows")
            }
            Self::Staged(own) => {
                let whole = matches!(own.height, 16 | 32 | 48 | 64)
                    && matches!(own.simds, 1 | 2 | 4)
                    && matches!((own.batch, own.step), (64, 32 | 64) | (32, 32));
                let decodes = matches!(
                    own.decode,
                    Decode::Centred | Decode::Mantissa | Decode::Subnormal
                );
                if !matches!(
                    (own.parts, own.simds, own.batch, own.gather),
                    (1, ..) | (2 | 4, 1, 32, true)
                ) {
                    return Some("A staged product in 2 or 4 parts has one SIMD group for each, and gathers what batches of 32 inputs give");
                }
                (!whole || !decodes || own.peak > 2)
                    .then_some("A staged product has 16 to 64 rows, 1, 2 or 4 SIMD groups, and steps of 32 or 64 inputs, no more than it decodes")
            }
            Self::Held(own) => {
                let whole = matches!(own.sets, 1..=4)
                    && matches!(own.simds, 1 | 2 | 4)
                    && matches!(own.inputs, 32 | 64);
                let decodes = matches!(
                    own.decode,
                    Decode::Centred | Decode::Mantissa | Decode::Subnormal
                );
                (!whole || !decodes).then_some("A held product has 1 to 4 sets of rows, 1, 2 or 4 SIMD groups, and 32 or 64 inputs in its operands")
            }
        }
    }

    /// SIMD groups of a threadgroup for a matrix.
    pub fn simds(&self, shape: Shape) -> usize {
        match self {
            Self::Sets(_) => (shape.outputs / 32).clamp(1, 8),
            Self::Staged(own) => own.simds,
            Self::Held(own) => own.simds,
        }
    }

    /// Why the form cannot multiply a matrix, if it cannot.
    pub fn problem_with(&self, shape: Shape) -> Option<&'static str> {
        self.problem().or_else(|| match self {
            Self::Staged(own)
                if own.parts > 1 && !shape.inputs.is_multiple_of(own.batch * own.parts) =>
            {
                Some("The parts of a product take equal numbers of batches")
            }
            _ => None,
        })
    }

    /// Threads of a threadgroup for a matrix.
    pub fn threads(&self, shape: Shape) -> usize {
        let parts = if let Self::Staged(own) = self {
            own.parts
        } else {
            1
        };
        self.simds(shape) * parts * 32
    }

    /// Threadgroups of a product with `rows` rows.
    pub fn groups(&self, shape: Shape, rows: usize) -> usize {
        let simds = self.simds(shape);
        let tile = match self {
            Self::Sets(sets) => sets * 16,
            Self::Staged(own) => own.height,
            Self::Held(own) => own.sets * 16,
        };
        rows.div_ceil(tile) * shape.outputs.div_ceil(simds * 32)
    }

    /// The source of the kernel `lwie_prompt_product` and its macros. `result` is the
    /// number of the stored format in the sources.
    pub fn source(
        &self,
        format: Format,
        arranged: bool,
        simds: usize,
        result: i64,
    ) -> (String, Vec<(&'static str, i64)>) {
        // The registers of a SIMD group always hold 32 outputs.
        let choice = Choice {
            matrix: true,
            tiles: arranged,
            rounded: true,
            ..Choice::lanes(simds, 1)
        };
        match *self {
            Self::Sets(sets) => {
                let mut macros = choice.macros(format, MOST_ROWS, false).to_vec();
                macros.extend([("SETS", sets as i64), ("RESULT", result)]);
                (
                    format!("{}\n{}", dense_product::SOURCE, super::PRODUCT_SOURCE),
                    macros,
                )
            }
            Self::Staged(own) => {
                let codes = arranged && !matches!(format, Format::F32 | Format::BF16);
                let choice = Choice {
                    decode: if codes { own.decode } else { Decode::Centred },
                    ..choice
                };
                let mut macros = choice.macros(format, MOST_ROWS, false).to_vec();
                macros.extend([
                    ("HEIGHT", own.height as i64),
                    ("SHARES", own.parts as i64),
                    ("BATCH", own.batch as i64),
                    ("STEP_INPUTS", own.step as i64),
                    ("WALK", own.walk as i64),
                    ("GATHER", own.gather.into()),
                    ("PEAK", own.peak as i64),
                    ("RESULT", result),
                ]);
                (
                    format!("{}\n{}", dense_product::SOURCE, super::STAGED_SOURCE),
                    macros,
                )
            }
            Self::Held(own) => {
                let codes = arranged && !matches!(format, Format::F32 | Format::BF16);
                let choice = Choice {
                    decode: if codes { own.decode } else { Decode::Centred },
                    direct: own.direct,
                    ..choice
                };
                let mut macros = choice.macros(format, MOST_ROWS, false).to_vec();
                macros.extend([
                    ("SETS", own.sets as i64),
                    ("HELD_INPUTS", own.inputs as i64),
                    ("SCALES_ONCE", own.once.into()),
                    ("WALK", own.walk as i64),
                    ("RESULT", result),
                ]);
                (
                    format!("{}\n{}", dense_product::SOURCE, super::HELD_SOURCE),
                    macros,
                )
            }
        }
    }

    /// What the timing programs call the form.
    pub fn name(&self) -> String {
        match self {
            Self::Sets(sets) => format!("sets-{sets}"),
            Self::Staged(own) => {
                let mut name = format!("staged-{}-{}", own.height, own.simds);
                name += &if own.parts > 1 {
                    format!("-parts-{}", own.parts)
                } else {
                    String::new()
                };
                name += if own.batch == 32 { "-batch-32" } else { "" };
                name += if own.step == 64 { "-step-64" } else { "" };
                name += if own.gather { "-gather" } else { "" };
                name += &match own.walk {
                    2 => String::new(),
                    0 => "-rows-first".into(),
                    walk => format!("-walk-{walk}"),
                };
                name += own.decode.suffix();
                name + ["", "-peak", "-peak-one-place"][own.peak]
            }
            Self::Held(own) => {
                let mut name = format!("held-{}-{}", own.sets, own.simds);
                name += if own.inputs == 64 { "-inputs-64" } else { "" };
                name += if own.once { "-once" } else { "" };
                name += if own.direct { "-direct" } else { "" };
                name += &if own.walk == 2 {
                    String::new()
                } else {
                    format!("-walk-{}", own.walk)
                };
                name + own.decode.suffix()
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Operand, Products, Stored};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Form, Selection, ROOM_ROWS};
    use crate::decode::Format;
    use crate::dense_product::Shape;
    use crate::metal::{Command, Device, Library, Pipeline, View};
    use std::collections::hash_map::{Entry, HashMap};
    use std::io;

    /// Bytes of a row's value in BF16.
    const ROUNDED: usize = 2;

    /// How a product stores its outputs.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub enum Stored {
        Float = 0,
        Half = 1,
        Bfloat = 2,
    }

    impl Stored {
        const fn bytes(self) -> usize {
            match self {
                Self::Float => 4,
                Self::Half | Self::Bfloat => 2,
            }
        }
    }

    /// A matrix with the order of its bytes.
    #[derive(Clone, Copy)]
    pub struct Operand<'a> {
        pub shape: Shape,
        pub view: &'a View,
        /// Whether it has the order of the dense products, or that of the file.
        pub arranged: bool,
    }

    /// A product kernel, by form, format, order, SIMD groups and result.
    type Key = (Form, Format, bool, usize, Stored);

    /// The product kernels of a prompt.
    pub struct Products {
        kernels: HashMap<Key, Pipeline>,
        forms: Selection,
    }

    impl Products {
        /// Compiles a kernel for each matrix, given with its order and its result.
        pub fn new(
            device: &Device,
            forms: impl Into<Selection>,
            matrices: impl IntoIterator<Item = (Shape, bool, Stored)>,
        ) -> io::Result<Self> {
            let (forms, mut kernels) = (forms.into(), HashMap::new());
            for (shape, arranged, stored) in matrices {
                let form = forms.of(shape);
                if let Some(problem) = form.problem_with(shape) {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, problem));
                }
                let key = (form, shape.format, arranged, form.simds(shape), stored);
                if let Entry::Vacant(place) = kernels.entry(key) {
                    place.insert(
                        Self::library(device, key)?
                            .pipeline("lwie_prompt_product", form.threads(shape))?,
                    );
                }
            }
            Ok(Self { kernels, forms })
        }

        fn library(
            device: &Device,
            (form, format, arranged, simds, stored): Key,
        ) -> io::Result<Library> {
            if let Some(problem) = form.problem() {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, problem));
            }
            let (source, macros) = form.source(format, arranged, simds, stored as i64);
            device.library(&source, &macros)
        }

        pub fn forms(&self) -> Selection {
            self.forms
        }

        /// Multiplies `rows` consecutive rows in BF16. Past them, a staged or held product reads up
        /// to the next multiple of `ROOM_ROWS`, and the values there do not matter.
        pub fn encode(
            &self,
            command: &mut Command,
            matrix: Operand<'_>,
            input: &View,
            output: &View,
            stored: Stored,
            rows: usize,
        ) {
            let shape = matrix.shape;
            let form = self.forms.of(shape);
            let read = if !matches!(form, Form::Sets(_)) {
                rows.next_multiple_of(ROOM_ROWS)
            } else {
                rows
            };
            assert!(
                read * shape.inputs * ROUNDED <= input.length()
                    && rows * shape.outputs * stored.bytes() <= output.length()
            );
            assert_eq!(matrix.view.length(), shape.bytes());
            let key = (
                form,
                shape.format,
                matrix.arranged,
                form.simds(shape),
                stored,
            );
            let constants = [
                shape.inputs,
                shape.outputs,
                rows,
                shape.inputs,
                shape.outputs,
            ]
            .map(|value| value as u32);
            command.dispatch(
                &self.kernels[&key],
                &[matrix.view, input, output],
                &constants,
                form.groups(shape, rows),
            );
        }
    }
}
