//! Splash's own dense kernels, from the library that its build makes, over its
//! own order of the weights. The numbers follow its code at 4250b866:
//! `runtime/ops/LinearGguf.cpp` (`addGgufColumn` and `addGgufMatrix`),
//! `runtime/ops/KernelSelection.cpp` (`bf16Projection`) and `runtime/metal/abi`.

use super::PLACES;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense::Weights;
use lwie_qwen4_metal::dense_product::{Shape, MOST_ROWS};
use lwie_qwen4_metal::gguf::Tensor;
use lwie_qwen4_metal::metal::{Buffer, ByteOrder, Command, Device, Library, Pipeline, View};
use std::collections::{BTreeMap, HashMap};
use std::io;

/// Of the Mac mini of these timings. Splash asks the system.
const CORES: usize = 16;
/// What Splash takes for an M5 Pro (`DeviceCapabilities.hpp:73`).
const BYTES_PER_SECOND: usize = 290_677_085_356;
/// Outputs and threads of a group (`Gguf.h:113`).
const COLUMNS: usize = 32;
const THREADS: usize = 256;
/// Threads of a group of its prompt kernel (`GGUF_STAGED_THREADS`).
const PREFILL_THREADS: usize = 64;
/// Up to so many rows run the column kernel, and more the matrix kernel.
const COLUMN_ROWS: usize = 2;
/// Its repack writes tiles of so many rows.
const TILE_ROWS: usize = 64;
const PAGE: usize = 16 << 10;
/// Partial sums of a product: at most 8 parts of 512 outputs, or 1 of more.
const PARTIALS: usize = MOST_ROWS * 8 * 512 * 4;

/// The format's number in Splash and the bytes of 256 inputs in each plane
/// (`QuantFormat.h:212`).
fn planes(format: Format) -> Option<(u32, [usize; 3])> {
    Some(match format {
        Format::Q5_K => (3, [128, 32, 16]),
        Format::Q6_K => (4, [128, 64, 20]),
        Format::Q8_0 => (6, [256, 0, 16]),
        _ => return None,
    })
}

/// The part of a matrix that these kernels run. Splash has the four inject rows
/// of a down matrix apart, as rows of F32.
pub fn part(shape: Shape) -> Option<Shape> {
    planes(shape.format).map(|_| Shape {
        outputs: shape.outputs / TILE_ROWS * TILE_ROWS,
        ..shape
    })
}

/// Parts of the inputs, each in a threadgroup of its own (`columnSplits` and
/// `matrixSplits`).
fn splits(shape: Shape, rows: usize) -> usize {
    let bits16 = shape.format.block_bytes() * 128 / shape.format.block_values();
    let tiles = shape.outputs / COLUMNS;
    let (have, need) = if rows <= COLUMN_ROWS {
        (tiles * bits16, 72 * CORES)
    } else {
        (
            tiles * THREADS * 32 * bits16 / 128,
            BYTES_PER_SECOND / 1_000_000 * 600 / 1000,
        )
    };
    let mut splits = 1;
    while splits < 8
        && have * splits < need
        && shape.inputs / (2 * splits) >= 512
        && (shape.inputs / 32).is_multiple_of(2 * splits)
    {
        splits *= 2;
    }
    splits
}

struct Matrix {
    shape: Shape,
    /// Whether the output is f32, as Splash has it for the head.
    wide: bool,
    planes: [View; 3],
    /// One arrival count per group of outputs. The kernel returns it to zero.
    counters: View,
}

pub struct Splash {
    library: Library,
    /// By whether the column kernel runs, whether it writes f32, and the format.
    pipelines: HashMap<(bool, bool, u32), Pipeline>,
    matrices: BTreeMap<String, Matrix>,
    partials: Buffer,
}

impl Splash {
    /// Reads `weights` in the order of the file.
    pub fn new(
        device: &Device,
        library: &str,
        weights: &Weights,
        tensors: &[&Tensor],
        head: &Tensor,
    ) -> io::Result<Self> {
        let library = device.compiled_library(library)?;
        let repack = library.pipeline("gguf_repack", THREADS)?;
        let wanted: Vec<_> = tensors
            .iter()
            .filter_map(|tensor| Some((*tensor, part(Shape::of(tensor))?)))
            .collect();
        let plane_bytes = |shape: Shape| {
            let (_, bytes) = planes(shape.format).expect("`part` leaves out the other formats");
            bytes.map(|bytes| shape.outputs * (shape.inputs / 256) * bytes)
        };
        let total = wanted
            .iter()
            .map(|&(_, shape)| {
                plane_bytes(shape)
                    .iter()
                    .sum::<usize>()
                    .next_multiple_of(PAGE)
            })
            .sum();
        let target = device.buffer(total)?;
        let counters = device.buffer(
            wanted
                .iter()
                .map(|(_, shape)| (shape.outputs / COLUMNS * 4).next_multiple_of(256))
                .sum(),
        )?;
        let (mut at, mut counter) = (0, 0);
        let (mut matrices, mut pipelines) = (BTreeMap::new(), HashMap::new());
        for (tensor, shape) in wanted {
            let (format, _) = planes(shape.format).expect("as above");
            let bytes = plane_bytes(shape);
            let own = target.view(at, bytes.iter().sum())?;
            let parameters = [
                shape.outputs,
                shape.inputs,
                format as usize,
                shape.bytes() / shape.outputs,
                bytes[0],
                bytes[0] + bytes[1],
            ]
            .map(|value| value as u32);
            let mut command = device.command()?;
            let source = weights.view(tensor)?;
            assert!(
                matches!(source.order(), None | Some(ByteOrder::File)),
                "The repack reads the order of the file"
            );
            command.dispatch(
                &repack,
                &[source, &own],
                &parameters,
                (shape.outputs * shape.inputs / 32).div_ceil(THREADS),
            );
            command.commit().wait()?;
            let meta = own.part(bytes[0] + bytes[1], bytes[2])?;
            // A format without a second plane binds the headers there, as Splash does.
            let second = if bytes[1] == 0 {
                meta.clone()
            } else {
                own.part(bytes[0], bytes[1])?
            };
            let length = shape.outputs / COLUMNS * 4;
            let wide = tensor.name == head.name;
            matrices.insert(
                tensor.name.clone(),
                Matrix {
                    shape,
                    wide,
                    planes: [own.part(0, bytes[0])?, second, meta],
                    counters: counters.view(counter, length)?,
                },
            );
            at += own.length().next_multiple_of(PAGE);
            counter += length.next_multiple_of(256);
            for column in [true, false] {
                if let std::collections::hash_map::Entry::Vacant(place) =
                    pipelines.entry((column, wide, format))
                {
                    let name = match (column, wide) {
                        (true, false) => "gguf_column_a",
                        (true, true) => "gguf_column_a_f32",
                        (false, false) => "gguf_matrix_a_m16",
                        (false, true) => "gguf_matrix_a_f32_m16",
                    };
                    place.insert(library.pipeline_with(name, &[format; 3], THREADS)?);
                }
            }
        }
        Ok(Self {
            library,
            pipelines,
            matrices,
            partials: device.buffer(PLACES * PARTIALS)?,
        })
    }

    /// How large the code of the matrix kernel is for a format (`Library::code_bytes`).
    pub fn code_bytes(&self, format: Format) -> io::Result<u64> {
        let (format, _) =
            planes(format).ok_or_else(|| io::Error::other("Splash has no such kernel"))?;
        self.library.code_bytes("gguf_matrix_a_m16", &[format; 3])
    }

    /// Its kernels for the many rows of a prompt, by format.
    pub fn prefill_kernels(&self) -> io::Result<HashMap<Format, Pipeline>> {
        [
            (Format::Q5_K, "q5k"),
            (Format::Q6_K, "q6k"),
            (Format::Q8_0, "q80"),
        ]
        .into_iter()
        .map(|(format, name)| {
            Ok((
                format,
                self.library
                    .pipeline(&format!("gguf_prefill_{name}_a"), PREFILL_THREADS)?,
            ))
        })
        .collect()
    }

    /// The prompt's product of `rows` rows of BF16, a multiple of 16, into BF16. The groups
    /// of rows follow `prefillWholeGroups` and `prefillWalk` (`KernelSelection.cpp:524`):
    /// whole ones of 48 rows and the last of 32, two of them side by side. On an M5 Pro of
    /// 16 cores none of these formats shares its stage (`prefillSharesStage`).
    pub fn prefill(
        &self,
        command: &mut Command,
        kernel: &Pipeline,
        tensor: &Tensor,
        input: &View,
        output: &View,
        rows: usize,
    ) {
        let Matrix {
            shape,
            planes: [codes, second, meta],
            ..
        } = &self.matrices[&tensor.name];
        let fragments = (rows.div_ceil(16)).max(2);
        let short = (3 - fragments % 3) % 3;
        let (tiles, most) = (shape.outputs / TILE_ROWS, (fragments - 2 * short) / 3);
        let whole = if tiles * (most + short) < 6 * CORES {
            0
        } else {
            most
        };
        let groups = whole + (rows.saturating_sub(whole * 48)).div_ceil(32);
        // Inputs, rows, stride, columns and first column of up to three segments, groups of
        // 48 rows, groups side by side, and inputs of a stored row (`Gguf.h:173`).
        let parameters = [
            shape.inputs,
            rows,
            shape.outputs,
            shape.outputs,
            0,
            0,
            0,
            0,
            0,
            whole,
            2.min(groups),
            shape.inputs,
        ]
        .map(|value| value as u32);
        // It binds the planes of the last segment for those that are not there.
        let views = [
            input, codes, second, meta, codes, second, meta, codes, second, meta, output, output,
        ];
        command.dispatch(kernel, &views, &parameters, tiles * groups);
    }

    /// `input` has 16 rows of BF16. The output is BF16, and f32 for the head.
    /// Products at one `place` share the memory of their partial sums, so when they
    /// run at once only their times mean something.
    pub fn encode(
        &self,
        command: &mut Command,
        tensor: &Tensor,
        input: &View,
        output: &View,
        place: usize,
        rows: usize,
    ) -> io::Result<()> {
        let Matrix {
            shape,
            wide,
            planes: [codes, second, meta],
            counters,
        } = &self.matrices[&tensor.name];
        let (format, _) = planes(shape.format).expect("`new` took the matrix");
        let (splits, column) = (splits(*shape, rows), rows <= COLUMN_ROWS);
        assert!(
            splits == 1 || splits * rows * shape.outputs * 4 <= PARTIALS,
            "The partial sums need more room"
        );
        // Rows, inputs, stride and first column of the output, format, parts and,
        // for the matrix kernel, no walk over groups of rows.
        let parameters = [
            rows,
            shape.inputs,
            shape.outputs,
            0,
            format as usize,
            splits,
            0,
        ]
        .map(|value| value as u32);
        let partials = self.partials.view(place * PARTIALS, PARTIALS)?;
        command.dispatch_grid(
            &self.pipelines[&(column, *wide, format)],
            &[input, codes, second, meta, output, &partials, counters],
            &parameters[..if column { 6 } else { 7 }],
            [shape.outputs / COLUMNS, splits],
        );
        Ok(())
    }
}
