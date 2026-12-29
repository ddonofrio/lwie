//! The arranged order of the dense matrices and the products that read it.

#[path = "fixtures/qwen4.rs"]
mod fixture;
#[path = "fixtures/matrix.rs"]
mod stored;

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{
    arrange::arrange, matrices, row_class, Choice, Decode, Operands, Shape,
};
use lwie_qwen4_metal::{gguf, qwen4};
use stored::{decode, matrix};

fn half(bytes: &[u8], at: usize) -> f32 {
    let mut value = [0.0];
    Format::F16.decode(&bytes[at..at + 2], &mut value).unwrap();
    value[0]
}

/// One weight, read from the arranged bytes as the kernel addresses them.
fn arranged_weight(shape: Shape, bytes: &[u8], output: usize, input: usize) -> f32 {
    let (codes, extra, header) = match shape.format {
        Format::F32 => (256, 0, 0),
        Format::BF16 => (128, 0, 0),
        Format::Q8_0 => (64, 0, 16),
        Format::Q5_K => (32, 8, 16),
        _ => (32, 16, 18),
    };
    let block = 4 * (codes + extra) + header;
    let (tile, lane, lanes) = (
        output / 32,
        output % 32,
        32.min(shape.outputs - output / 32 * 32),
    );
    let start = tile * 32 * (shape.inputs / 256) * block + input / 256 * lanes * block;
    let (run, i) = (input / 64 % 4, input % 64);
    let at = start + (run * lanes + lane) * codes;
    let more = start + lanes * 4 * codes + (run * lanes + lane) * extra;
    let own = start + lanes * 4 * (codes + extra) + lane * 16;
    let low = || bytes[at + i % 32] >> (i / 32 * 4) & 15;
    match shape.format {
        Format::F32 => f32::from_le_bytes(bytes[at + i * 4..][..4].try_into().unwrap()),
        Format::BF16 => f32::from_bits(
            u32::from(u16::from_le_bytes([
                bytes[at + i * 2],
                bytes[at + i * 2 + 1],
            ])) << 16,
        ),
        Format::Q8_0 => half(bytes, own + (run * 2 + i / 32) * 2) * f32::from(bytes[at + i] as i8),
        Format::Q5_K => {
            let code = low() | (bytes[more + i / 32 * 4 + i % 4] >> (i % 32 / 4) & 1) << 4;
            // The header keeps the bytes of the file, so the scalar decoder can read it.
            let mut stored = vec![0; 176];
            stored[..16].copy_from_slice(&bytes[own..own + 16]);
            let (group, l) = (run * 2 + i / 32, i % 32);
            stored[16 + l] = (code >> 4) << group;
            stored[48 + group / 2 * 32 + l] = (code & 15) << (group % 2 * 4);
            let mut values = [0.0; 256];
            Format::Q5_K.decode(&stored, &mut values).unwrap();
            values[group * 32 + l]
        }
        _ => {
            let code = low() | (bytes[more + i / 16 * 4 + i % 4] >> (i % 16 / 4 * 2) & 3) << 4;
            let multiplier = bytes[own + run * 4 + i / 16] as i8;
            half(bytes, start + lanes * (4 * (codes + extra) + 16) + lane * 2)
                * f32::from(multiplier)
                * f32::from(code as i8 - 32)
        }
    }
}

/// All that a winner of the mode `decode` of `dense_time` could switch on.
const OPERANDS: [Operands; 5] = [
    Operands {
        decode: Decode::Offset,
        blocks: false,
        direct: true,
        short: true,
    },
    Operands {
        decode: Decode::Unpacked,
        blocks: true,
        direct: true,
        short: false,
    },
    Operands {
        decode: Decode::Half,
        blocks: true,
        direct: false,
        short: false,
    },
    Operands {
        decode: Decode::Late,
        blocks: true,
        direct: true,
        short: true,
    },
    Operands {
        decode: Decode::LateHeld,
        blocks: false,
        direct: true,
        short: false,
    },
];

const FORMATS: [Format; 5] = [
    Format::F32,
    Format::BF16,
    Format::Q8_0,
    Format::Q5_K,
    Format::Q6_K,
];

#[test]
fn the_arranged_order_keeps_every_weight_and_the_size() {
    for format in FORMATS {
        // The last tile is short, as in the down matrix of a mix.
        let shape = Shape {
            format,
            inputs: 512,
            outputs: 36,
        };
        let stored = matrix(shape);
        let weights = decode(shape, &stored);
        for threads in [1, 3] {
            let mut arranged = stored.clone();
            arrange(format, shape.inputs, &mut arranged, threads).unwrap();
            for (index, weight) in weights.iter().enumerate() {
                let found = arranged_weight(shape, &arranged, index / 512, index % 512);
                assert_eq!(
                    found,
                    *weight,
                    "{format:?} output {} input {}",
                    index / 512,
                    index % 512
                );
            }
        }
    }
}

#[test]
fn only_whole_rows_of_a_known_format_are_arranged() {
    assert!(arrange(Format::Q8_0, 128, &mut [0; 136 * 4], 1).is_err());
    assert!(arrange(Format::Q8_0, 256, &mut [0; 271], 1).is_err());
    assert!(arrange(Format::Q8_0, 0, &mut [], 1).is_err());
    assert!(arrange(Format::Q4_K, 256, &mut [0; 144], 1).is_err());
}

#[test]
fn every_matrix_of_a_pass_has_a_valid_choice() {
    let files = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&files.first()).unwrap();
    let bound = qwen4::bind(&directory).unwrap();
    let matrices = matrices(&bound.trunk);
    // 8 matrices in every block, 3 more in a recurrent one and 6 in the others.
    assert_eq!(matrices.len(), 40 * 8 + 30 * 3 + 10 * 6 + 3);
    let bytes: u64 = matrices.iter().map(|tensor| tensor.bytes).sum();
    assert!((2_050_000_000..2_070_000_000).contains(&bytes), "{bytes}");
    for tensor in matrices {
        let shape = Shape::of(tensor);
        assert_eq!(shape.bytes() as u64, tensor.bytes);
        for rows in 1..=16 {
            let choice = Choice::new(shape, row_class(rows));
            assert!(
                choice.valid(shape)
                    && choice.fits(shape, row_class(rows))
                    && choice.in_registers().valid(shape),
                "{shape:?} {rows} {choice:?}"
            );
            let alike = Choice::alike(shape);
            let stored = Choice::over_bf16(shape, row_class(rows));
            assert!(
                stored.rounded
                    && stored.valid(shape)
                    && stored.fits(shape, row_class(rows))
                    && stored.in_registers().valid(shape),
                "{shape:?} {rows} {stored:?}"
            );
            assert!(
                rows <= 4 || choice.matrix && stored.matrix,
                "{shape:?} {rows}"
            );
            for operands in OPERANDS {
                for choice in [choice, stored] {
                    let with = choice.with(operands, shape, row_class(rows));
                    assert!(
                        with.valid(shape) && with.fits(shape, row_class(rows)),
                        "{shape:?} {rows} {with:?}"
                    );
                    assert!(choice.matrix || !with.matrix, "{shape:?} {rows} {with:?}");
                }
            }
            assert!(
                !alike.matrix && alike.valid(shape) && alike.fits(shape, row_class(rows)),
                "{shape:?} {rows} {alike:?}"
            );
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{decode, matrix, Decode, FORMATS};
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::decode::to_bf16;
    use lwie_qwen4_metal::dense_product::{
        arrange::arrange, row_class, Choice, DenseProducts, Kernel, Rows, Shape,
    };
    use lwie_qwen4_metal::metal::{ByteOrder, Device, View, HARDWARE};

    /// Values between -1 and 1.
    fn values(count: usize) -> Vec<f32> {
        let mut state = 99_u64;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Row by row, in f64.
    fn products(
        shape: Shape,
        weights: &[f32],
        input: &[f32],
        stride: usize,
        rows: usize,
    ) -> Vec<f64> {
        (0..rows)
            .flat_map(|row| {
                weights.chunks_exact(shape.inputs).map(move |weights| {
                    weights
                        .iter()
                        .zip(&input[row * stride..])
                        .map(|(a, b)| f64::from(*a) * f64::from(*b))
                        .sum()
                })
            })
            .collect()
    }

    struct Case {
        shape: Shape,
        arranged: Vec<u8>,
        weights: Vec<f32>,
    }

    fn cases() -> Vec<Case> {
        let mut shapes: Vec<_> = FORMATS
            .iter()
            .map(|&format| Shape {
                format,
                inputs: 2048,
                outputs: 64,
            })
            .collect();
        shapes.push(Shape {
            format: super::Format::Q8_0,
            inputs: 8192,
            outputs: 260,
        });
        shapes.push(Shape {
            format: super::Format::Q6_K,
            inputs: 256,
            outputs: 8192,
        });
        shapes
            .into_iter()
            .map(|shape| {
                let mut arranged = matrix(shape);
                let weights = decode(shape, &arranged);
                arrange(shape.format, shape.inputs, &mut arranged, 4).unwrap();
                Case {
                    shape,
                    arranged,
                    weights,
                }
            })
            .collect()
    }

    /// The outputs of `rows` rows, and what the scalar products give.
    fn run(
        device: &Device,
        kernel: &Kernel,
        choice: Choice,
        case: &Case,
        rows: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let shape = case.shape;
        let (stride, out) = (shape.inputs + 16, shape.outputs + 12);
        let input = values(16 * stride);
        let expected = products(shape, &case.weights, &input, stride, rows)
            .iter()
            .map(|value| *value as f32)
            .collect();
        let stored = if choice.rounded {
            let halves: Vec<u16> = input.iter().copied().map(to_bf16).collect();
            device.buffer_of(&halves)
        } else {
            device.buffer_of(&input)
        }
        .unwrap();
        let (matrix, output) = (
            device.buffer_of(&case.arranged).unwrap(),
            device.buffer(rows * out * 4).unwrap(),
        );
        let mut command = device.command().unwrap();
        kernel.encode(
            &mut command,
            shape,
            &matrix.whole(),
            Rows {
                view: &stored.whole(),
                stride,
            },
            Rows {
                view: &output.whole(),
                stride: out,
            },
            None,
            rows,
        );
        command.commit().wait().unwrap();
        // SAFETY: the only command that uses the output has ended.
        let found: Vec<f32> = unsafe { output.whole().read(0, rows * out) };
        assert!(found
            .chunks_exact(out)
            .all(|row| row[shape.outputs..].iter().all(|value| *value == 0.0)));
        (
            expected,
            found
                .chunks_exact(out)
                .flat_map(|row| &row[..shape.outputs])
                .copied()
                .collect(),
        )
    }

    #[test]
    fn products_in_registers_equal_the_scalar_ones() {
        let device = Device::open().unwrap();
        let mut report = Report::default();
        for case in cases() {
            for rows in [1, 2, 3, 16] {
                let best = Choice::new(case.shape, row_class(rows)).in_registers();
                let every_load = (0..=3).map(|ahead| Choice::lanes(8, 4).ahead(ahead));
                let mantissa = every_load.clone().map(|choice| Choice {
                    decode: Decode::Mantissa,
                    ..choice
                });
                for choice in every_load.chain(mantissa).chain([best]).filter(|choice| {
                    choice.valid(case.shape) && choice.fits(case.shape, row_class(rows))
                }) {
                    let kernel =
                        Kernel::new(&device, case.shape, choice, row_class(rows), false).unwrap();
                    let (expected, found) = run(&device, &kernel, choice, &case, rows);
                    let name = format!(
                        "{:?} {} {rows} {} {:?}",
                        case.shape.format, case.shape.inputs, choice.ahead, choice.decode
                    );
                    report.compare(name, 1e-5, &expected, &found);
                }
            }
        }
        assert!(report.passed(), "{report}");
    }

    #[test]
    fn products_in_the_matrix_units_equal_the_scalar_ones() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            eprintln!("Skipped: {} lacks the matrix units", device.name());
            return;
        }
        let mut report = Report::default();
        for case in cases() {
            for (rounded, direct) in [(false, false), (true, false), (true, true)] {
                for rows in [3, 8, 11, 16] {
                    let choice = Choice {
                        rounded,
                        direct,
                        ..Choice::units(4, 4)
                    };
                    let kernel =
                        Kernel::new(&device, case.shape, choice, row_class(rows), false).unwrap();
                    let (expected, found) = run(&device, &kernel, choice, &case, rows);
                    let name = format!(
                        "{:?} {} {rows} {rounded} {direct}",
                        case.shape.format, case.shape.inputs
                    );
                    report.compare_rounded(name, 5e-3, &expected, &found);
                }
            }
        }
        assert!(report.passed(), "{report}");
    }

    /// Each way to decode a weight gives the same weight but for its last bits, and
    /// Q8_0 not even those.
    #[test]
    fn every_way_to_decode_gives_the_same_products() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            return;
        }
        let mut report = Report::default();
        for case in cases() {
            let base = Choice {
                rounded: true,
                direct: true,
                ..Choice::units(4, 4).spread()
            };
            for rows in [3, 8, 16] {
                let output = |choice| {
                    let kernel =
                        Kernel::new(&device, case.shape, choice, row_class(rows), false).unwrap();
                    run(&device, &kernel, choice, &case, rows)
                };
                let same = output(base).1;
                for decode in [
                    Decode::Centred,
                    Decode::Offset,
                    Decode::Unpacked,
                    Decode::Half,
                    Decode::Late,
                    Decode::LateHeld,
                    Decode::Mantissa,
                    Decode::Subnormal,
                ] {
                    for (short, blocks, slim) in [
                        (false, false, false),
                        (true, false, false),
                        (false, true, false),
                        (false, false, true),
                        (true, false, true),
                    ] {
                        let parts = if blocks && case.shape.inputs == 256 {
                            1
                        } else {
                            base.parts
                        };
                        let choice = Choice {
                            decode,
                            short,
                            blocks,
                            slim,
                            parts,
                            spread: parts > 1,
                            ..base
                        };
                        if !choice.valid(case.shape) || !choice.fits(case.shape, row_class(rows)) {
                            continue;
                        }
                        let (expected, found) = output(choice);
                        let name = format!(
                            "{:?} {} {rows} {decode:?} {short} {blocks} {slim}",
                            case.shape.format, case.shape.inputs
                        );
                        report.compare_rounded(name, 5e-3, &expected, &found);
                        // Another order of the parts changes the sums.
                        let exact = decode == Decode::Centred
                            || case.shape.format == super::Format::Q8_0 && decode == Decode::Half;
                        assert!(
                            !exact || blocks || found == same,
                            "{:?} x{rows} {choice:?}",
                            case.shape
                        );
                    }
                }
            }
        }
        assert!(report.passed(), "{report}");
    }

    /// Without rounded weights, only the rows round.
    #[test]
    fn stored_codes_give_the_products_of_weights_that_do_not_round() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            return;
        }
        let mut report = Report::default();
        for case in cases()
            .into_iter()
            .filter(|case| case.shape.outputs.is_multiple_of(32))
        {
            for (rows, decode) in [1, 3, 8, 11]
                .into_iter()
                .flat_map(|rows| [(rows, Decode::Late), (rows, Decode::LateHeld)])
            {
                let class = row_class(rows);
                let late = Choice {
                    decode,
                    short: class <= 8,
                    ..Choice::units(4, 4).spread()
                };
                if !late.valid(case.shape) {
                    continue;
                }
                let output = |choice: Choice| {
                    let kernel = Kernel::new(&device, case.shape, choice, class, false).unwrap();
                    run(&device, &kernel, choice, &case, rows)
                };
                let (expected, found) = output(late);
                report.compare_rounded(
                    format!(
                        "{:?} {} {rows} {decode:?}",
                        case.shape.format, case.shape.inputs
                    ),
                    5e-3,
                    &expected,
                    &found,
                );
                for stored in [
                    late.rounded(),
                    Choice {
                        direct: true,
                        ..late.rounded()
                    },
                ] {
                    assert!(
                        output(stored).1 == found,
                        "{:?} x{rows} {stored:?}",
                        case.shape
                    );
                }
            }
        }
        assert!(report.passed(), "{report}");
        println!("{report}");
    }

    /// The matrix units round rows of f32 as `to_bf16` does.
    #[test]
    fn rows_stored_in_bf16_change_no_bit_in_the_matrix_units() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            return;
        }
        for case in cases() {
            for rows in [2, 4, 8, 11, 16] {
                let (class, new) = (row_class(rows), Choice::new(case.shape, row_class(rows)));
                let mut choices = vec![Choice::units(4, 4)];
                if new.matrix {
                    choices.push(new);
                }
                for choice in choices {
                    let output = |choice| {
                        let kernel =
                            Kernel::new(&device, case.shape, choice, class, false).unwrap();
                        run(&device, &kernel, choice, &case, rows)
                            .1
                            .into_iter()
                            .map(f32::to_bits)
                            .collect::<Vec<_>>()
                    };
                    let exact = output(choice);
                    for stored in [
                        choice.rounded(),
                        Choice {
                            direct: true,
                            ..choice.rounded()
                        },
                    ] {
                        assert!(
                            output(stored) == exact,
                            "{:?} x{rows} {stored:?}",
                            case.shape
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "in an order that it does not read")]
    fn a_kernel_refuses_a_matrix_marked_with_another_order() {
        let device = Device::open().unwrap();
        let case = &cases()[2];
        let kernel = Kernel::new(
            &device,
            case.shape,
            Choice::new(case.shape, 1).in_registers(),
            1,
            false,
        )
        .unwrap();
        let [input, output] = [case.shape.inputs, case.shape.outputs]
            .map(|values| device.buffer(values * 4).unwrap().whole());
        let encode = |matrix: &View| {
            kernel.encode(
                &mut device.command().unwrap(),
                case.shape,
                matrix,
                Rows {
                    view: &input,
                    stride: case.shape.inputs,
                },
                Rows {
                    view: &output,
                    stride: case.shape.outputs,
                },
                None,
                1,
            )
        };
        let matrix = device.buffer_of(&case.arranged).unwrap().whole();
        let marked = matrix.clone().in_file_order();
        marked.part(0, 16).unwrap().mark(ByteOrder::Tiles);
        assert_eq!(
            (matrix.order(), marked.order()),
            (None, Some(ByteOrder::Tiles))
        );
        encode(&matrix);
        encode(&marked);
        encode(&matrix.in_file_order());
    }

    #[test]
    fn a_product_adds_into_the_streams_of_its_rows() {
        let device = Device::open().unwrap();
        let case = &cases()[2];
        let (shape, rows) = (case.shape, 2);
        let kernels = DenseProducts::new(&device, &[(shape, true)]).unwrap();
        let (input, streams, weights) = (
            values(rows * shape.inputs),
            values(rows * 4 * shape.outputs),
            values(rows * 4),
        );
        let product = products(shape, &case.weights, &input, shape.inputs, rows);
        let expected: Vec<f32> = streams
            .iter()
            .enumerate()
            .map(|(index, before)| {
                let (stream, output) = (index / shape.outputs, index % shape.outputs);
                (f64::from(*before)
                    + product[stream / 4 * shape.outputs + output] * f64::from(weights[stream]))
                    as f32
            })
            .collect();
        let [matrix, input, streams, weights] = [
            device.buffer_of(&case.arranged),
            device.buffer_of(&input),
            device.buffer_of(&streams),
            device.buffer_of(&weights),
        ]
        .map(|buffer| buffer.unwrap().whole());
        let mut command = device.command().unwrap();
        kernels.encode_add(
            &mut command,
            shape,
            &matrix,
            Rows {
                view: &input,
                stride: shape.inputs,
            },
            &streams,
            &weights,
            rows,
        );
        command.commit().wait().unwrap();
        // SAFETY: the only command that uses the streams has ended.
        let found = unsafe { streams.read(0, expected.len()) };
        let mut report = Report::default();
        report.compare("streams", 1e-5, &expected, &found);
        assert!(report.passed(), "{report}");
    }
}
