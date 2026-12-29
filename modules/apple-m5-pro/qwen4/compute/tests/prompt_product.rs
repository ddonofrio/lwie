//! The products of a prompt chunk against scalar ones, in every form.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/matrix.rs"]
mod stored;

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::decode::{to_bf16, Format};
use lwie_qwen4_metal::dense_product::{arrange::arrange, Decode, Shape};
use lwie_qwen4_metal::metal::{Device, HARDWARE};
use lwie_qwen4_metal::prompt::product::{Form, Held, Operand, Products, Staged, Stored, ROOM_ROWS};
use stored::{decode, matrix};

const BASE: Staged = Staged::new(48);

/// Forms that differ only in how the work is divided, so in no bit.
const ALIKE: [Staged; 9] = [
    BASE,
    Staged {
        height: 16,
        simds: 1,
        ..BASE
    },
    Staged {
        height: 32,
        walk: 0,
        ..BASE
    },
    Staged {
        height: 64,
        simds: 4,
        walk: 1,
        ..BASE
    },
    Staged { batch: 32, ..BASE },
    Staged {
        gather: true,
        ..BASE
    },
    Staged {
        batch: 32,
        gather: true,
        ..BASE
    },
    Staged {
        height: 32,
        simds: 1,
        batch: 32,
        walk: 3,
        ..BASE
    },
    Staged {
        height: 64,
        simds: 4,
        batch: 32,
        gather: true,
        ..BASE
    },
];
/// Forms that can round in another way.
const OTHER: [Staged; 6] = [
    Staged { step: 64, ..BASE },
    Staged {
        step: 64,
        gather: true,
        ..BASE
    },
    Staged {
        decode: Decode::Mantissa,
        ..BASE
    },
    Staged {
        decode: Decode::Subnormal,
        ..BASE
    },
    Staged {
        batch: 32,
        decode: Decode::Subnormal,
        ..BASE
    },
    Staged {
        batch: 32,
        decode: Decode::Mantissa,
        ..BASE
    },
];

const HOLD: Held = Held::new(2);
/// Forms with the bits of `Sets`.
const HELD: [Held; 9] = [
    HOLD,
    Held {
        sets: 1,
        simds: 2,
        ..HOLD
    },
    Held {
        sets: 3,
        inputs: 64,
        ..HOLD
    },
    Held {
        sets: 4,
        simds: 4,
        walk: 0,
        ..HOLD
    },
    Held {
        direct: true,
        ..HOLD
    },
    Held { once: true, ..HOLD },
    Held {
        sets: 3,
        simds: 2,
        inputs: 64,
        once: true,
        ..HOLD
    },
    Held {
        sets: 3,
        inputs: 64,
        direct: true,
        walk: 1,
        ..HOLD
    },
    Held {
        sets: 4,
        simds: 2,
        inputs: 64,
        ..HOLD
    },
];

struct Case {
    shape: Shape,
    arranged: bool,
    bytes: Vec<u8>,
    /// The outputs of the first rows.
    expected: Vec<f32>,
    input: Vec<u16>,
}

const ROWS: [usize; 4] = [1, 48, 100, 130];
const MOST: usize = 130;

fn case(format: Format, arranged: bool, inputs: usize, outputs: usize) -> Case {
    let shape = Shape {
        format,
        inputs,
        outputs,
    };
    let mut bytes = matrix(shape);
    let weights = decode(shape, &bytes);
    if arranged {
        arrange(format, inputs, &mut bytes, 4).unwrap();
    }
    let mut state = 99_u64;
    let input: Vec<u16> = (0..MOST * inputs)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            to_bf16((state >> 40) as f32 / (1 << 23) as f32 - 1.0)
        })
        .collect();
    let expected = input
        .chunks_exact(inputs)
        .flat_map(|row| {
            weights.chunks_exact(inputs).map(move |weights| {
                weights
                    .iter()
                    .zip(row)
                    .map(|(weight, value)| {
                        f64::from(*weight) * f64::from(f32::from_bits(u32::from(*value) << 16))
                    })
                    .sum::<f64>() as f32
            })
        })
        .collect();
    Case {
        shape,
        arranged,
        bytes,
        expected,
        input,
    }
}

fn cases() -> Vec<Case> {
    vec![
        // Outputs of whole tiles, with one tile more than a threadgroup of two or four.
        case(Format::Q5_K, true, 512, 160),
        case(Format::Q6_K, true, 256, 160),
        case(Format::Q8_0, true, 512, 128),
        case(Format::Q8_0, false, 512, 96),
        case(Format::BF16, false, 256, 64),
        // The last tile is short, as in the down matrix of a mix.
        case(Format::Q8_0, true, 256, 260),
        case(Format::BF16, true, 256, 264),
        case(Format::F32, true, 256, 40),
    ]
}

fn run(device: &Device, form: Form, case: &Case, rows: usize, stored: Stored) -> Vec<f32> {
    let Case {
        shape, arranged, ..
    } = *case;
    let mut input = case.input[..rows * shape.inputs].to_vec();
    // The values past the last row must not matter.
    input.resize(rows.next_multiple_of(ROOM_ROWS) * shape.inputs, 0x7fc0);
    let products = Products::new(device, form, [(shape, arranged, stored)]).unwrap();
    let matrix = device.buffer_of(&case.bytes).unwrap().whole();
    let input = device.buffer_of(&input).unwrap().whole();
    let output = device
        .buffer((rows + 1) * shape.outputs * 4)
        .unwrap()
        .whole();
    let mut command = device.command().unwrap();
    products.encode(
        &mut command,
        Operand {
            shape,
            view: &matrix,
            arranged,
        },
        &input,
        &output,
        stored,
        rows,
    );
    command.commit().wait().unwrap();
    // SAFETY: the only command that uses the output has ended.
    let mut found: Vec<f32> = unsafe {
        match stored {
            Stored::Bfloat => output
                .read::<u16>(0, (rows + 1) * shape.outputs)
                .into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect(),
            _ => output.read(0, (rows + 1) * shape.outputs),
        }
    };
    assert!(
        found
            .split_off(rows * shape.outputs)
            .iter()
            .all(|value| *value == 0.0),
        "{} wrote past the rows",
        form.name()
    );
    found
}

#[test]
fn every_form_equals_the_scalar_products() {
    let device = Device::open().unwrap();
    if device.name() != HARDWARE {
        println!("{} has no matrix units", device.name());
        return;
    }
    let mut report = Report::default();
    for case in cases() {
        for rows in ROWS {
            let expected = &case.expected[..rows * case.shape.outputs];
            let mut check = |form: Form| {
                let found = run(&device, form, &case, rows, Stored::Float);
                let name = format!(
                    "{:?} {} to {}, {rows} rows, {}",
                    case.shape.format,
                    case.shape.inputs,
                    case.shape.outputs,
                    form.name()
                );
                report.compare_rounded(&name, 5e-3, expected, &found);
                found.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            let sets = check(Form::Sets(4));
            for own in HELD {
                assert!(
                    check(Form::Held(own)) == sets,
                    "{:?} {rows} {own:?}",
                    case.shape
                );
            }
            check(Form::Held(Held {
                decode: Decode::Subnormal,
                ..HOLD
            }));
            check(Form::Held(Held {
                decode: Decode::Mantissa,
                inputs: 64,
                ..HOLD
            }));
            // Parts add in another order.
            check(Form::Staged(Staged {
                parts: 2,
                simds: 1,
                batch: 32,
                gather: true,
                ..BASE
            }));
            check(Form::Staged(Staged {
                parts: 4,
                height: 64,
                simds: 1,
                batch: 32,
                gather: true,
                ..BASE
            }));
            let first = check(Form::Staged(ALIKE[0]));
            for own in &ALIKE[1..] {
                assert!(
                    check(Form::Staged(*own)) == first,
                    "{:?} {rows} {own:?}",
                    case.shape
                );
            }
            for own in OTHER {
                check(Form::Staged(own));
            }
            for gather in [false, true] {
                let found = run(
                    &device,
                    Form::Staged(Staged { gather, ..BASE }),
                    &case,
                    rows,
                    Stored::Bfloat,
                );
                let rounded = first.iter().map(|bits| to_bf16(f32::from_bits(*bits)));
                assert!(
                    found
                        .iter()
                        .map(|value| (value.to_bits() >> 16) as u16)
                        .eq(rounded),
                    "{:?} {rows} {gather}",
                    case.shape
                );
            }
        }
    }
    println!("{report}");
    assert!(report.passed(), "{report}");
}

/// Also on a device without the matrix units.
#[test]
fn every_source_compiles() {
    let device = Device::open().unwrap();
    let forms = [1, 2, 4, 8]
        .map(Form::Sets)
        .into_iter()
        .chain(ALIKE.into_iter().chain(OTHER).map(Form::Staged))
        .chain(HELD.map(Form::Held));
    let peaks = [1, 2].map(|peak| Form::Staged(Staged { peak, ..BASE }));
    for form in forms.chain(peaks) {
        assert_eq!(form.problem(), None);
        for (format, arranged) in [
            (Format::BF16, true),
            (Format::BF16, false),
            (Format::Q8_0, true),
            (Format::Q8_0, false),
            (Format::Q5_K, true),
            (Format::Q6_K, true),
        ] {
            for result in [Stored::Float, Stored::Half, Stored::Bfloat] {
                let (source, macros) = form.source(format, arranged, 2, result as i64);
                device.library(&source, &macros).unwrap();
            }
        }
    }
}

#[test]
fn a_form_without_a_kernel_is_refused() {
    let device = Device::open().unwrap();
    let shape = Shape {
        format: Format::Q8_0,
        inputs: 256,
        outputs: 64,
    };
    for form in [
        Form::Sets(3),
        Form::Held(Held { sets: 5, ..HOLD }),
        Form::Staged(Staged { height: 24, ..BASE }),
        Form::Staged(Staged { parts: 4, ..BASE }),
        Form::Staged(Staged {
            batch: 32,
            step: 64,
            ..BASE
        }),
        Form::Staged(Staged {
            decode: Decode::Late,
            ..BASE
        }),
    ] {
        assert!(form.problem().is_some());
        assert!(Products::new(&device, form, [(shape, true, Stored::Float)]).is_err());
    }
}

#[test]
fn parts_with_unequal_batches_are_refused() {
    let device = Device::open().unwrap();
    // Three batches of 32 inputs.
    let shape = Shape {
        format: Format::Q8_0,
        inputs: 96,
        outputs: 64,
    };
    for parts in [2, 4] {
        let form = Form::Staged(Staged {
            parts,
            simds: 1,
            batch: 32,
            gather: true,
            ..BASE
        });
        assert_eq!(form.problem(), None);
        assert!(form.problem_with(shape).is_some());
        assert!(Products::new(&device, form, [(shape, true, Stored::Float)]).is_err());
    }
}
