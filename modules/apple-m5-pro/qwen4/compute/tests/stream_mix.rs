//! The two halves of a mix against the formulas in f64.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{row_class, Choice, Shape};
use lwie_qwen4_metal::stream_mix::{Half, Norm};

const DOWN: Shape = Shape {
    format: Format::Q8_0,
    inputs: 8192,
    outputs: 260,
};
const UP: Shape = Shape {
    format: Format::Q6_K,
    inputs: 256,
    outputs: 8192,
};

#[test]
fn every_mix_of_the_trunk_has_a_valid_choice() {
    for rows in 1..=16 {
        for (half, shape) in [
            (Half::Down, DOWN),
            (
                Half::Down,
                Shape {
                    outputs: 256,
                    ..DOWN
                },
            ),
            (Half::Up, UP),
            (
                Half::Up,
                Shape {
                    format: Format::Q8_0,
                    ..UP
                },
            ),
        ] {
            for norm in [Norm::Each, Norm::Once, Norm::Given, Norm::Before] {
                let class = row_class(rows);
                assert!(
                    half.valid(half.choice(norm, class), norm, shape, class),
                    "{half:?} {norm:?} {shape:?} {rows}"
                );
                assert!(
                    half.valid(half.in_registers(), norm, shape, class)
                        && !half.in_registers().matrix
                );
                assert!(half.can_split(half.choice(norm, class), norm, half.splits(norm, class)));
            }
        }
    }
}

#[test]
fn a_part_that_spans_two_streams_is_refused() {
    for parts in [1, 2] {
        assert!(!Half::Down.valid(Choice::lanes(4, parts), Norm::Each, DOWN, 1));
    }
    assert!(!Half::Up.valid(Half::Up.in_registers(), Norm::Each, DOWN, 1));
}

#[test]
fn only_the_first_half_with_late_scales_spreads_its_streams() {
    let choice = Choice::units(32, 32).spread();
    assert!([1, 2, 4]
        .iter()
        .all(|&splits| Half::Down.can_split(choice, Norm::Once, splits)));
    assert!(
        !Half::Down.can_split(choice, Norm::Once, 3)
            && !Half::Down.can_split(Choice::lanes(8, 64), Norm::Once, 4)
    );
    assert!(
        !Half::Down.can_split(choice, Norm::Before, 2)
            && !Half::Up.can_split(choice, Norm::Once, 2)
    );
}

#[test]
fn a_group_shares_no_more_than_32_kib() {
    // The sums of the parts fill the memory, and the squares of the streams need more.
    let choice = Choice::units(32, 32);
    assert!(
        Half::Down.valid(choice, Norm::Once, DOWN, 8)
            && !Half::Down.valid(choice, Norm::Each, DOWN, 8)
    );
    let choice = Choice::units(16, 4);
    assert!(
        Half::Up.valid(choice, Norm::Each, UP, 16) && !Half::Up.valid(choice, Norm::Once, UP, 16)
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{DOWN, UP};
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::decode::{to_bf16, Format};
    use lwie_qwen4_metal::dense_product::{arrange::arrange, Choice, Decode, Rows, Shape};
    use lwie_qwen4_metal::metal::{Device, HARDWARE};
    use lwie_qwen4_metal::stream_mix::{Half, MixWeights, Norm, Scratch, StreamMixes};

    /// What a gate may move when its product rounds. Rounding alone, computed in f64,
    /// moves a value of these rows by up to a third of what this allows.
    const GATE: f64 = 1.0 / 16.0;
    const NORMS: [Norm; 4] = [Norm::Each, Norm::Once, Norm::Given, Norm::Before];

    /// Values between -1 and 1.
    fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Random blocks with scales near 2^-11, and what they decode to.
    fn matrix(shape: Shape) -> (Vec<u8>, Vec<f32>) {
        let mut state = 7_u64;
        let mut bytes: Vec<u8> = (0..shape.bytes())
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as u8
            })
            .collect();
        for block in bytes.chunks_mut(shape.format.block_bytes()) {
            let scale = if shape.format == Format::Q6_K { 208 } else { 0 };
            block[scale + 1] = 0x10 | block[scale + 1] & 3;
        }
        let mut weights = vec![0.0; shape.inputs * shape.outputs];
        shape.format.decode(&bytes, &mut weights).unwrap();
        arrange(shape.format, shape.inputs, &mut bytes, 4).unwrap();
        (bytes, weights)
    }

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    fn product(weights: &[f32], row: &[f64]) -> Vec<f64> {
        weights
            .chunks_exact(row.len())
            .map(|weights| {
                weights
                    .iter()
                    .zip(row)
                    .map(|(a, b)| f64::from(*a) * b)
                    .sum()
            })
            .collect()
    }

    /// The mixed row, its bounds in the matrix units and the stream weights of one row of streams.
    fn expected(streams: &[f32], norm: &[f32], down: &[f32], up: &[f32]) -> [Vec<f32>; 3] {
        let normed: Vec<f64> = streams
            .as_chunks::<2048>()
            .0
            .iter()
            .zip(norm.as_chunks::<2048>().0)
            .flat_map(|(stream, norm)| {
                let mean = stream.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / 2048.0;
                let scale = (mean + 1e-6).sqrt().recip();
                stream
                    .iter()
                    .zip(norm)
                    .map(move |(x, n)| f64::from(*x) * scale * f64::from(*n))
            })
            .collect();
        let low = product(down, &normed);
        let weights = low[256..]
            .iter()
            .map(|x| (2.0 * sigmoid(x / 4.0)) as f32)
            .collect();
        let low: Vec<_> = low[..256]
            .iter()
            .map(|x| x / 4.0 * sigmoid(x / 4.0))
            .collect();
        let gates = product(up, &low);
        let mixed = (0..2048)
            .map(|column| {
                ((0..4)
                    .map(|s| normed[s * 2048 + column] * sigmoid(gates[s * 2048 + column]))
                    .sum::<f64>()
                    / 4.0) as f32
            })
            .collect();
        // A gate is a sigmoid, so it may move by GATE however far the terms of its sum cancel.
        let bounds = (0..2048)
            .map(|column| {
                (0..4)
                    .map(|s| normed[s * 2048 + column].abs() * GATE)
                    .sum::<f64>() as f32
                    / 4.0
            })
            .collect();
        [mixed, bounds, weights]
    }

    /// The choice of the module for four rows or more, which uses the matrix units.
    fn units(half: Half, norm: Norm, rows: usize) -> Choice {
        half.choice(norm, rows.max(4))
    }

    /// Compares passes of several sizes and reports the kernels in registers or
    /// in the matrix units. If not `normed`, the halves read the streams as they are.
    fn run(
        kernels: &StreamMixes,
        normed: bool,
        device: &Device,
        passes: &[usize],
        rounded: bool,
    ) -> Report {
        let mut report = Report::default();
        for (down_shape, up_shape) in [
            (DOWN, UP),
            (
                Shape {
                    outputs: 256,
                    ..DOWN
                },
                Shape {
                    format: Format::Q8_0,
                    ..UP
                },
            ),
        ] {
            let ((down, down_weights), (up, up_weights)) = (matrix(down_shape), matrix(up_shape));
            let trained: Vec<f32> = values(3, 8192).iter().map(|x| 1.0 + x / 4.0).collect();
            // Every stream has its own size.
            let streams: Vec<f32> = values(5, 16 * 8192)
                .iter()
                .enumerate()
                .map(|(index, x)| x * [1.0, 7.0, 0.1, 40.0][index / 2048 % 4])
                .collect();
            let (mut mixed, mut bounds, mut weights) = (Vec::new(), Vec::new(), Vec::new());
            for row in streams
                .as_chunks::<8192>()
                .0
                .iter()
                .take(passes.iter().copied().max().unwrap())
            {
                let [own, most, inject] = expected(row, &trained, &down_weights, &up_weights);
                mixed.extend(own);
                bounds.extend(most);
                weights.extend(inject);
            }
            let held = |bytes: &[u8]| device.buffer_of(bytes).unwrap().whole();
            let mix = MixWeights {
                norm: device.buffer_of(&trained).unwrap().whole(),
                down: held(&down),
                down_shape,
                up: held(&up),
                up_shape,
            };
            let stored = device.buffer_of(&streams).unwrap().whole();
            for &rows in passes {
                let (scratch, output) = (
                    Scratch::new(device).unwrap(),
                    device.buffer(16 * 2048 * 4).unwrap().whole(),
                );
                let mut command = device.command().unwrap();
                if normed {
                    kernels.encode_down(&mut command, &mix, &stored, None, &scratch, rows);
                    command.barrier();
                    kernels.encode_up(
                        &mut command,
                        &mix,
                        &stored,
                        &scratch,
                        Rows {
                            view: &output,
                            stride: 2048,
                        },
                        rows,
                    );
                } else {
                    kernels.kernel(Half::Down, down_shape, rows).encode_down(
                        &mut command,
                        &mix,
                        &stored,
                        &scratch,
                        rows,
                    );
                    command.barrier();
                    kernels.kernel(Half::Up, up_shape, rows).encode_up(
                        &mut command,
                        &mix,
                        &stored,
                        &scratch,
                        Rows {
                            view: &output,
                            stride: 2048,
                        },
                        rows,
                    );
                }
                command.commit().wait().unwrap();
                // SAFETY: the only command that uses the buffers has ended.
                let (found, inject): (Vec<f32>, Vec<f32>) =
                    unsafe { (output.read(0, 16 * 2048), scratch.weights.read(0, 64)) };
                assert!(
                    found[rows * 2048..].iter().all(|value| *value == 0.0),
                    "{rows} rows write more"
                );
                let written = if down_shape.outputs == 260 {
                    rows * 4
                } else {
                    0
                };
                assert!(
                    inject[written..].iter().all(|value| *value == 0.0),
                    "{rows} rows write more weights"
                );
                let (name, mixed, found) = (
                    format!("mixed {} x{rows}", down_shape.outputs),
                    &mixed[..rows * 2048],
                    &found[..rows * 2048],
                );
                let (weights, inject) = (&weights[..written], &inject[..written]);
                if rounded {
                    report.compare_bounded(name, 5e-3, mixed, found, &bounds[..rows * 2048]);
                } else {
                    report.compare(name, 1e-5, mixed, found);
                }
                if written > 0 && rounded {
                    report.compare_rounded(format!("weights x{rows}"), 5e-3, weights, inject);
                } else if written > 0 {
                    report.compare(format!("weights x{rows}"), 1e-5, weights, inject);
                }
            }
        }
        report
    }

    #[test]
    fn mixes_in_registers_equal_the_scalar_ones_and_kernels_without_the_norm_do_not() {
        let device = Device::open().unwrap();
        for norm in NORMS {
            let report = run(
                &StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| norm).unwrap(),
                true,
                &device,
                &[1, 2, 3, 16],
                false,
            );
            assert!(report.passed(), "{norm:?}\n{report}");
        }
        let report = run(
            &StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| Norm::Before)
                .unwrap(),
            false,
            &device,
            &[1],
            false,
        );
        assert!(!report.passed(), "{report}");
    }

    #[test]
    fn rows_stored_in_bf16_are_the_rounded_rows() {
        let device = Device::open().unwrap();
        let [exact, stored] = [
            StreamMixes::new(&device).unwrap(),
            StreamMixes::into_bf16(&device).unwrap(),
        ];
        let ((down, _), (up, _)) = (matrix(DOWN), matrix(UP));
        let held = |values: &[f32]| device.buffer_of(values).unwrap().whole();
        let mix = MixWeights {
            norm: held(&values(3, 8192)),
            down: device.buffer_of(&down).unwrap().whole(),
            down_shape: DOWN,
            up: device.buffer_of(&up).unwrap().whole(),
            up_shape: UP,
        };
        let streams = held(&values(5, 16 * 8192));
        for rows in [1, 2, 3, 8, 16] {
            let run = |kernels: &StreamMixes| {
                let (scratch, output) = (
                    Scratch::new(&device).unwrap(),
                    device.buffer(rows * 2048 * 4).unwrap().whole(),
                );
                let mut command = device.command().unwrap();
                kernels.encode_down(&mut command, &mix, &streams, None, &scratch, rows);
                command.barrier();
                kernels.encode_up(
                    &mut command,
                    &mix,
                    &streams,
                    &scratch,
                    Rows {
                        view: &output,
                        stride: 2048,
                    },
                    rows,
                );
                command.commit().wait().unwrap();
                output
            };
            // SAFETY: the commands have ended.
            let (exact, stored): (Vec<f32>, Vec<u16>) = unsafe {
                (
                    run(&exact).read(0, rows * 2048),
                    run(&stored).read(0, rows * 2048),
                )
            };
            assert!(exact.into_iter().map(to_bf16).eq(stored), "{rows} rows");
        }
    }

    #[test]
    fn the_norm_follows_the_added_output() {
        let device = Device::open().unwrap();
        let (streams, added, weights, trained) = (
            values(5, 16 * 8192),
            values(11, 16 * 2048),
            values(13, 64),
            values(3, 8192),
        );
        let whole = |values: &[f32]| device.buffer_of(values).unwrap().whole();
        let mix = MixWeights {
            norm: whole(&trained),
            down: device.buffer_of(&matrix(DOWN).0).unwrap().whole(),
            down_shape: DOWN,
            up: device.buffer_of(&matrix(UP).0).unwrap().whole(),
            up_shape: UP,
        };
        for norm in [Norm::Given, Norm::Before] {
            let kernels =
                StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| norm).unwrap();
            for rows in [1, 3, 16] {
                let (stored, scratch) = (whole(&streams), Scratch::new(&device).unwrap());
                // SAFETY: no command uses the weights yet.
                unsafe { scratch.weights.write(0, &weights) };
                let mut command = device.command().unwrap();
                assert!(kernels.adds(rows));
                kernels.encode_down(
                    &mut command,
                    &mix,
                    &stored,
                    Some(&whole(&added)),
                    &scratch,
                    rows,
                );
                command.commit().wait().unwrap();
                let mut expected = streams.clone();
                for (at, value) in expected.iter_mut().take(rows * 8192).enumerate() {
                    *value = (f64::from(*value)
                        + f64::from(added[at / 8192 * 2048 + at % 2048])
                            * f64::from(weights[at / 2048])) as f32;
                }
                let scales: Vec<f64> = expected
                    .as_chunks::<2048>()
                    .0
                    .iter()
                    .take(rows * 4)
                    .map(|stream| {
                        (stream.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / 2048.0 + 1e-6)
                            .sqrt()
                            .recip()
                    })
                    .collect();
                let (view, left): (_, Vec<f32>) = if norm == Norm::Given {
                    (
                        &scratch.scales,
                        scales.iter().map(|scale| *scale as f32).collect(),
                    )
                } else {
                    let normed = |at: usize| {
                        (f64::from(expected[at])
                            * scales[at / 2048]
                            * f64::from(trained[at % 8192])) as f32
                    };
                    (&scratch.normed, (0..rows * 8192).map(normed).collect())
                };
                // SAFETY: the only command that uses the buffers has ended.
                let (after, found): (Vec<f32>, Vec<f32>) = unsafe {
                    (
                        stored.read(0, streams.len()),
                        view.read(0, 16 * left.len() / rows),
                    )
                };
                let mut report = Report::default();
                report.compare("streams", 1e-6, &expected, &after);
                report.compare("norm", 1e-6, &left, &found[..left.len()]);
                assert!(
                    report.passed() && found[left.len()..].iter().all(|value| *value == 0.0),
                    "{norm:?} {rows} rows\n{report}"
                );
            }
        }
    }

    #[test]
    fn mixes_in_the_matrix_units_equal_the_scalar_ones() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            return;
        }
        for norm in NORMS {
            let report = run(
                &StreamMixes::with(&device, units, |_| norm).unwrap(),
                true,
                &device,
                &[1, 3, 8, 11, 16],
                true,
            );
            assert!(report.passed(), "{norm:?}\n{report}");
            let slim = |decode| {
                move |half: Half, norm, rows: usize| {
                    let split = if half == Half::Down { 8 } else { 2 };
                    Choice {
                        decode,
                        ..half.slim(8, split, norm, rows)
                    }
                }
            };
            for decode in [Decode::Mantissa, Decode::Subnormal] {
                let report = run(
                    &StreamMixes::with(&device, slim(decode), |_| norm).unwrap(),
                    true,
                    &device,
                    &[1, 3, 8, 11, 16],
                    true,
                );
                assert!(
                    report.passed(),
                    "{norm:?} in short code, {decode:?}\n{report}"
                );
            }
        }
    }
}
