//! The two halves of a mix against the formulas in f64.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{row_class, Choice, Shape};
use lwie_qwen4_metal::early_mix::Cut;
use lwie_qwen4_metal::stream_mix::{Half, Norm};

const DOWN: Shape = Shape { format: Format::Q8_0, inputs: 8192, outputs: 260 };
const UP: Shape = Shape { format: Format::Q6_K, inputs: 256, outputs: 8192 };

#[test]
fn every_mix_of_the_trunk_has_a_valid_choice() {
    for rows in 1..=16 {
        for (half, shape) in [
            (Half::Down, DOWN), (Half::Down, Shape { outputs: 256, ..DOWN }),
            (Half::Up, UP), (Half::Up, Shape { format: Format::Q8_0, ..UP }),
        ] {
            for norm in [Norm::Each, Norm::Once, Norm::Given, Norm::Before] {
                let class = row_class(rows);
                assert!(half.valid(half.choice(norm, class), norm, shape, class), "{half:?} {norm:?} {shape:?} {rows}");
                assert!(half.valid(half.in_registers(), norm, shape, class) && !half.in_registers().matrix);
            }
        }
    }
}

#[test]
fn every_first_half_has_a_valid_cut() {
    for rows in [1, 2, 4, 8, 16] {
        for outputs in [256, 260] {
            assert!(Cut::new(rows).valid(Shape { outputs, ..DOWN }, rows));
        }
    }
    let cut = Cut::new(1);
    assert!(!Cut { columns: 64, ..cut }.valid(DOWN, 1) && !Cut { choice: Choice::lanes(4, 2), ..cut }.valid(DOWN, 1));
    // A stream of a tile has fewer runs than parts.
    assert!(!Cut { columns: 128, choice: Choice::lanes(8, 16) }.valid(DOWN, 1));
}

#[test]
fn a_part_that_spans_two_streams_is_refused() {
    for parts in [1, 2] {
        assert!(!Half::Down.valid(Choice::lanes(4, parts), Norm::Each, DOWN, 1));
    }
    assert!(!Half::Up.valid(Half::Up.in_registers(), Norm::Each, DOWN, 1));
}

#[test]
fn a_group_shares_no_more_than_32_kib() {
    // The sums of the parts fill the memory, and the squares of the streams need more.
    let choice = Choice::units(32, 32);
    assert!(Half::Down.valid(choice, Norm::Once, DOWN, 8) && !Half::Down.valid(choice, Norm::Each, DOWN, 8));
    let choice = Choice::units(16, 4);
    assert!(Half::Up.valid(choice, Norm::Each, UP, 16) && !Half::Up.valid(choice, Norm::Once, UP, 16));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{DOWN, UP};
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::decode::{to_bf16, Format};
    use lwie_qwen4_metal::dense_product::{arrange::arrange, Choice, Rows, Shape};
    use lwie_qwen4_metal::early_mix::{Cut, EarlyMix};
    use lwie_qwen4_metal::metal::{Command, Device, View, HARDWARE};
    use lwie_qwen4_metal::signals::Signals;
    use lwie_qwen4_metal::stream_mix::{Half, MixWeights, Norm, Scratch, StreamMixes};

    /// What a gate may move when its product rounds. Rounding alone, computed in f64,
    /// moves a value of these rows by up to a third of what this allows.
    const GATE: f64 = 1.0 / 16.0;

    /// Values between -1 and 1.
    fn values(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 23) as f32 - 1.0
        }).collect()
    }

    /// Random blocks with scales near 2^-11, and what they decode to.
    fn matrix(shape: Shape) -> (Vec<u8>, Vec<f32>) {
        let mut state = 7_u64;
        let mut bytes: Vec<u8> = (0..shape.bytes()).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as u8
        }).collect();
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
        weights.chunks_exact(row.len()).map(|weights| weights.iter().zip(row).map(|(a, b)| f64::from(*a) * b).sum()).collect()
    }

    /// The mixed row, its bounds in the matrix units and the stream weights of one row of streams.
    fn expected(streams: &[f32], norm: &[f32], down: &[f32], up: &[f32]) -> [Vec<f32>; 3] {
        let normed: Vec<f64> = streams.as_chunks::<2048>().0.iter().zip(norm.as_chunks::<2048>().0).flat_map(|(stream, norm)| {
            let mean = stream.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / 2048.0;
            let scale = (mean + 1e-6).sqrt().recip();
            stream.iter().zip(norm).map(move |(x, n)| f64::from(*x) * scale * f64::from(*n))
        }).collect();
        let low = product(down, &normed);
        let weights = low[256..].iter().map(|x| (2.0 * sigmoid(x / 4.0)) as f32).collect();
        let low: Vec<_> = low[..256].iter().map(|x| x / 4.0 * sigmoid(x / 4.0)).collect();
        let gates = product(up, &low);
        let mixed = (0..2048)
            .map(|column| ((0..4).map(|s| normed[s * 2048 + column] * sigmoid(gates[s * 2048 + column])).sum::<f64>() / 4.0) as f32)
            .collect();
        // A gate is a sigmoid, so it may move by GATE however far the terms of its sum cancel.
        let bounds = (0..2048).map(|column| (0..4).map(|s| normed[s * 2048 + column].abs() * GATE).sum::<f64>() as f32 / 4.0).collect();
        [mixed, bounds, weights]
    }

    /// The choice of the module for four rows or more, which uses the matrix units.
    fn units(half: Half, norm: Norm, rows: usize) -> Choice {
        half.choice(norm, rows.max(4))
    }

    /// A first half: the mix, the streams and the rows.
    type Down<'a> = &'a dyn Fn(&mut Command, &MixWeights, &View, &Scratch, usize);

    fn run(kernels: &StreamMixes, norm: Norm, device: &Device, passes: &[usize], rounded: bool) -> Report {
        run_after(&|command, mix, streams, scratch, rows| {
            if norm == Norm::Given {
                kernels.encode_scales(command, streams, None, scratch, rows);
                command.barrier();
            }
            kernels.encode_down(command, mix, streams, scratch, rows);
        }, kernels, device, passes, rounded)
    }

    /// Compares passes of several sizes and reports the kernels in registers or
    /// in the matrix units.
    fn run_after(down_half: Down<'_>, kernels: &StreamMixes, device: &Device, passes: &[usize], rounded: bool) -> Report {
        let mut report = Report::default();
        for (down_shape, up_shape) in [(DOWN, UP), (Shape { outputs: 256, ..DOWN }, Shape { format: Format::Q8_0, ..UP })] {
            let ((down, down_weights), (up, up_weights)) = (matrix(down_shape), matrix(up_shape));
            let trained: Vec<f32> = values(3, 8192).iter().map(|x| 1.0 + x / 4.0).collect();
            // Every stream has its own size.
            let streams: Vec<f32> = values(5, 16 * 8192).iter().enumerate()
                .map(|(index, x)| x * [1.0, 7.0, 0.1, 40.0][index / 2048 % 4]).collect();
            let (mut mixed, mut bounds, mut weights) = (Vec::new(), Vec::new(), Vec::new());
            for row in streams.as_chunks::<8192>().0.iter().take(passes.iter().copied().max().unwrap()) {
                let [own, most, inject] = expected(row, &trained, &down_weights, &up_weights);
                mixed.extend(own);
                bounds.extend(most);
                weights.extend(inject);
            }
            let held = |bytes: &[u8]| device.buffer_of(bytes).unwrap().whole();
            let mix = MixWeights {
                norm: device.buffer_of(&trained).unwrap().whole(), down: held(&down), down_shape, up: held(&up), up_shape,
            };
            let stored = device.buffer_of(&streams).unwrap().whole();
            for &rows in passes {
                let (scratch, output) = (Scratch::new(device).unwrap(), device.buffer(16 * 2048 * 4).unwrap().whole());
                let mut command = device.command().unwrap();
                down_half(&mut command, &mix, &stored, &scratch, rows);
                command.barrier();
                kernels.encode_up(&mut command, &mix, &stored, &scratch, Rows { view: &output, stride: 2048 }, rows);
                command.commit().wait().unwrap();
                // SAFETY: the only command that uses the buffers has ended.
                let (found, inject): (Vec<f32>, Vec<f32>) = unsafe { (output.read(0, 16 * 2048), scratch.weights.read(0, 64)) };
                assert!(found[rows * 2048..].iter().all(|value| *value == 0.0), "{rows} rows write more");
                let written = if down_shape.outputs == 260 { rows * 4 } else { 0 };
                assert!(inject[written..].iter().all(|value| *value == 0.0), "{rows} rows write more weights");
                let (name, mixed, found) = (format!("mixed {} x{rows}", down_shape.outputs), &mixed[..rows * 2048], &found[..rows * 2048]);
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
        for norm in [Norm::Each, Norm::Once, Norm::Given] {
            let report = run(&StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| norm).unwrap(), norm, &device, &[1, 2, 3, 16], false);
            assert!(report.passed(), "{norm:?}\n{report}");
        }
        let report = run(&StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| Norm::Before).unwrap(), Norm::Before, &device, &[1], false);
        assert!(!report.passed(), "{report}");
    }

    #[test]
    fn rows_stored_in_bf16_are_the_rounded_rows() {
        let device = Device::open().unwrap();
        let [exact, stored] = [StreamMixes::new(&device).unwrap(), StreamMixes::into_bf16(&device).unwrap()];
        let ((down, _), (up, _)) = (matrix(DOWN), matrix(UP));
        let held = |values: &[f32]| device.buffer_of(values).unwrap().whole();
        let mix = MixWeights {
            norm: held(&values(3, 8192)), down: device.buffer_of(&down).unwrap().whole(), down_shape: DOWN,
            up: device.buffer_of(&up).unwrap().whole(), up_shape: UP,
        };
        let streams = held(&values(5, 16 * 8192));
        for rows in [1, 2, 3, 8, 16] {
            let run = |kernels: &StreamMixes| {
                let (scratch, output) = (Scratch::new(&device).unwrap(), device.buffer(rows * 2048 * 4).unwrap().whole());
                let mut command = device.command().unwrap();
                kernels.encode_down(&mut command, &mix, &streams, &scratch, rows);
                command.barrier();
                kernels.encode_up(&mut command, &mix, &streams, &scratch, Rows { view: &output, stride: 2048 }, rows);
                command.commit().wait().unwrap();
                output
            };
            // SAFETY: the commands have ended.
            let (exact, stored): (Vec<f32>, Vec<u16>) = unsafe { (run(&exact).read(0, rows * 2048), run(&stored).read(0, rows * 2048)) };
            assert!(exact.into_iter().map(to_bf16).eq(stored), "{rows} rows");
        }
    }

    #[test]
    fn the_scales_follow_the_added_output() {
        let device = Device::open().unwrap();
        let kernels = StreamMixes::new(&device).unwrap();
        let (streams, added, weights) = (values(5, 16 * 8192), values(11, 16 * 2048), values(13, 64));
        for rows in [1, 3, 16] {
            let (stored, scratch) = (device.buffer_of(&streams).unwrap().whole(), Scratch::new(&device).unwrap());
            // SAFETY: no command uses the weights yet.
            unsafe { scratch.weights.write(0, &weights) };
            let mut command = device.command().unwrap();
            kernels.encode_scales(&mut command, &stored, Some(&device.buffer_of(&added).unwrap().whole()), &scratch, rows);
            command.commit().wait().unwrap();
            // SAFETY: the only command that uses the buffers has ended.
            let (after, scales): (Vec<f32>, Vec<f32>) = unsafe { (stored.read(0, streams.len()), scratch.scales.read(0, 64)) };
            let mut expected = streams.clone();
            for (at, value) in expected.iter_mut().take(rows * 8192).enumerate() {
                *value = (f64::from(*value) + f64::from(added[at / 8192 * 2048 + at % 2048]) * f64::from(weights[at / 2048])) as f32;
            }
            let expected_scales: Vec<f32> = expected.as_chunks::<2048>().0.iter().take(rows * 4)
                .map(|stream| (stream.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / 2048.0 + 1e-6).sqrt().recip() as f32)
                .collect();
            let mut report = Report::default();
            report.compare("streams", 1e-6, &expected, &after);
            report.compare("scales", 1e-6, &expected_scales, &scales[..rows * 4]);
            assert!(report.passed() && scales[rows * 4..].iter().all(|scale| *scale == 0.0), "{rows} rows\n{report}");
        }
    }

    #[test]
    fn mixes_in_the_matrix_units_equal_the_scalar_ones() {
        let device = Device::open().unwrap();
        if device.name() != HARDWARE {
            return;
        }
        for norm in [Norm::Each, Norm::Once, Norm::Given] {
            let report = run(&StreamMixes::with(&device, units, |_| norm).unwrap(), norm, &device, &[1, 3, 8, 11, 16], true);
            assert!(report.passed(), "{norm:?}\n{report}");
        }
    }

    /// The streams are complete here, so no count has to come.
    #[test]
    fn an_early_mix_equals_the_scalar_one_for_every_cut() {
        let device = Device::open().unwrap();
        let signals = Signals::new(&device).unwrap();
        let kernels = StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| Norm::Each).unwrap();
        let mut cuts = vec![
            Cut { columns: 256, choice: Choice::lanes(4, 4) }, Cut { columns: 128, choice: Choice::lanes(4, 4) },
            Cut { columns: 512, choice: Choice::lanes(8, 16).ahead(1) }, Cut { columns: 256, choice: Choice::lanes(8, 8).spread() },
        ];
        if device.name() == HARDWARE {
            cuts.extend([
                Cut { columns: 256, choice: Choice::units(4, 4) }, Cut { columns: 512, choice: Choice::units(16, 16) },
                Cut { columns: 256, choice: Choice::units(8, 4) },
            ]);
        }
        for cut in cuts {
            let early = EarlyMix::with(&device, |_| cut).unwrap();
            let first = |command: &mut Command, mix: &MixWeights, streams: &View, scratch: &Scratch, rows| {
                early.encode(command, mix, streams, scratch, &signals, rows);
            };
            let report = run_after(&first, &kernels, &device, &[1, 3, 16], cut.choice.matrix);
            assert!(report.passed(), "{cut:?}\n{report}");
        }
        assert!(!signals.lost());
    }

    /// Nothing counts, so every group gives up.
    #[test]
    fn a_count_that_does_not_come_loses_the_pass() {
        let device = Device::open().unwrap();
        let signals = Signals::new(&device).unwrap();
        let kernels = StreamMixes::with(&device, |half, _, _| half.in_registers(), |_| Norm::Each).unwrap();
        let early = EarlyMix::new(&device).unwrap();
        signals.streams.expect(2048);
        run_after(&|command, mix, streams, scratch, rows| early.encode(command, mix, streams, scratch, &signals, rows), &kernels, &device, &[1], false);
        assert!(signals.lost());
        signals.reset();
        assert!(!signals.lost() && signals.streams.wanted() == 0);
    }
}
