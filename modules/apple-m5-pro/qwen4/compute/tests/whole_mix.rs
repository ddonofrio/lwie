//! A mix in one dispatch against the same halves in dispatches of their own.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::dense_product::{Choice, Shape};
use lwie_qwen4_metal::whole_mix::Form;

const DOWN: Shape = Shape { format: Format::Q8_0, inputs: 8192, outputs: 260 };
const UP: Shape = Shape { format: Format::Q6_K, inputs: 256, outputs: 8192 };

const LANES: Form = Form { down: Choice::lanes(4, 32).spread(), up: Choice::lanes(4, 1), scales: true, preload: true };
const UNITS: Form = Form { down: Choice::units(8, 8).spread(), up: Choice::units(8, 2), scales: true, preload: true };

#[test]
fn every_pass_has_a_valid_form() {
    for rows in [1, 2, 4, 8, 16] {
        for scales in [true, false] {
            for (down, up) in [(DOWN, UP), (Shape { outputs: 256, ..DOWN }, Shape { format: Format::Q8_0, ..UP })] {
                assert!(Form::new(scales, rows).valid(down, up, rows), "{scales} {rows}");
            }
        }
    }
}

#[test]
fn both_halves_need_groups_of_one_size() {
    assert!(LANES.valid(DOWN, UP, 1) && UNITS.valid(DOWN, UP, 16));
    assert!(!Form { up: Choice::lanes(8, 1), ..LANES }.valid(DOWN, UP, 1));
    // The sums of 16 rows fill the memory, and the marks need more.
    let wide = Form { down: Choice::units(16, 16), up: Choice::units(16, 4), ..UNITS };
    assert!(wide.valid(DOWN, UP, 8) && !wide.valid(DOWN, UP, 16));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{Form, DOWN, LANES, UNITS, UP};
    use lwie_qwen4_metal::check::Report;
    use lwie_qwen4_metal::decode::Format;
    use lwie_qwen4_metal::dense_product::{arrange::arrange, Shape};
    use lwie_qwen4_metal::metal::{Device, View, HARDWARE};
    use lwie_qwen4_metal::stream_mix::{MixWeights, Norm, Scratch, StreamMixes};
    use lwie_qwen4_metal::whole_mix::WholeMix;

    /// Mixes in one command, each after the output of the one before. More than one
    /// shows that the marks go back to zero.
    const MIXES: usize = 6;

    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        *state >> 40
    }

    /// Values between -1 and 1.
    fn values(mut seed: u64, count: usize) -> Vec<f32> {
        (0..count).map(|_| next(&mut seed) as f32 / (1 << 23) as f32 - 1.0).collect()
    }

    /// Random blocks with scales near 2^-11.
    fn matrix(shape: Shape) -> Vec<u8> {
        let mut state = 7_u64;
        let mut bytes: Vec<u8> = (0..shape.bytes()).map(|_| next(&mut state) as u8).collect();
        for block in bytes.chunks_mut(shape.format.block_bytes()) {
            let scale = if shape.format == Format::Q6_K { 208 } else { 0 };
            block[scale + 1] = 0x10 | block[scale + 1] & 3;
        }
        arrange(shape.format, shape.inputs, &mut bytes, 4).unwrap();
        bytes
    }

    struct Found {
        mixed: Vec<f32>,
        streams: Vec<f32>,
        weights: Vec<f32>,
    }

    /// Runs `MIXES` mixes. `encode` gets the streams, the mixed row and the output to add.
    fn run(device: &Device, rows: usize, mix: &MixWeights, adds: bool, mut encode: impl FnMut(&mut lwie_qwen4_metal::metal::Command, &MixWeights, [&View; 2], Option<&View>, &Scratch)) -> Found {
        let whole = |values: &[f32]| device.buffer_of(values).unwrap().whole();
        let (streams, branch, mixed) = (whole(&values(5, 16 * 8192)), whole(&values(11, 16 * 2048)), whole(&vec![0.0; 16 * 2048]));
        let scratch = Scratch::new(device).unwrap();
        let mut command = device.command().unwrap();
        for index in 0..MIXES {
            if index > 0 {
                command.barrier();
            }
            encode(&mut command, mix, [&streams, &mixed], (adds && index > 0).then_some(&branch), &scratch);
        }
        command.commit().wait().unwrap();
        assert!(rows <= 16);
        // SAFETY: the only command that uses the buffers has ended.
        unsafe { Found { mixed: mixed.read(0, 16 * 2048), streams: streams.read(0, 16 * 8192), weights: scratch.weights.read(0, 64) } }
    }

    fn compare(form: Form, passes: &[usize]) {
        let device = Device::open().unwrap();
        // The size of a pass, and that of the kernel's rounding.
        let limit = if form.down.matrix { 1e-4 } else { 1e-5 };
        for (down_shape, up_shape) in [(DOWN, UP), (Shape { outputs: 256, ..DOWN }, Shape { format: Format::Q8_0, ..UP })] {
            let held = |bytes: &[u8]| device.buffer_of(bytes).unwrap().whole();
            let norm: Vec<f32> = values(3, 8192).iter().map(|x| 1.0 + x / 4.0).collect();
            let mix = MixWeights {
                norm: device.buffer_of(&norm).unwrap().whole(), down: held(&matrix(down_shape)), down_shape, up: held(&matrix(up_shape)), up_shape,
            };
            for &rows in passes {
                for (scales, preload) in [(true, true), (true, false), (false, true)] {
                    let form = Form { scales, preload, ..form };
                    if !form.valid(down_shape, up_shape, rows) {
                        continue;
                    }
                    let (one, halves) = (
                        WholeMix::new(&device, form, down_shape, up_shape, rows).unwrap(),
                        StreamMixes::with(&device, |half, _, _| if half == lwie_qwen4_metal::stream_mix::Half::Down { form.down } else { form.up }, |_| form.norm()).unwrap(),
                    );
                    let found = run(&device, rows, &mix, scales, |command, mix, views, added, scratch| one.encode(command, mix, views, added, scratch, rows));
                    let expected = run(&device, rows, &mix, scales, |command, mix, [streams, mixed], added, scratch| {
                        if form.norm() == Norm::Given {
                            halves.encode_scales(command, streams, added, scratch, rows);
                            command.barrier();
                        }
                        halves.encode_down(command, mix, streams, scratch, rows);
                        command.barrier();
                        halves.encode_up(command, mix, streams, scratch, mixed, rows);
                    });
                    let mut report = Report::default();
                    report.compare("mixed", limit, &expected.mixed, &found.mixed);
                    report.compare("streams", limit, &expected.streams, &found.streams);
                    report.compare("weights", limit, &expected.weights, &found.weights);
                    assert!(report.passed(), "{form:?}, {rows} rows\n{report}");
                    assert!(found.mixed[..rows * 2048].iter().any(|value| *value != 0.0) && found.mixed[rows * 2048..].iter().all(|value| *value == 0.0));
                }
            }
        }
    }

    #[test]
    fn one_dispatch_in_registers_equals_the_halves() {
        compare(LANES, &[1, 2]);
    }

    #[test]
    fn one_dispatch_in_the_matrix_units_equals_the_halves() {
        if Device::open().unwrap().name() == HARDWARE {
            compare(UNITS, &[1, 3, 8, 16]);
        }
    }
}
