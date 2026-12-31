//! Device measurement: shapes of the prompt's FP16 product, over made values and
//! without a model.
use super::*;
use crate::native_encoder::{trial_dispatch, trial_pipeline};

/// Products of one command, so that its start and end weigh little.
const REPEATS: usize = 8;

/// One set of the settings of `product_kernels_check.metal`.
#[derive(Clone, Copy, Default)]
struct Setting { outputs: usize, positions: usize, groups: usize, inputs_first: bool, panel_x: bool, panel_w: bool, cut: usize, added: bool }

struct Arm { name: String, setting: Setting, pipeline: OwnedMetal, times: Vec<f64> }

fn settings() -> Vec<Setting> {
    let tile = |outputs, positions, groups| Setting { outputs, positions, groups, ..Default::default() };
    let usual = tile(64, 64, 2);
    vec![usual, Setting { added: true, ..usual },
        tile(64, 64, 1), tile(64, 64, 4), tile(32, 64, 1), tile(64, 32, 1), tile(64, 32, 2), tile(64, 32, 4),
        tile(128, 32, 4), tile(128, 64, 2), tile(128, 64, 4), tile(64, 128, 2), tile(64, 128, 4), tile(128, 128, 4),
        Setting { inputs_first: true, ..usual }, Setting { inputs_first: true, ..tile(128, 64, 4) },
        Setting { cut: 512, ..usual }, Setting { cut: 1024, ..usual }, Setting { cut: 2048, ..usual }, Setting { cut: 4096, ..usual },
        Setting { panel_x: true, ..usual }, Setting { panel_w: true, ..usual }, Setting { panel_x: true, panel_w: true, ..usual },
        Setting { panel_x: true, inputs_first: true, ..usual }, Setting { panel_x: true, added: true, ..usual }]
}

/// Put the 64 values of each column of 64 neighbouring rows side by side.
fn panels(rows: &[u16], columns: usize) -> Vec<u16> {
    let mut out = vec![0; rows.len()];
    for (from, to) in rows.chunks_exact(64 * columns).zip(out.chunks_exact_mut(64 * columns)) {
        for (row, values) in from.chunks_exact(columns).enumerate() {
            for (column, &value) in values.iter().enumerate() { to[column * 64 + row] = value; }
        }
    }
    out
}

/// GPU milliseconds of one product for each setting and size, and the outputs whose bits
/// differ from the served kernel's. The first arm is that kernel's shape. The first
/// visit compares and the second warms up. `LWIE_PRODUCT_SIZES`, a list of outputs by
/// inputs by positions, and `LWIE_PRODUCT_VISITS` replace the defaults.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn product_kernels_measure() {
    let text = |name, or: &str| std::env::var(name).unwrap_or_else(|_| or.into());
    let visits: usize = text("LWIE_PRODUCT_VISITS", "9").parse().unwrap();
    let sizes = text("LWIE_PRODUCT_SIZES", "4096x12288x2048,4096x4096x2048,12288x4096x2048,4096x12288x1792,4096x4096x1792");
    let device = object(unsafe { lwie_metal_device() }, "No Metal device").unwrap();
    let queue = object(unsafe { lwie_metal_queue(device.0) }, "No queue").unwrap();
    let build = |source: &str, name: &str, threads: usize| unsafe { trial_pipeline(device.0, source, name, threads as u32) };
    let served = build(include_str!("prefill_half.metal"), "lwie_prefill_half_tile64", 64).unwrap();
    let mut arms = Vec::new();
    for s in settings() {
        let flag = usize::from;
        let name = format!("tile={}x{} simd_groups={} inputs_first={} panel_x={} panel_w={} cut={} added={}", s.outputs, s.positions,
            s.groups, flag(s.inputs_first), flag(s.panel_x), flag(s.panel_w), s.cut, flag(s.added));
        let source = format!("#define OUTPUTS {}\n#define POSITIONS {}\n#define GROUPS {}\n#define INPUTS_FIRST {}\n#define PANEL_X {}\n\
            #define PANEL_W {}\n#define CUT {}\n#define ADDED {}\n{}", s.outputs, s.positions, s.groups, flag(s.inputs_first),
            flag(s.panel_x), flag(s.panel_w), s.cut, flag(s.added), include_str!("product_kernels_check.metal"));
        match build(&source, "lwie_product_trial", s.groups * 32) {
            Ok(pipeline) => arms.push(Arm { name, setting: s, pipeline, times: Vec::new() }),
            Err(error) => println!("PRODUCT {name} not built: {error}"),
        }
    }
    for size in sizes.split(',') {
        let parts: Vec<usize> = size.split('x').map(|n| n.parse().unwrap()).collect();
        let &[outputs, inputs, positions] = &parts[..] else { panic!("{size}: write outputs by inputs by positions") };
        assert!([outputs, positions].iter().all(|n| n % 128 == 0) && inputs % 4096 == 0, "{size}");
        // Weights and inputs by rows, then both by panels, and the output.
        let lengths = [outputs * inputs * 2, positions * inputs * 2, outputs * inputs * 2, positions * inputs * 2, positions * outputs * 4];
        let mut buffers: Vec<OwnedMetal> = lengths.iter().map(|&n| object(
            unsafe { lwie_metal_shared_buffer(device.0, n) }, "No buffer").unwrap()).collect();
        let handles: Vec<_> = buffers.iter().map(|b| b.0).collect();
        let mut seed = 7_u32;
        for buffer in 0..2 {
            // FP16 values of a sixteenth to an eighth, with either sign.
            let values: Vec<u16> = (0..lengths[buffer] / 2).map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                0x2c00 | (seed >> 16) as u16 & 0x83ff
            }).collect();
            for (buffer, values) in [(buffer, &values), (buffer + 2, &panels(&values, inputs))] {
                let bytes = buffer_bytes(&mut buffers, Slice { buffer, byte_offset: 0 }, lengths[buffer]).unwrap();
                for (to, value) in bytes.chunks_exact_mut(2).zip(values) { to.copy_from_slice(&value.to_le_bytes()); }
            }
        }
        let words = |words: &[usize]| -> Vec<u8> { words.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect() };
        let run = |arm: Option<&Arm>, repeats: usize| {
            let command = Pending::begin(&queue).unwrap();
            for _ in 0..repeats {
                let (pipeline, tile, threads, bindings, shape) = match arm {
                    None => (&served, 64 * 64, 64, [handles[0], handles[1], handles[4]],
                        words(&[outputs, inputs / 32, inputs, outputs, positions / 32])),
                    Some(Arm { setting: s, pipeline, .. }) => (pipeline, s.outputs * s.positions, s.groups * 32,
                        [handles[2 * usize::from(s.panel_w)], handles[1 + 2 * usize::from(s.panel_x)], handles[4]],
                        words(&[outputs, inputs, positions])),
                };
                unsafe { trial_dispatch(command.encoder.0, pipeline.0, (outputs * positions / tile) as u32, threads as u32,
                    &bindings, &shape) }.unwrap();
            }
            command.finish_timed().unwrap() * 1e3 / repeats as f64
        };
        // An added product starts from zeros here, so it leaves the plain results.
        let mut output = |arm: Option<&Arm>| -> Vec<f32> {
            let at = Slice { buffer: 4, byte_offset: 0 };
            buffer_bytes(&mut buffers, at, lengths[4]).unwrap().fill(0);
            run(arm, 1);
            buffer_bytes(&mut buffers, at, lengths[4]).unwrap().chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()
        };
        let want = output(None);
        assert!(want.iter().all(|x| x.is_finite()) && want.iter().any(|&x| x != 0.0), "{size}");
        for arm in &arms {
            let got = output(Some(arm));
            let differs = want.iter().zip(&got).filter(|(a, b)| a != b).count();
            let most = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("PRODUCT_BITS size={size} {} differs={differs} most={most:e}", arm.name);
        }
        let mut usual = Vec::new();
        for visit in 0..=visits {
            let mut order: Vec<usize> = (0..=arms.len()).collect();
            if visit % 2 == 1 { order.reverse(); }
            for i in order {
                let ms = run(i.checked_sub(1).map(|i| &arms[i]), REPEATS);
                if visit > 0 { i.checked_sub(1).map_or(&mut usual, |i| &mut arms[i].times).push(ms); }
            }
        }
        let report = |name: &str, times: &mut Vec<f64>| {
            times.sort_by(f64::total_cmp);
            println!("PRODUCT size={size} {name} median_ms={:.3} min_ms={:.3} max_ms={:.3}",
                times[times.len() / 2], times[0], times[times.len() - 1]);
            times.clear();
        };
        report("served", &mut usual);
        for arm in &mut arms { report(&arm.name, &mut arm.times); }
    }
}
