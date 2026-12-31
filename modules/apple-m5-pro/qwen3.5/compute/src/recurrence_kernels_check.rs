//! Device measurement: shapes of the recurrence's kernel that keep its bits, over made
//! values and without a model.
use super::*;
use crate::native_encoder::{trial_pipeline, trial_dispatch};

const ROWS: usize = 4096;
const STEPS: usize = 2048;
/// Layers of the model that take the recurrence.
const LAYERS: usize = 24;

struct Arm { name: String, pipeline: OwnedMetal, groups: u32, threads: u32, packed: bool, times: Vec<f64> }

/// Values in -1..1 that repeat from one run to the next.
fn made(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 8) as f32 / 8_388_608.0 - 1.0
}

/// GPU milliseconds of the 24 recurrences of a block of 2,048 positions, for each shape,
/// with the bits of the state and the output against the served kernel. The first visit
/// warms up. `LWIE_RECURRENCE_VISITS` replaces the default of 9.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn recurrence_kernels_measure() {
    let visits: usize = std::env::var("LWIE_RECURRENCE_VISITS").map_or(9, |v| v.parse().unwrap());
    let device = object(unsafe { lwie_metal_device() }, "No Metal device").unwrap();
    let queue = object(unsafe { lwie_metal_queue(device.0) }, "No queue").unwrap();
    // q, k and v; the same with q and k packed; gates; state; output.
    let lengths = [STEPS * 8192, STEPS * 8192, STEPS * 64, ROWS * 128, STEPS * ROWS];
    let mut buffers: Vec<OwnedMetal> = lengths.iter().map(|&n| object(
        unsafe { lwie_metal_shared_buffer(device.0, n * 4) }, "No buffer").unwrap()).collect();
    let handles: Vec<_> = buffers.iter().map(|b| b.0).collect();
    let mut values = |buffer: usize| {
        let bytes = buffer_bytes(&mut buffers, Slice { buffer, byte_offset: 0 }, lengths[buffer] * 4).unwrap();
        // SAFETY: a Metal buffer is aligned to a page, holds plain floats and outlives the test's use.
        unsafe { slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<f32>(), lengths[buffer]) }
    };
    let (qkv, packed, gates, state, out) = (values(0), values(1), values(2), values(3), values(4));
    let mut seed = 7;
    for (row, packed) in qkv.chunks_exact_mut(8192).zip(packed.chunks_exact_mut(8192)) {
        // Keys and queries of about unit length, as the model normalizes them.
        for (i, x) in row.iter_mut().enumerate() { *x = made(&mut seed) * if i < 4096 { 0.15 } else { 1.0 }; }
        packed.copy_from_slice(row);
        for part in (0..4096).step_by(128) {
            for i in 0..128 { packed[part + i % 32 * 4 + i / 32] = row[part + i]; }
        }
    }
    for pair in gates.chunks_exact_mut(2) {
        pair[0] = 0.98 + 0.015 * made(&mut seed);
        pair[1] = 0.5 + 0.4 * made(&mut seed);
    }
    let served = include_str!("prefill_half_delta_four.metal");
    let served = format!("#include <metal_stdlib>\nusing namespace metal;\n{served}");
    let mut arms = vec![Arm { name: "served".into(), groups: 256, threads: 128, packed: false, times: Vec::new(),
        pipeline: unsafe { trial_pipeline(device.0, &served, "lwie_prefill_half_delta_four", 128) }.unwrap() }];
    for packed in [false, true] {
        for rows in [4, 8, 16] {
            for groups in [1, 2, 4, 8, 16] {
                let name = format!("rows={rows} simd_groups={groups} packed={packed}");
                let source = format!("#define ROWS {rows}\n#define GROUPS {groups}\n#define PACKED {}\n{}",
                    u32::from(packed), include_str!("recurrence_kernels_check.metal"));
                match unsafe { trial_pipeline(device.0, &source, "lwie_recurrence_trial", groups * 32) } {
                    Ok(pipeline) => arms.push(Arm { name, pipeline, groups: ROWS as u32 / rows / groups, threads: groups * 32,
                        packed, times: Vec::new() }),
                    Err(error) => println!("RECURRENCE {name} not built: {error}"),
                }
            }
        }
    }
    let initial: Vec<f32> = (0..ROWS * 128).map(|_| made(&mut seed) * 0.1).collect();
    let mut expected: Option<(Vec<f32>, Vec<f32>)> = None;
    let same = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    for visit in 0..=visits {
        let mut order: Vec<usize> = (0..arms.len()).collect();
        if visit % 2 == 1 { order.reverse(); }
        for arm in order {
            let arm = &mut arms[arm];
            state.copy_from_slice(&initial);
            out.fill(0.0);
            let command = Pending::begin(&queue).unwrap();
            let bindings = [handles[usize::from(arm.packed)], handles[2], handles[3], handles[4]];
            for _ in 0..LAYERS {
                unsafe { trial_dispatch(command.encoder.0, arm.pipeline.0, arm.groups, arm.threads, &bindings,
                    &(STEPS as u32).to_le_bytes()) }.unwrap();
            }
            let ms = command.finish_timed().unwrap() * 1e3;
            if visit > 0 { arm.times.push(ms); continue; }
            // The first visit starts with the served kernel.
            assert!(state.iter().chain(out.iter()).all(|x| x.is_finite()), "{}", arm.name);
            let (want_state, want_out) = expected.get_or_insert_with(|| (state.to_vec(), out.to_vec()));
            println!("RECURRENCE_BITS {} state_differs={} output_differs={}", arm.name, same(want_state, state), same(want_out, out));
        }
    }
    for arm in &mut arms {
        arm.times.sort_by(f64::total_cmp);
        println!("RECURRENCE {} median_ms={:.2} min_ms={:.2} max_ms={:.2}", arm.name,
            arm.times[arm.times.len() / 2], arm.times[0], arm.times[arm.times.len() - 1]);
    }
}

/// GPU milliseconds of eight products and eight recurrence steps of a block of 2,048
/// positions: each alone, one after the other, in pairs that may overlap in one concurrent
/// encoder, and on two queues. Rows of output of the product are 12,288, as of the feed-forward
/// one, and 3,072, which takes about as long as a step. Each arm runs its visits in a row, and
/// prints its wall-clock seconds, so that a power sampler beside it can tell them apart.
/// `LWIE_OVERLAP_VISITS` replaces the default of 20.
#[test]
#[ignore = "measures the GPU; requires exclusive machine access"]
fn product_and_recurrence_overlap_measure() {
    extern "C" {
        fn lwie_metal_buffer_barrier(encoder: *const c_void);
        fn lwie_hybrid_commit(command: *const c_void);
        fn lwie_hybrid_wait(command: *const c_void) -> i32;
        fn lwie_metal_gpu_interval(command: *const c_void, start: *mut f64, end: *mut f64);
    }
    const PAIRS: usize = 8;
    const WIDTH: usize = 4096;
    let visits: usize = std::env::var("LWIE_OVERLAP_VISITS").map_or(20, |v| v.parse().unwrap());
    let device = object(unsafe { lwie_metal_device() }, "No Metal device").unwrap();
    let queues = [(); 2].map(|_| object(unsafe { lwie_metal_queue(device.0) }, "No queue").unwrap());
    // Weights and input of the product in FP16, its output; q, k and v, gates, state, output.
    let lengths = [12_288 * WIDTH * 2, STEPS * WIDTH * 2, STEPS * 12_288 * 4,
        STEPS * 8192 * 4, STEPS * 64 * 4, ROWS * 128 * 4, STEPS * ROWS * 4];
    let mut buffers: Vec<OwnedMetal> = lengths.iter().map(|&n| object(
        unsafe { lwie_metal_shared_buffer(device.0, n) }, "No buffer").unwrap()).collect();
    let mut seed = 7;
    for (buffer, &len) in lengths.iter().enumerate() {
        let bytes = buffer_bytes(&mut buffers, Slice { buffer, byte_offset: 0 }, len).unwrap();
        match buffer {
            // FP16 values of a sixteenth to an eighth, with either sign.
            0 | 1 => for x in bytes.chunks_exact_mut(2) {
                made(&mut seed);
                x.copy_from_slice(&(0x2c00 | (seed >> 16) as u16 & 0x83ff).to_le_bytes());
            },
            3 => for x in bytes.chunks_exact_mut(4) { x.copy_from_slice(&(made(&mut seed) * 0.15).to_le_bytes()); },
            4 => for x in bytes.chunks_exact_mut(8) {
                x[..4].copy_from_slice(&(0.98 + 0.015 * made(&mut seed)).to_le_bytes());
                x[4..].copy_from_slice(&(0.5 + 0.4 * made(&mut seed)).to_le_bytes());
            },
            _ => bytes.fill(0),
        }
    }
    let handles: Vec<_> = buffers.iter().map(|b| b.0).collect();
    let product = unsafe { trial_pipeline(device.0, include_str!("prefill_half.metal"), "lwie_prefill_half_tile64", 64) }.unwrap();
    let step = unsafe { trial_pipeline(device.0, include_str!("prefill_packed_delta.metal"), "lwie_prefill_packed_delta", 128) }.unwrap();
    for rows in [12_288_usize, 3_072] {
        let shape: Vec<u8> = [rows, WIDTH / 32, WIDTH, rows, STEPS / 32].iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
        let multiply = |command: &Pending| unsafe {
            trial_dispatch(command.encoder.0, product.0, (rows / 64 * (STEPS / 64)) as u32, 64, &handles[..3], &shape)
        }.unwrap();
        let recur = |command: &Pending| unsafe {
            trial_dispatch(command.encoder.0, step.0, (ROWS / 32) as u32, 128, &handles[3..], &(STEPS as u32).to_le_bytes())
        }.unwrap();
        let mut medians = std::collections::BTreeMap::new();
        for round in 0..2 {
            let mut arms = ["product", "recurrence", "serial", "concurrent", "two_queues"];
            if round == 1 { arms.reverse(); }
            for arm in arms {
                let clock = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
                let began = clock();
                let mut times = Vec::new();
                for _ in 0..=visits {
                    let mut commands = vec![Pending::begin_as(&queues[0], arm == "concurrent").unwrap()];
                    if arm == "two_queues" { commands.push(Pending::begin(&queues[1]).unwrap()); }
                    for _ in 0..PAIRS {
                        if arm != "recurrence" { multiply(&commands[0]); }
                        if arm != "product" { recur(commands.last().unwrap()); }
                        // Later pairs wait for both dispatches of this one.
                        if arm == "concurrent" { unsafe { lwie_metal_buffer_barrier(commands[0].encoder.0) }; }
                    }
                    for command in &mut commands { command.end(); }
                    for command in &commands { unsafe { lwie_hybrid_commit(command.buffer.0) }; }
                    let (mut first, mut last) = (f64::MAX, 0.0_f64);
                    for command in &commands {
                        assert_eq!(unsafe { lwie_hybrid_wait(command.buffer.0) }, 0);
                        let (mut start, mut end) = (0.0, 0.0);
                        unsafe { lwie_metal_gpu_interval(command.buffer.0, &mut start, &mut end) };
                        (first, last) = (first.min(start), last.max(end));
                    }
                    times.push((last - first) * 1e3);
                }
                times.remove(0);
                times.sort_by(f64::total_cmp);
                println!("OVERLAP rows={rows} round={round} arm={arm} median_ms={:.2} min_ms={:.2} max_ms={:.2} from={began:.3} to={:.3}",
                    times[times.len() / 2], times[0], times[times.len() - 1], clock());
                medians.entry(arm).or_insert_with(Vec::new).push(times[times.len() / 2]);
            }
        }
        let mean = |arm: &str| medians[arm].iter().sum::<f64>() / 2.0;
        let (sum, most) = (mean("product") + mean("recurrence"), mean("product").max(mean("recurrence")));
        for arm in ["serial", "concurrent", "two_queues"] {
            println!("OVERLAP rows={rows} arm={arm} mean_ms={:.2} sum_ms={sum:.2} longest_ms={most:.2} saved_of_possible={:.2}",
                mean(arm), (sum - mean(arm)) / (sum - most));
        }
    }
}
