//! Runs the device layer and its kernels on any Mac with Apple silicon that has
//! a Metal device, the machines of the CI included.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use lwie_qwen4_metal::check::Report;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::embedding::{Embedding, ROW_BYTES};
use lwie_qwen4_metal::metal::{footprint, memory_use, now, Device, Library};

const Q5_K: &[u8] = include_bytes!("fixtures/decode/q5_k.blocks.bin");

const ADD: &str = "
#include <metal_stdlib>
kernel void add(device const uint *input [[buffer(0)]], device uint *output [[buffer(1)]],
                constant uint &more [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    output[i] = input[i] + more + MACRO;
}";

#[test]
fn dispatches_and_commands_run_in_order() {
    let device = Device::open().unwrap();
    let add = device
        .library(ADD, &[("MACRO", 1000)])
        .unwrap()
        .pipeline("add", 32)
        .unwrap();
    let numbers: Vec<u32> = (0..128).collect();
    let (first, second) = (
        device.buffer_of(&numbers).unwrap(),
        device.buffer(4 * 128 + 256).unwrap(),
    );
    let shifted = second.view(256, 4 * 128).unwrap();
    let mut command = device.command().unwrap();
    command.dispatch(&add, &[&first.whole(), &shifted], &[1_u32], 4);
    command.barrier();
    command.dispatch(&add, &[&shifted, &first.whole()], &[2_u32], 4);
    let earlier = command.commit();
    let mut command = device.command().unwrap();
    command.dispatch(&add, &[&first.whole(), &shifted], &[3_u32], 4);
    let times = command.commit().wait().unwrap();
    assert!(times.end >= times.start);
    // SAFETY: the last command has ended, and with it the earlier one.
    let found: Vec<u32> = unsafe { shifted.read(0, 128) };
    assert_eq!(
        found,
        numbers
            .iter()
            .map(|number| number + 3006)
            .collect::<Vec<_>>()
    );
    earlier.wait().unwrap();
    // A command that is dropped leaves nothing behind.
    drop(device.command().unwrap());
}

#[test]
fn the_host_reads_the_clock_of_the_commands() {
    let device = Device::open().unwrap();
    let add = device
        .library(ADD, &[("MACRO", 1)])
        .unwrap()
        .pipeline("add", 32)
        .unwrap();
    let numbers = device.buffer_of(&[0_u32; 128]).unwrap().whole();
    let before = now();
    let mut command = device.command().unwrap();
    command.dispatch(&add, &[&numbers, &numbers], &[1_u32], 4);
    let times = command.commit().wait().unwrap();
    let after = now();
    assert!(
        before <= times.start && times.start <= times.end && times.end <= after,
        "{before} {times:?} {after}"
    );
}

#[test]
fn memory_goes_back_when_its_last_view_drops() {
    let device = Device::open().unwrap();
    assert!(!device.name().is_empty());
    // The other tests of this file share the device, and hold and drop small buffers meanwhile.
    const OTHERS: u64 = 16 << 20;
    let before = device.allocated();
    let view = device.buffer(64 << 20).unwrap().view(5, 10).unwrap();
    assert!(device.allocated() >= before + (64 << 20) - OTHERS);
    assert!(footprint().unwrap() > 0);
    assert!(memory_use().unwrap().free > 0);
    drop(view);
    assert!(device.allocated() < before + OTHERS);
}

/// With the residency set on the queue and without it, and on a device that has
/// none, as the virtual one of the CI.
#[test]
fn a_kernel_finds_buffers_by_their_addresses() {
    const COPY: &str = "
        #include <metal_stdlib>
        struct Place { device const uint *values; };
        kernel void copy(device const Place *places [[buffer(0)]], device uint *output [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
            output[i] = places[i % 2].values[i];
        }";
    let device = Device::open().unwrap();
    let copy = device
        .library(COPY, &[])
        .unwrap()
        .pipeline("copy", 32)
        .unwrap();
    let output = device.buffer(4 * 32).unwrap().whole();
    let first = device.buffer_of(&(0..64).collect::<Vec<u32>>()).unwrap();
    // The second buffer changes from one command to the next, and the old one goes away.
    for (start, attached) in [
        (100, true),
        (200, true),
        (300, false),
        (400, false),
        (500, true),
    ] {
        assert!(!device.attach(attached) || attached);
        let second = device
            .buffer_of(&(start..start + 32).collect::<Vec<u32>>())
            .unwrap();
        // The view starts inside its buffer.
        let views = [first.view(16, 128).unwrap(), second.whole()];
        let places = device
            .buffer_of(&views.each_ref().map(|view| view.address().unwrap()))
            .unwrap();
        let mut command = device.command().unwrap();
        command.dispatch::<u32>(&copy, &[&places.whole(), &output], &[], 1);
        let times = command.commit().wait().unwrap();
        assert!(times.start <= times.end);
        // SAFETY: the command has ended.
        let found: Vec<u32> = unsafe { output.read(0, 32) };
        assert_eq!(
            found,
            (0..32)
                .map(|i| if i % 2 == 0 { i + 4 } else { start + i })
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn views_stay_inside_their_buffer() {
    let device = Device::open().unwrap();
    assert!(device.buffer(0).is_err());
    let buffer = device.buffer(64).unwrap();
    for (offset, length) in [(0, 65), (64, 1), (60, 5), (0, 0), (usize::MAX, 2)] {
        assert!(buffer.view(offset, length).is_err());
    }
    let view = buffer.view(16, 32).unwrap();
    assert!(view.part(16, 17).is_err());
    // SAFETY: no command uses the buffer.
    unsafe {
        view.write(1, &[7_u32, 8]);
        assert_eq!(buffer.whole().read::<u32>(4, 4), [0, 7, 8, 0]);
    }
}

#[test]
fn a_kernel_that_does_not_build_says_why() {
    let device = Device::open().unwrap();
    let error = device
        .library("kernel void broken() { missing(); }", &[])
        .unwrap_err()
        .to_string();
    assert!(error.contains("missing"), "{error}");
    let library = device.library(ADD, &[("MACRO", 0)]).unwrap();
    assert!(library
        .pipeline("subtract", 32)
        .unwrap_err()
        .to_string()
        .contains("subtract"));
    assert!(library.pipeline("add", 1 << 20).is_err());
}

#[test]
fn the_embedding_equals_the_scalar_decoder_and_zeros_do_not() {
    let device = Device::open().unwrap();
    let blocks = Q5_K.as_chunks::<176>().0;
    // 24 rows of eight blocks, each starting at another block of the fixture.
    let rows = 24;
    let matrix: Vec<u8> = (0..rows * 8)
        .flat_map(|index| blocks[(index + index / 8) % blocks.len()])
        .collect();
    let tokens = [3_u32, 0, 23, 3, 11];
    let mut expected = Vec::new();
    for &token in &tokens {
        let mut row = vec![0.0; 2048];
        Format::Q5_K
            .decode(&matrix[token as usize * 1408..][..1408], &mut row)
            .unwrap();
        expected.extend(row.repeat(4));
    }
    let (matrix, tokens) = (
        device.buffer_of(&matrix).unwrap(),
        device.buffer_of(&tokens).unwrap(),
    );
    for (macros, passes) in [(&[][..], true), (&[("ZEROS", 1)][..], false)] {
        let kernel = Embedding::compile(&device, macros).unwrap();
        let streams = device.buffer(5 * ROW_BYTES).unwrap();
        let mut command = device.command().unwrap();
        kernel.encode(
            &mut command,
            &matrix.whole(),
            &tokens.whole(),
            &streams.whole(),
            5,
        );
        command.commit().wait().unwrap();
        // SAFETY: the only command that uses the streams has ended.
        let found = unsafe { streams.whole().read(0, expected.len()) };
        let mut report = Report::default();
        report.compare("embedding", 0.0, &expected, &found);
        assert_eq!(report.passed(), passes, "{report}");
    }
}

/// `(x + y) - x` and `x * y - z`, which fast math may turn into `y` and one rounding.
const ROUNDING: &str = "
#include <metal_stdlib>
#if PRAGMA
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#endif
kernel void rounding(device const float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                     device const float *z [[buffer(2)]], device float *sums [[buffer(3)]],
                     device float *products [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    sums[i] = (x[i] + y[i]) - x[i];
    products[i] = x[i] * y[i] - z[i];
}";

/// Kernels with a contract of equal bits rely on both ways to ask for safe math.
#[test]
fn safe_math_keeps_the_order_of_the_source() {
    let device = Device::open().unwrap();
    let x: Vec<f32> = (0..32).map(|i| 1.0 + i as f32 / 3.0).collect();
    let y: Vec<f32> = (0..32).map(|i| 1e-3 + i as f32 / 7e5).collect();
    let z: Vec<f32> = x.iter().zip(&y).map(|(x, y)| x * y).collect();
    let run = |library: Library| {
        let pipeline = library.pipeline("rounding", 32).unwrap();
        let inputs = [&x, &y, &z].map(|values| device.buffer_of(values).unwrap().whole());
        let outputs = [(); 2].map(|()| device.buffer(128).unwrap().whole());
        let mut command = device.command().unwrap();
        command.dispatch::<u32>(
            &pipeline,
            &[&inputs[0], &inputs[1], &inputs[2], &outputs[0], &outputs[1]],
            &[],
            1,
        );
        command.commit().wait().unwrap();
        // SAFETY: the only command that uses the outputs has ended.
        outputs.map(|output| unsafe { output.read::<f32>(0, 32) })
    };
    let sums: Vec<f32> = x.iter().zip(&y).map(|(x, y)| (x + y) - x).collect();
    assert_ne!(sums, y);
    let fast = run(device.library(ROUNDING, &[("PRAGMA", 0)]).unwrap());
    let option = run(device.safe_library(ROUNDING, &[("PRAGMA", 0)]).unwrap());
    let pragma = run(device.library(ROUNDING, &[("PRAGMA", 1)]).unwrap());
    println!("fast math keeps the order: {}", fast[0] == sums);
    println!(
        "the option alone fuses: {}",
        option[1].iter().any(|value| *value != 0.0)
    );
    assert_eq!(option[0], sums);
    assert_eq!(pragma[0], sums);
    assert_eq!(pragma[1], vec![0.0; 32]);
}
