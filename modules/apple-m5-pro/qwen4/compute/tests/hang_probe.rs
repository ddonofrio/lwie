//! Temporary, for issue 143: where a chained pass stops on GitHub's virtual Mac.
#![allow(dead_code, unused_imports)]
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "fixtures/qwen4.rs"]
mod fixture;

use lwie_qwen4_metal::check::difference;
use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::expert::MATRICES;
use lwie_qwen4_metal::expert_step::{Chain, Chaining, Conversion, ExpertStep, Finished, Guesses, Matrices, Mechanism, Operands, Options, Pass};
use lwie_qwen4_metal::expert_store::{ExpertFiles, Reading, Recent, Slots, ABSENT, STAGED};
use lwie_qwen4_metal::files::ModelFiles;
use lwie_qwen4_metal::gguf::{self, Directory, Tensor};
use lwie_qwen4_metal::metal::{Device, View, HARDWARE};
use lwie_qwen4_metal::qwen4;
use lwie_qwen4_metal::reference::{Config, ExpertsOutput, Reference};
use std::fs::OpenOptions;
use std::io;
use std::os::unix::fs::FileExt;

const BLOCKS: [usize; 2] = [0, 39];
const ROWS: [usize; 5] = [1, 2, 5, 8, 16];
const WIDTH: usize = 2048;
/// Experts that the router of a block prefers. The weights of the others are zero.
const PREFERRED: usize = 32;
const SLOTS: usize = 256;

struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Between -1 and 1.
    fn value(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 8_388_608.0 - 1.0
    }

    /// Stored blocks with any codes and with scales of a usual size.
    fn blocks(&mut self, format: Format, values: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for _ in 0..values / format.block_values() {
            let start = bytes.len();
            bytes.extend((0..format.block_bytes()).map(|_| (self.next() >> 20) as u8));
            bytes[start..start + 2].copy_from_slice(&(0x1000 | self.next() as u16 & 0xFFF).to_le_bytes());
            if format == Format::Q4_K {
                bytes[start + 2..start + 4].copy_from_slice(&(0x2000 | self.next() as u16 & 0xFFF).to_le_bytes());
            }
        }
        bytes
    }
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

/// Writes weights for the step of two blocks into the holes of the model.
fn write_weights(directory: &Directory, model: &qwen4::ModelLayout<'_>, numbers: &mut Numbers) {
    let write = |tensor: &Tensor, start: usize, bytes: &[u8]| {
        let file = OpenOptions::new().write(true).open(&directory.parts[tensor.part].path).unwrap();
        file.write_all_at(bytes, tensor.offset + start as u64).unwrap();
    };
    for block in BLOCKS {
        let experts = &model.trunk.layers[block].experts;
        let mut router = Vec::new();
        for expert in 0..256 {
            let size = if (expert * 37 + block) % 256 < PREFERRED { 0.05 } else { 0.0001 };
            router.extend((0..WIDTH).map(|_| numbers.value() * size));
            if size < 0.01 {
                continue;
            }
            for (tensor, matrix) in [experts.gate, experts.up, experts.down].into_iter().zip(MATRICES) {
                write(tensor, expert * matrix.bytes(), &numbers.blocks(matrix.format, matrix.inputs * matrix.rows));
            }
        }
        write(experts.router, 0, &bytes(&router));
        write(experts.shared_router, 0, &bytes(&(0..WIDTH).map(|_| numbers.value() * 0.01).collect::<Vec<_>>()));
        for tensor in [experts.shared_gate, experts.shared_up, experts.shared_down] {
            write(tensor, 0, &numbers.blocks(Format::Q8_0, WIDTH * 512));
        }
    }
}

/// A pass of the two blocks, each with its own rows.
struct Case {
    rows: usize,
    inputs: Vec<Vec<f32>>,
    expected: Vec<ExpertsOutput>,
}

struct Bench<'a> {
    device: &'a Device,
    matrices: Vec<Matrices>,
}

impl Bench<'_> {
    fn run(&self, step: &mut ExpertStep, store: &mut Slots, case: &Case, mechanism: Mechanism) -> io::Result<(Finished, Vec<View>)> {
        self.pass(step, store, case, mechanism, true)
    }

    /// Starts from zero in the streams, whose weights differ. Without `route` it
    /// takes the routes that the pass before has left.
    fn pass(
        &self, step: &mut ExpertStep, store: &mut Slots, case: &Case, mechanism: Mechanism, route: bool,
    ) -> io::Result<(Finished, Vec<View>)> {
        let mut streams = Vec::new();
        // SAFETY: every chain ends in this call, and nothing else uses the store.
        unsafe {
            let mut chain: Chain = step.begin(Pass { rows: case.rows, session: 0, token: 0 }, mechanism)?;
            for (index, block) in BLOCKS.into_iter().enumerate() {
                let input = self.device.buffer_of(&case.inputs[index])?.whole();
                let stream_weights = self.device.buffer_of(&[1.0_f32, 0.5, 0.0, -2.0].repeat(case.rows))?.whole();
                let output = self.device.buffer(case.rows * 4 * WIDTH * 4)?.whole();
                let operands = Operands { input: &input, stream_weights: &stream_weights, streams: &output };
                if route {
                    step.encode(&mut chain, store, block, &self.matrices[index], operands)?;
                } else {
                    step.encode_again(&mut chain, store, block, &self.matrices[index], operands);
                }
                chain.command().barrier();
                streams.push(output);
            }
            Ok((step.finish(chain, store)?, streams))
        }
    }

    /// `step` holds the routes of these blocks.
    fn check(&self, step: &ExpertStep, held: &[usize], case: &Case, streams: &[View], label: &str) {
        for (index, block) in BLOCKS.into_iter().enumerate() {
            let expected = &case.expected[index];
            if held.contains(&block) {
                // SAFETY: every command has ended.
                let (chosen, weights) = unsafe { step.routes(block, case.rows) };
                assert_eq!(chosen, expected.chosen, "{label}, block {block}");
                let routed: Vec<_> = weights.as_chunks::<9>().0.iter().flat_map(|row| &row[..8]).copied().collect();
                assert!(difference(&expected.weights, &routed).largest <= 1e-5, "{label}, block {block}");
            }
            // SAFETY: every command has ended.
            let found: Vec<f32> = unsafe { streams[index].read(0, case.rows * 4 * WIDTH) };
            for (stream, weight) in [1.0, 0.5, 0.0, -2.0].into_iter().enumerate() {
                let part = |row: usize| &found[(row * 4 + stream) * WIDTH..][..WIDTH];
                let found: Vec<_> = (0..case.rows).flat_map(part).copied().collect();
                let expected: Vec<_> = expected.output.iter().map(|value| value * weight).collect();
                let error = difference(&expected, &found).mean;
                assert!(error <= 5e-3, "{label}, block {block}, stream {stream}: {error}");
            }
        }
    }
}

fn bits(case: &Case, streams: &[View]) -> Vec<Vec<u32>> {
    // SAFETY: every command has ended.
    streams.iter().map(|streams| unsafe { streams.read(0, case.rows * 4 * WIDTH) }).collect()
}


use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

fn say(text: &str) {
    let time = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() % 1_000_000;
    eprintln!("{time:6} {text}");
}

fn counts(views: &[View]) -> String {
    views.iter().map(|view| format!("{:?}", view.words().iter().map(|word| word.load(Ordering::Relaxed)).collect::<Vec<_>>())).collect::<Vec<_>>().join("\n       ")
}

/// ARM is a mechanism, a chaining and the rows. Every arm runs the pass with misses and again without.
fn child(arm: &str) {
    let parts: Vec<_> = arm.split(' ').collect();
    let mechanism = if parts[0] == "spin" { Mechanism::Spin } else { Mechanism::HostStep };
    let chaining = match parts[1] { "always" => Chaining::Always, "resident" => Chaining::Resident, _ => Chaining::Never };
    let rows: usize = parts[2].parse().unwrap();
    let files = fixture::Files::new(&fixture::model());
    let directory = gguf::open(&files.first()).unwrap();
    let model = qwen4::bind(&directory).unwrap();
    let mut numbers = Numbers(84);
    write_weights(&directory, &model, &mut numbers);
    let device = Device::open().unwrap();
    let reader = ModelFiles::open(&directory).unwrap();
    let view = |tensor: &Tensor| {
        let mut bytes = vec![0_u8; tensor.bytes as usize];
        reader.read(tensor, 0, &mut bytes).unwrap();
        device.buffer_of(&bytes).unwrap().whole()
    };
    let matrices: Vec<Matrices> = BLOCKS.map(|block| {
        let experts = &model.trunk.layers[block].experts;
        Matrices {
            router: view(experts.router), shared_router: view(experts.shared_router), shared_gate: view(experts.shared_gate),
            shared_up: view(experts.shared_up), shared_down: view(experts.shared_down), next_router: None,
        }
    }).into();
    let bench = Bench { device: &device, matrices };
    let inputs: Vec<Vec<f32>> = BLOCKS.iter().map(|_| (0..rows * WIDTH).map(|_| numbers.value()).collect()).collect();
    let case = Case { rows, inputs, expected: Vec::new() };
    let files = ExpertFiles::open(&directory, &model.trunk, Reading::default()).unwrap();
    let mut store = Slots::new(&device, files, SLOTS, Box::new(Recent::new(SLOTS))).unwrap();
    store.fill().unwrap();
    let options = Options { mechanism: Some(mechanism), chaining, scratches: 40, ..Options::default() };
    let mut step = ExpertStep::new(&device, &options).unwrap();
    say(&format!("{}, built", device.name()));
    let crumbs = BLOCKS.map(|block| step.crumbs(block)).to_vec();
    let seen = crumbs.clone();
    let start = Instant::now();
    std::thread::spawn(move || {
        for after in [500, 1000, 6000] {
            std::thread::sleep(Duration::from_millis(after).saturating_sub(start.elapsed()));
            say(&format!("after {after} ms {}", counts(&seen)));
        }
        say("HANGS");
        std::process::exit(9);
    });
    for turn in ["misses", "no misses"] {
        let begin = Instant::now();
        let (finished, streams) = bench.run(&mut step, &mut store, &case, mechanism).unwrap();
        let sum = bits(&case, &streams).iter().flatten().fold(0_u32, |sum, one| sum.rotate_left(5) ^ one);
        say(&format!("{turn}: {:.1} ms, {} reads, {} waits, bits {sum:08x}\n       {}", begin.elapsed().as_secs_f64() * 1e3, finished.reads, finished.waits, counts(&crumbs)));
    }
    std::process::exit(0);
}

#[test]
fn hang_probe() {
    if let Ok(arm) = std::env::var("ARM") {
        return child(&arm);
    }
    for (arm, set) in [
        ("host never 1", ""), ("host resident 1", ""), ("host never 1", ""), ("host always 1", ""), ("host always 1", "CHAIN_POLLS=0"),
        ("host always 1", "CHAIN_POLLS=64"), ("host always 1", "CHAIN_POLLS=1048576"), ("host always 1", "V_LOOK=1"), ("host always 1", "V_LOOK=2"),
        ("host always 1", "V_LEFT=0"), ("host always 1", "V_READY=0"), ("spin resident 1", ""), ("spin always 4", ""), ("host never 1", ""),
    ] {
        say(&format!("==== {arm} {set}"));
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.args(["--nocapture", "hang_probe"]).env("ARM", arm);
        if let Some((name, value)) = set.split_once('=') {
            command.env(name, value);
        }
        let mut child = command.spawn().unwrap();
        let start = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status.to_string();
            }
            if start.elapsed() > Duration::from_secs(40) {
                child.kill().unwrap();
                break "killed after 40 s".into();
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        say(&format!("---- {status}"));
    }
}
