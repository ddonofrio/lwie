//! Cells between the host and a running command.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use lwie_qwen4_metal::expert_step::{ExpertStep, Mechanism, Options};
use lwie_qwen4_metal::handoff::{Bell, Gate, Kernels, POLLS};
use lwie_qwen4_metal::metal::{Command, Device, Pipeline, Running, View};
use std::time::{Duration, Instant};

const WORDS: usize = 4096;
const CLOSED: [u32; 3] = [1, 2, 3];
const OPEN: [u32; 3] = [40, 50, 60];

const SOURCE: &str = "
#include <metal_stdlib>
kernel void copy(device const uint *input [[buffer(0)]], device uint *output [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    output[i] = input[i];
}
// Keeps the device busy: each word depends on all the rounds.
kernel void work(device uint *output [[buffer(0)]], constant uint &rounds [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint value = output[i] + i;
    for (uint round = 0; round < rounds; ++round) value = (value ^ round) * 1664525u + 1013904223u;
    output[i] = value;
}";

struct Bench {
    device: Device,
    kernels: Kernels,
    gate: Gate,
    bell: Bell,
    copy: Pipeline,
    work: Pipeline,
    /// The host writes `source`, and the command reads it behind the gate.
    source: View,
    found: View,
    first: View,
    second: View,
}

impl Bench {
    /// None on a machine whose kernels do not wait for the host.
    fn new() -> Option<Self> {
        Self::on(Device::open().unwrap())
    }

    fn on(device: Device) -> Option<Self> {
        let kernels = match Kernels::new(&device) {
            Ok(kernels) => kernels,
            Err(error) => {
                println!("{}: {error}", device.name());
                // The expert step asks for the same.
                let step = ExpertStep::new(&device, &Options::default()).unwrap();
                assert!(step.mechanism() != Mechanism::Spin, "{error}");
                return None;
            }
        };
        let library = device.library(SOURCE, &[]).unwrap();
        let view = |words: usize| device.buffer(words * 4).unwrap().whole();
        Some(Self {
            gate: Gate::new(&device, 3).unwrap(),
            bell: Bell::new(&device, WORDS + 3).unwrap(),
            copy: library.pipeline("copy", 32).unwrap(),
            work: library.pipeline("work", 32).unwrap(),
            source: view(WORDS), found: view(WORDS), first: view(1), second: view(2),
            kernels, device,
        })
    }

    /// A command that copies the source behind the gate, and rings.
    fn encode(&mut self) -> (Command, u32) {
        let mut command = self.device.command().unwrap();
        self.gate.encode(&mut command, &self.kernels, &CLOSED, [(&self.first, 1), (&self.second, 2)]);
        command.barrier();
        command.dispatch::<u32>(&self.copy, &[&self.source, &self.found], &[], WORDS / 32);
        command.barrier();
        let results = [self.found.clone(), self.first.clone(), self.second.clone()];
        let ring = self.bell.encode(&mut command, &self.kernels, &results).unwrap();
        (command, ring)
    }

    /// The copied words and those of the gate.
    fn results(&self) -> (Vec<u32>, Vec<u32>) {
        let results = self.bell.results(0, WORDS + 3).unwrap();
        // SAFETY: the bell has rung, and no command runs with it.
        unsafe { (results.read(0, WORDS), results.read(WORDS, 3)) }
    }

    fn write(&self, round: u32) -> Vec<u32> {
        let words: Vec<_> = (0..WORDS as u32).map(|word| word ^ round << 16).collect();
        // SAFETY: the kernels that read the words wait for the gate.
        unsafe { self.source.write(0, &words) };
        words
    }

    fn hear(&self, ring: u32, running: &Running) {
        assert!(self.bell.hear(ring, running, None), "the bell rings");
    }
}

#[test]
fn an_open_gate_gives_what_the_host_wrote_after_the_commit() {
    let Some(mut bench) = Bench::new() else { return };
    for round in 1..20 {
        let (command, ring) = bench.encode();
        let running = command.commit();
        // Sometimes the device waits before the host writes, and sometimes not.
        std::thread::sleep(Duration::from_micros(150 * u64::from(round % 3)));
        assert!(!bench.bell.rang(ring) && bench.gate.answered().is_none());
        let words = bench.write(round);
        bench.gate.open(&OPEN);
        bench.hear(ring, &running);
        assert_eq!(bench.gate.answered(), Some(true));
        assert!(bench.results() == (words, OPEN.to_vec()), "round {round}");
        running.wait().unwrap();
    }
}

#[test]
fn the_host_hears_a_command_that_goes_on() {
    let Some(mut bench) = Bench::new() else { return };
    let busy = bench.device.buffer(WORDS * 4).unwrap().whole();
    let mut before = Vec::new();
    for round in 1..10 {
        let (mut command, ring) = bench.encode();
        let words = bench.write(round);
        bench.gate.open(&OPEN);
        command.barrier();
        for _ in 0..20 {
            command.dispatch(&bench.work, &[&busy], &[20_000_u32], WORDS / 32);
            command.barrier();
        }
        let running = command.commit();
        bench.hear(ring, &running);
        let heard = Instant::now();
        assert!(!running.ended(), "round {round}: the command has work left");
        assert!(bench.results() == (words, OPEN.to_vec()), "round {round}");
        running.wait().unwrap();
        before.push(heard.elapsed());
    }
    println!("heard before the end of the command by {before:?}");
}

/// A host that comes too late changes nothing, also if it comes while the command runs.
#[test]
fn a_gate_that_gives_up_ends_in_time_and_says_so() {
    let Some(mut bench) = Bench::new() else { return };
    for (polls, late) in [(0, false), (1000, false), (1000, true), (POLLS, false)] {
        bench.gate.polls = polls;
        let (command, ring) = bench.encode();
        let running = command.commit();
        assert!(!bench.gate.passed(&running));
        if late {
            bench.gate.open(&OPEN);
        }
        bench.hear(ring, &running);
        assert_eq!(bench.results().1, CLOSED);
        assert_eq!(bench.gate.answered(), Some(false));
        let times = running.wait().unwrap();
        println!("{polls} looks took {:.6} s", times.end - times.start);
        assert!(times.end - times.start < 3.0, "the system stops a command that waits for long");
        // The next one is not lost.
        bench.gate.polls = POLLS;
        let (command, ring) = bench.encode();
        let running = command.commit();
        bench.gate.open(&OPEN);
        bench.hear(ring, &running);
        assert_eq!(bench.results().1, OPEN);
        running.wait().unwrap();
    }
}

#[test]
fn a_gate_that_was_opened_before_the_commit_does_not_wait() {
    let Some(mut bench) = Bench::new() else { return };
    bench.gate.polls = 1;
    let (command, ring) = bench.encode();
    bench.gate.open(&OPEN);
    let running = command.commit();
    assert!(bench.gate.passed(&running));
    bench.hear(ring, &running);
    assert_eq!(bench.results().1, OPEN);
    running.wait().unwrap();
}

/// Commands that wait for each other's results, as the cycles of a reply do.
#[test]
fn two_commands_take_turns_behind_their_gates() {
    let Some(mut first) = Bench::new() else { return };
    let Some(mut second) = Bench::on(first.device.clone()) else { return };
    let (command, mut ring) = first.encode();
    let mut running = command.commit();
    for round in 1..50 {
        let (command, next) = second.encode();
        let waiting = command.commit();
        let words = first.write(round);
        first.gate.open(&OPEN);
        first.hear(ring, &running);
        assert!(first.results().0 == words, "round {round}");
        assert!(second.gate.answered().is_none(), "round {round}: nobody opened it");
        running.wait().unwrap();
        (running, ring) = (waiting, next);
        std::mem::swap(&mut first, &mut second);
    }
    first.gate.open(&OPEN);
    first.hear(ring, &running);
    running.wait().unwrap();
}
