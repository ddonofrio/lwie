use lwie_qwen4_metal::metal::{Device, Pipeline, View};
use std::error::Error;
use std::fmt::Write;
use std::io;

/// Statements of straight code in a kernel.
const STATEMENTS: [u32; 6] = [8, 64, 256, 1024, 2048, 4096];
/// Kernels that take turns. Each count divides the dispatches of a command.
const TURNS: [usize; 9] = [1, 2, 3, 4, 6, 8, 12, 16, 24];
const DISPATCHES: usize = 96;
/// Groups of a dispatch: fewer than the cores, a few for each, and many.
const GROUPS: [usize; 4] = [1, 16, 64, 512];
/// Commands of an arm in a round. The first one does not count.
const REPEATS: usize = 3;
const THREADS: usize = 32;

/// Straight code, where every statement has a constant of its own. `copy` changes the
/// constants and nothing else.
fn source(statements: u32, copy: u32) -> String {
    let mut source = String::from(
        "#include <metal_stdlib>
using namespace metal;
kernel void straight(device uint *output [[buffer(0)]], constant uint &seed [[buffer(1)]],
                     uint lane [[thread_position_in_grid]]) {
    uint x = lane * seed;
",
    );
    for statement in 0..statements {
        let own = (statement + copy * 5000).wrapping_mul(0x9e37_79b9) | 1;
        writeln!(
            source,
            "    x = (x ^ (x >> {})) * {own}u;",
            7 + statement % 11
        )
        .expect("a string takes every line");
    }
    source + "    if (x == 0x9e3779b9u) output[lane] = x;\n}\n"
}

/// GPU microseconds of a dispatch, each after a barrier.
fn command(device: &Device, output: &View, kernels: &[Pipeline], groups: usize) -> io::Result<f64> {
    let mut command = device.command()?;
    for index in 0..DISPATCHES {
        if index > 0 {
            command.barrier();
        }
        command.dispatch(
            &kernels[index % kernels.len()],
            &[output],
            &[index as u32 | 1],
            groups,
        );
    }
    let times = command.commit().wait()?;
    Ok((times.end - times.start) * 1e6 / DISPATCHES as f64)
}

fn visit(device: &Device, output: &View, kernels: &[Pipeline], groups: usize) -> io::Result<f64> {
    command(device, output, kernels, groups)?;
    let mut times = (0..REPEATS)
        .map(|_| command(device, output, kernels, groups))
        .collect::<io::Result<Vec<_>>>()?;
    Ok(median(&mut times))
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    let middle = times.len() / 2;
    if times.len() % 2 == 1 {
        times[middle]
    } else {
        (times[middle - 1] + times[middle]) / 2.0
    }
}

pub fn main() -> Result<(), Box<dyn Error>> {
    let rounds: usize = std::env::args()
        .nth(1)
        .map_or(Ok(8), |rounds| rounds.parse())?;
    if rounds == 0 {
        return Err("Give at least one round".into());
    }
    let device = Device::open()?;
    let output = device
        .buffer(GROUPS[GROUPS.len() - 1] * THREADS * 4)?
        .whole();
    println!(
        "# {}, {DISPATCHES} dispatches a command, {rounds} rounds, GPU us a dispatch",
        device.name()
    );
    println!(
        "statements\tcode bytes\tgroups\tkernels\ttime\tlow\thigh\tmore than one kernel\tlow\thigh"
    );
    let most = TURNS[TURNS.len() - 1];
    for statements in STATEMENTS {
        let same = source(statements, 0);
        let bytes = device.library(&same, &[])?.code_bytes("straight", &[])?;
        let copies = (0..most)
            .map(|_| device.library(&same, &[])?.pipeline("straight", THREADS))
            .collect::<io::Result<Vec<_>>>()?;
        let others = (0..most as u32)
            .map(|copy| {
                device
                    .library(&source(statements, copy), &[])?
                    .pipeline("straight", THREADS)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let mut arms: Vec<_> = TURNS
            .iter()
            .map(|&count| (format!("{count} copies"), &copies[..count]))
            .collect();
        arms.push(("1 copy again".into(), &copies[..1]));
        arms.extend(
            [1, 8, most].map(|count| (format!("{count} with other constants"), &others[..count])),
        );
        for groups in GROUPS {
            let mut times = vec![Vec::new(); arms.len()];
            for round in 0..rounds {
                let mut order: Vec<_> = (0..arms.len()).collect();
                // Another arm starts each pair of rounds.
                order.rotate_left(round / 2 % arms.len());
                if round % 2 == 1 {
                    order.reverse();
                }
                for arm in order {
                    times[arm].push(visit(&device, &output, arms[arm].1, groups)?);
                }
            }
            let first = times[0].clone();
            for ((name, _), mut times) in arms.iter().zip(times) {
                let mut more: Vec<_> = times
                    .iter()
                    .zip(&first)
                    .map(|(time, first)| time - first)
                    .collect();
                let (time, extra) = (median(&mut times), median(&mut more));
                println!(
                    "{statements}\t{bytes}\t{groups}\t{name}\t{time:.3}\t{:.3}\t{:.3}\t{extra:+.3}\t{:+.3}\t{:+.3}",
                    times[0], times[rounds - 1], more[0], more[rounds - 1],
                );
            }
        }
    }
    Ok(())
}
