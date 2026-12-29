//! Times dispatches of equal work a thread, to see how many threadgroups the GPU runs
//! at once.
//!
//!     cargo run --release --locked --example core_groups -- [rounds]
//!
//! As long as every threadgroup has a place, more of them take no more time. The
//! number of groups where the time first jumps is what the cores hold. Run nothing
//! else on the machine.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod timing {
    use lwie_qwen4_metal::metal::{Device, Pipeline, View};
    use std::{error::Error, io};

    const GROUPS: [usize; 14] = [1, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 256];
    const THREADS: [usize; 5] = [64, 128, 256, 512, 1024];
    /// Dispatches in a command, each after the one before.
    const CHAIN: usize = 40;

    /// `STEPS` sums and products that depend on each other, in every thread.
    const SOURCE: &str = "
    #include <metal_stdlib>
    using namespace metal;
    kernel void work(device float *output [[buffer(0)]], constant float &factor [[buffer(1)]],
                     uint thread_index [[thread_position_in_grid]]) {
        float value = float(thread_index);
        for (uint i = 0; i < STEPS; ++i) value = fma(value, factor, 1.0f);
        if (value == 12345.0f) output[0] = value;
    }";

    /// Microseconds of one dispatch.
    fn time(device: &Device, pipeline: &Pipeline, output: &View, groups: usize) -> io::Result<f64> {
        let mut command = device.command()?;
        for _ in 0..CHAIN {
            command.dispatch(pipeline, &[output], &[0.5f32], groups);
            command.barrier();
        }
        let times = command.commit().wait()?;
        Ok((times.end - times.start) * 1e6 / CHAIN as f64)
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let rounds = std::env::args()
            .nth(1)
            .map(|rounds| rounds.parse())
            .transpose()?
            .unwrap_or(20_usize)
            .max(1);
        let device = Device::open()?;
        let output = device.buffer(16)?.whole();
        println!(
            "steps\tthreads\t{}",
            GROUPS.map(|groups| groups.to_string()).join("\t")
        );
        for steps in [500, 4000] {
            let library = device.library(SOURCE, &[("STEPS", steps)])?;
            for threads in THREADS {
                let pipeline = library.pipeline("work", threads)?;
                let mut times = vec![Vec::with_capacity(rounds); GROUPS.len()];
                for round in 0..rounds {
                    for turn in 0..GROUPS.len() {
                        // Odd rounds go the other way.
                        let place = if round % 2 == 0 {
                            turn
                        } else {
                            GROUPS.len() - 1 - turn
                        };
                        times[place].push(time(&device, &pipeline, &output, GROUPS[place])?);
                    }
                }
                let medians = times.into_iter().map(|mut times| {
                    times.sort_unstable_by(f64::total_cmp);
                    format!("{:.2}", times[times.len() / 2])
                });
                println!(
                    "{steps}\t{threads}\t{}",
                    medians.collect::<Vec<_>>().join("\t")
                );
            }
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    timing::main()
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The timing needs a Mac with Apple silicon".into())
}
