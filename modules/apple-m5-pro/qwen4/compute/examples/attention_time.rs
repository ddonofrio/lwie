//! Times the attention of the ten blocks over a synthetic history. It needs no model.
//!
//!     cargo run --release --example attention_time -- [rounds]
//!
//! Every visit is one unmeasured command and the median of three. Before each
//! command another one reads 256 MB, so the history comes from memory as it does
//! after the other weights of a pass. Every round visits all the arms, forwards
//! and then backwards, and the first arm runs twice in a round: the difference of
//! the two is the noise.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    Err("The timing needs a Mac with Apple silicon".into())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    timing::main()
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod timing {
    use lwie_qwen4_metal::attention::{
        Cache, Form, Kernels, Products, Rows, Step, BLOCKS, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS,
    };
    use lwie_qwen4_metal::metal::{Buffer, Device, Pipeline, View};
    use std::{error::Error, io};

    /// A name, the form, or none for the one that the module chooses, and whether the
    /// attended rows are stored in BF16.
    const ARMS: [(&str, Option<Form>, bool); 9] = [
        ("registers 1", Some(Form::Registers { heads: 1 }), false),
        ("registers 1 again", Some(Form::Registers { heads: 1 }), false),
        ("registers 2", Some(Form::Registers { heads: 2 }), false),
        ("units 1", Some(Form::Units { parts: 1 }), false),
        ("units 2", Some(Form::Units { parts: 2 }), false),
        ("units 4", Some(Form::Units { parts: 4 }), false),
        ("units 8", Some(Form::Units { parts: 8 }), false),
        ("the module's", None, false),
        ("the module's, BF16 rows", None, true),
    ];
    /// Rows times parts that the kernels have room for.
    const PARTED: usize = 64;
    const HISTORIES: [u32; 11] = [64, 128, 192, 256, 384, 512, 768, 1000, 1280, 1536, 2000];
    /// The history where the parts of a pass are timed by themselves too.
    const APART: u32 = 1000;
    const COUNTS: [usize; 8] = [1, 2, 3, 4, 6, 8, 12, 16];

    /// What a command runs in each block.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Part {
        /// Store, then attend, as in a pass.
        Both,
        Store,
        Attend,
        /// The commit of a path that moves its rows, once for all blocks.
        Keep,
        /// Nothing but the wait for the read before, which every time holds.
        Empty,
    }
    const PARTS: [Part; 5] = [Part::Both, Part::Store, Part::Attend, Part::Keep, Part::Empty];

    const FLUSH: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void flush(device const uint4 *input [[buffer(0)]], device uint *output [[buffer(1)]],
                  uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = 0; i < 2048; ++i) sum ^= input[(group * 2048 + i) * 32 + lane];
    output[lane] = simd_or(sum.x ^ sum.y ^ sum.z ^ sum.w);
}
kernel void after(device const uint *input [[buffer(0)]], device uint *output [[buffer(1)]],
                  uint lane [[thread_index_in_threadgroup]]) {
    output[lane] = input[lane];
}";
    const FLUSH_BYTES: usize = 256 << 20;

    struct Bench {
        device: Device,
        flush: Pipeline,
        /// Reads what `flush` writes, so its command starts once the read has ended.
        after: Pipeline,
        flushed: [Buffer; 3],
        products: [Buffer; 3],
        norm: Buffer,
        queries: Buffer,
        output: Buffer,
    }

    fn noise(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 23) as f32 - 1.0
        }).collect()
    }

    impl Bench {
        fn new() -> io::Result<Self> {
            let device = Device::open()?;
            println!("{}", device.name());
            let row = |seed, width: usize| device.buffer_of(&noise(seed, ROWS * width));
            Ok(Self {
                flush: device.library(FLUSH, &[])?.pipeline("flush", 32)?,
                after: device.library(FLUSH, &[])?.pipeline("after", 32)?,
                flushed: [device.buffer(FLUSH_BYTES)?, device.buffer(128)?, device.buffer(128)?],
                products: [row(1, QUERY_WIDTH)?, row(2, KEY_WIDTH)?, row(3, KEY_WIDTH)?],
                norm: device.buffer_of(&[1.0_f32; 256])?,
                queries: device.buffer(ROWS * OUTPUT_WIDTH * 4)?,
                output: device.buffer(ROWS * OUTPUT_WIDTH * 4)?,
                device,
            })
        }

        /// Runs a part in all blocks, each after the one before, and gives its time in
        /// ms. A command before it reads 256 MB, so the caches hold nothing of the
        /// history and the GPU is at speed. The time starts when that read has ended.
        fn run(&self, kernels: &Kernels, cache: &Cache, rows: &Rows, part: Part) -> io::Result<f64> {
            let [bytes, read, copy] = self.flushed.each_ref().map(Buffer::whole);
            let mut command = self.device.command()?;
            command.dispatch::<u32>(&self.flush, &[&bytes, &read], &[], FLUSH_BYTES / (2048 * 32 * 16));
            let flush = command.commit();
            let views: [View; 3] = self.products.each_ref().map(Buffer::whole);
            let products = Products { queries: &views[0], keys: &views[1], values: &views[2] };
            let (norm, queries, output) = (self.norm.whole(), self.queries.whole(), self.output.whole());
            let mut command = self.device.command()?;
            command.dispatch::<u32>(&self.after, &[&read, &copy], &[], 1);
            command.barrier();
            if part == Part::Keep {
                kernels.keep(&mut command, cache, rows, rows.count() - 1);
            }
            for block in 0..BLOCKS {
                let step = Step { cache, block, rows, products, queries: &queries };
                if matches!(part, Part::Both | Part::Store) {
                    kernels.store(&mut command, &step, [&norm; 3])?;
                    command.barrier();
                }
                if matches!(part, Part::Both | Part::Attend) {
                    kernels.attend(&mut command, &step, &output);
                    command.barrier();
                }
            }
            let times = command.commit().wait()?;
            Ok((times.end - times.start.max(flush.wait()?.end)) * 1e3)
        }

        fn visit(&self, kernels: &Kernels, cache: &Cache, rows: &Rows, part: Part) -> io::Result<f64> {
            self.run(kernels, cache, rows, part)?;
            let times = [0; 3].map(|_| self.run(kernels, cache, rows, part));
            let mut found = times.into_iter().collect::<io::Result<Vec<_>>>()?;
            Ok(median(&mut found))
        }
    }

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let rounds: usize = std::env::args().nth(1).map_or(Ok(6), |rounds| rounds.parse())?;
        let bench = Bench::new()?;
        let all = ARMS.iter().map(|&(_, form, rounded)| {
            let kernels = Kernels::compile(&bench.device, &[("ROUNDED", i64::from(rounded))])?;
            Ok(match form {
                Some(form) => kernels.always(form),
                None => kernels,
            })
        }).collect::<io::Result<Vec<_>>>()?;
        println!("history,rows,part,arm,median ms,lowest,highest,median difference from the first arm,lowest,highest,chosen");
        for history in HISTORIES {
            let mut cache = Cache::new(&bench.device)?;
            for start in (0..history).step_by(ROWS) {
                let rows = Rows::chain(start, ROWS.min((history - start) as usize));
                cache.prepare(&bench.device, &rows)?;
                bench.run(&all[0], &cache, &rows, Part::Store)?;
            }
            for count in COUNTS {
                // Two rows follow the history, so a kept path moves its rows.
                let parents: Vec<_> = (0..count).map(|row| row.checked_sub(1).filter(|&parent| parent > 0)).collect();
                let rows = Rows::new(history, &parents);
                cache.prepare(&bench.device, &rows)?;
                for &part in if history == APART { &PARTS[..] } else { &PARTS[..1] } {
                    // The other parts have one kernel, or two for the order of the queries.
                    let arms: Vec<_> = ARMS.iter().zip(&all).enumerate().filter(|(index, ((_, form, _), _))| match (part, form) {
                        (Part::Keep | Part::Empty, _) => *index < 2,
                        (Part::Store, _) => *index < 2 || *form == Some(Form::Units { parts: 1 }),
                        (_, Some(Form::Units { parts })) => parts * count <= PARTED,
                        _ => true,
                    }).map(|(_, (arm, kernels))| (*arm, kernels)).collect();
                    let mut found = vec![Vec::new(); arms.len()];
                    for _ in 0..rounds {
                        for arm in (0..arms.len()).chain((0..arms.len()).rev()) {
                            found[arm].push(bench.visit(arms[arm].1, &cache, &rows, part)?);
                        }
                    }
                    let first = found[0].clone();
                    for (times, ((name, form, _), _)) in found.iter_mut().zip(&arms) {
                        let mut differences: Vec<_> = times.iter().zip(&first).map(|(time, first)| time - first).collect();
                        let difference = median(&mut differences);
                        let middle = median(times);
                        println!(
                            "{history},{count},{part:?},{name},{middle:.4},{:.4},{:.4},{difference:+.4},{:+.4},{:+.4},{}",
                            times[0], times[times.len() - 1], differences[0], differences[differences.len() - 1],
                            if *form == Some(Form::new(&rows)) { "chosen" } else { "" },
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
