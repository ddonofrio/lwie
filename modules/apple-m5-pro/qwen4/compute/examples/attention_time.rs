//! Times the attention of the ten blocks over a synthetic history. It needs no model.
//!
//!     cargo run --release --example attention_time -- [rounds] [history ...]
//!
//! Past 2,051 tokens a row chooses 512 blocks of tokens, and the parts of the
//! choice are timed too. Without histories it takes 1,000 and 2,000 tokens.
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
    use lwie_qwen4_metal::attention::choice::{chooses, Choice, Seen};
    use lwie_qwen4_metal::attention::{
        Cache, Kernels, Products, Rows, Step, BLOCKS, INDEX_QUERY_WIDTH, INDEX_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS,
    };
    use lwie_qwen4_metal::metal::{Buffer, Device, Pipeline, View};
    use std::{error::Error, io};

    type Arm = (&'static str, &'static [(&'static str, i64)]);
    const ARMS: [Arm; 8] = [
        ("one head, 32 groups", &[("SIMDS", 32)]),
        ("one head, 32 groups, again", &[("SIMDS", 32)]),
        ("two heads, 32 groups", &[("QUERIES", 2), ("SIMDS", 32)]),
        ("one head, 16 groups", &[("SIMDS", 16)]),
        ("two heads, 16 groups", &[("QUERIES", 2), ("SIMDS", 16)]),
        ("values stored in fours", &[("RUN", 4), ("SIMDS", 32)]),
        ("values read in fours", &[("FOURS", 1), ("SIMDS", 32)]),
        ("half a run of blocks", &[("SCORERS", 4), ("SIMDS", 32)]),
    ];
    const HISTORIES: [u32; 3] = [100, 1000, 2000];
    const COUNTS: [usize; 5] = [1, 2, 4, 8, 16];

    /// What a command runs in each block.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Part {
        /// Store, then attend, as in a pass.
        Both,
        Store,
        /// The scores of the blocks, past 2,051 tokens.
        Score,
        Select,
        Attend,
        /// The commit of a path that moves its rows, once for all blocks.
        Keep,
    }
    const PARTS: [Part; 6] = [Part::Both, Part::Store, Part::Score, Part::Select, Part::Attend, Part::Keep];

    const FLUSH: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void flush(device const uint4 *input [[buffer(0)]], device uint *output [[buffer(1)]],
                  uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint4 sum = 0;
    for (uint i = 0; i < 2048; ++i) sum ^= input[(group * 2048 + i) * 32 + lane];
    output[lane] = simd_or(sum.x ^ sum.y ^ sum.z ^ sum.w);
}";
    const FLUSH_BYTES: usize = 256 << 20;

    struct Bench {
        device: Device,
        flush: Pipeline,
        flushed: [Buffer; 2],
        products: [Buffer; 3],
        index_queries: Buffer,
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
                flushed: [device.buffer(FLUSH_BYTES)?, device.buffer(128)?],
                products: [row(1, QUERY_WIDTH)?, row(2, KEY_WIDTH)?, row(3, KEY_WIDTH)?],
                index_queries: row(4, INDEX_QUERY_WIDTH)?,
                norm: device.buffer_of(&[1.0_f32; 256])?,
                queries: device.buffer(ROWS * OUTPUT_WIDTH * 4)?,
                output: device.buffer(ROWS * OUTPUT_WIDTH * 4)?,
                device,
            })
        }

        /// Runs a part in all blocks, each after the one before, and gives its time in ms.
        fn run(&self, (kernels, choice): &(Kernels, Choice), cache: &Cache, rows: &Rows, part: Part, flush: bool) -> io::Result<f64> {
            if flush {
                let mut command = self.device.command()?;
                let views = self.flushed.each_ref().map(Buffer::whole);
                command.dispatch::<u32>(&self.flush, &views.each_ref(), &[], FLUSH_BYTES / (2048 * 32 * 16));
                command.commit();
            }
            let views: [View; 3] = self.products.each_ref().map(Buffer::whole);
            let products = Products { queries: &views[0], keys: &views[1], values: &views[2] };
            let (norm, queries, output) = (self.norm.whole(), self.queries.whole(), self.output.whole());
            let (seen, index_queries) = (Seen::Pass(rows), self.index_queries.whole());
            let mut command = self.device.command()?;
            if part == Part::Keep {
                kernels.keep(&mut command, cache, rows, rows.count() - 1);
            }
            for block in 0..BLOCKS {
                let step = Step { cache, block, rows, products, queries: &queries };
                command.barrier();
                if matches!(part, Part::Both | Part::Store) {
                    kernels.store(&mut command, &step, [&norm; 3])?;
                }
                // The scores need nothing that the store writes.
                if chooses(rows) && matches!(part, Part::Both | Part::Score) {
                    choice.score(&mut command, cache, block, seen, &index_queries, [&norm; 2])?;
                }
                if chooses(rows) && matches!(part, Part::Both | Part::Select) {
                    command.barrier();
                    choice.select(&mut command, seen);
                }
                if matches!(part, Part::Both | Part::Attend) {
                    command.barrier();
                    if chooses(rows) {
                        choice.attend(&mut command, &step, &output);
                    } else {
                        kernels.attend(&mut command, &step, &output);
                    }
                }
            }
            let times = command.commit().wait()?;
            Ok((times.end - times.start) * 1e3)
        }

        fn visit(&self, kernels: &(Kernels, Choice), cache: &Cache, rows: &Rows, part: Part) -> io::Result<f64> {
            self.run(kernels, cache, rows, part, true)?;
            let times = [0; 3].map(|_| self.run(kernels, cache, rows, part, true));
            let mut found = times.into_iter().collect::<io::Result<Vec<_>>>()?;
            Ok(median(&mut found))
        }
    }

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let mut arguments = std::env::args().skip(1);
        let rounds: usize = arguments.next().map_or(Ok(6), |rounds| rounds.parse())?;
        let mut histories = arguments.map(|history| history.parse()).collect::<Result<Vec<u32>, _>>()?;
        if histories.is_empty() {
            histories.extend(HISTORIES);
        }
        let bench = Bench::new()?;
        let mut arms = ARMS.iter()
            .map(|(_, macros)| Ok((Kernels::compile(&bench.device, macros)?, Choice::compile(&bench.device, macros)?)))
            .collect::<io::Result<Vec<_>>>()?;
        println!("history,rows,part,arm,median ms,lowest,highest,median difference from the first arm");
        for history in histories {
            let mut cache = Cache::new(&bench.device)?;
            for block in 0..BLOCKS {
                // Every pass reads these raw index keys. The rotation by position still
                // gives each block of tokens its own key.
                // SAFETY: no command uses the new cache yet.
                unsafe { cache.index_rows(block)?.write(0, &noise(5 + block as u64, ROWS * INDEX_WIDTH)) };
            }
            for start in (0..history).step_by(ROWS) {
                let rows = Rows::chain(start, ROWS.min((history - start) as usize));
                cache.prepare(&bench.device, &rows)?;
                bench.run(&arms[0], &cache, &rows, Part::Store, false)?;
            }
            for count in COUNTS {
                // Two rows follow the history, so a kept path moves its rows.
                let parents: Vec<_> = (0..count).map(|row| row.checked_sub(1).filter(|&parent| parent > 0)).collect();
                let rows = Rows::new(history, &parents);
                cache.prepare(&bench.device, &rows)?;
                for (_, choice) in &mut arms {
                    choice.prepare(&bench.device, Seen::Pass(&rows))?;
                }
                // Each arm lists the same blocks before the attention is timed alone.
                for part in [Part::Score, Part::Select] {
                    arms.iter().try_for_each(|arm| bench.run(arm, &cache, &rows, part, false).map(drop))?;
                }
                let choosing = chooses(&rows);
                for part in PARTS.into_iter().filter(|part| choosing || !matches!(part, Part::Score | Part::Select)) {
                    let differs = |macros: &[(&str, i64)]| macros.iter().filter(|given| **given != ("SIMDS", 32)).all(|(name, _)| match part {
                        // A choice always reads in fours, and only a choice scores.
                        Part::Both => *name != if choosing { "FOURS" } else { "SCORERS" },
                        Part::Attend => *name != "SCORERS" && !(choosing && *name == "FOURS"),
                        Part::Store => *name == "RUN",
                        Part::Score => *name == "SCORERS",
                        Part::Select | Part::Keep => false,
                    });
                    let arms: Vec<_> = arms.iter().zip(ARMS).filter(|(_, (_, macros))| differs(macros)).collect();
                    let mut found = vec![Vec::new(); arms.len()];
                    for _ in 0..rounds {
                        for arm in (0..arms.len()).chain((0..arms.len()).rev()) {
                            found[arm].push(bench.visit(arms[arm].0, &cache, &rows, part)?);
                        }
                    }
                    let first = found[0].clone();
                    for (times, (_, (name, _))) in found.iter_mut().zip(&arms) {
                        let mut differences: Vec<_> = times.iter().zip(&first).map(|(time, first)| time - first).collect();
                        let difference = median(&mut differences);
                        let middle = median(times);
                        println!(
                            "{history},{count},{part:?},{name},{middle:.4},{:.4},{:.4},{difference:+.4}",
                            times[0], times[times.len() - 1],
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
