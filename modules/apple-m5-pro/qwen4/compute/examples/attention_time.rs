//! Times the attention of the ten blocks over a synthetic history. It needs no model.
//!
//!     cargo run --release --example attention_time -- [choice] [rounds] [history ...]
//!
//! Past 2,051 tokens a row chooses 512 blocks of tokens, and the parts of the
//! choice are timed too, or only they with `choice`. Without histories it takes those up to 2,000
//! tokens.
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
    use lwie_qwen4_metal::attention::choice::{chooses, Choice, Scoring, Seen};
    use lwie_qwen4_metal::attention::{
        Cache, Form, Kernels, Products, Rows, Step, BLOCKS, INDEX_QUERY_WIDTH, INDEX_WIDTH,
        KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS,
    };
    use lwie_qwen4_metal::metal::{Buffer, Device, Pipeline, View};
    use std::{error::Error, io};

    /// A name, the macros of the kernels and their form.
    type Arm = (&'static str, &'static [(&'static str, i64)], Form);
    const ARMS: [Arm; 15] = [
        ("registers 1", &[], Form::Registers { heads: 1 }),
        ("registers 1 again", &[], Form::Registers { heads: 1 }),
        ("registers 2", &[], Form::Registers { heads: 2 }),
        ("units 1", &[], Form::Units { parts: 1 }),
        ("units 2", &[], Form::Units { parts: 2 }),
        ("units 4", &[], Form::Units { parts: 4 }),
        ("units 8", &[], Form::Units { parts: 8 }),
        (
            "runs of 64 blocks",
            &[("RUN_BLOCKS", 64)],
            Form::Registers { heads: 1 },
        ),
        (
            "runs of 128 blocks",
            &[("RUN_BLOCKS", 128)],
            Form::Registers { heads: 1 },
        ),
        (
            "runs of 256 blocks",
            &[("RUN_BLOCKS", 256)],
            Form::Registers { heads: 1 },
        ),
        (
            "runs of 512 blocks",
            &[("RUN_BLOCKS", 512)],
            Form::Registers { heads: 1 },
        ),
        ("near", &[("NEAR", 1)], Form::Registers { heads: 1 }),
        (
            "near by 64 rows",
            &[("NEAR", 1), ("NEAR_ROWS", 64)],
            Form::Registers { heads: 1 },
        ),
        (
            "sums crossed in registers",
            &[("CROSSED", 0)],
            Form::Registers { heads: 1 },
        ),
        (
            "four scorers",
            &[("SCORERS", 4)],
            Form::Registers { heads: 1 },
        ),
    ];
    /// The macros that change the scores. Arms with them time that part alone, but
    /// for `NEAR`, which takes the near scores of the matrix units.
    const SCORING: [&str; 5] = ["SCORERS", "RUN_BLOCKS", "CROSSED", "NEAR", "NEAR_ROWS"];
    /// Rows of a prompt that choose their blocks together.
    const PROMPT: usize = 64;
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
        /// The scores of the blocks, past 2,051 tokens.
        Score,
        Select,
        /// The scores for the last `PROMPT` tokens of the history, as rows of a prompt.
        PromptScore,
        PromptSelect,
        Attend,
        /// The commit of a path that moves its rows, once for all blocks.
        Keep,
        /// Nothing but the wait for the read before, which every time holds.
        Empty,
    }
    const PARTS: [Part; 9] = [
        Part::Both,
        Part::Store,
        Part::Score,
        Part::Select,
        Part::PromptScore,
        Part::PromptSelect,
        Part::Attend,
        Part::Keep,
        Part::Empty,
    ];

    fn has(macros: &[(&str, i64)], name: &str) -> bool {
        macros.iter().any(|(given, _)| *given == name)
    }

    /// Whether a part of a pass runs other work in this arm than in the first one.
    fn differs((_, macros, form): &Arm, part: Part, rows: &Rows) -> bool {
        let has = |name| has(macros, name);
        match (part, form) {
            (Part::Score | Part::PromptScore, _) => SCORING.into_iter().any(has),
            (Part::Select | Part::PromptSelect | Part::Keep | Part::Empty, _) => false,
            (Part::Both, _) if has("NEAR") => !has("NEAR_ROWS") && chooses(rows),
            _ if SCORING.into_iter().any(has) => false,
            // The order of the queries.
            (Part::Store, _) => *form == Form::Units { parts: 1 },
            (_, Form::Units { parts }) => parts * rows.count() <= PARTED,
            _ => true,
        }
    }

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
        index_queries: Buffer,
        /// Values in place of the rotations of a prompt.
        turns: Buffer,
        norm: Buffer,
        queries: Buffer,
        output: Buffer,
    }

    fn noise(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1 << 23) as f32 - 1.0
            })
            .collect()
    }

    impl Bench {
        fn new() -> io::Result<Self> {
            let device = Device::open()?;
            println!("{}", device.name());
            let row = |seed, width: usize| device.buffer_of(&noise(seed, ROWS * width));
            Ok(Self {
                flush: device.library(FLUSH, &[])?.pipeline("flush", 32)?,
                after: device.library(FLUSH, &[])?.pipeline("after", 32)?,
                flushed: [
                    device.buffer(FLUSH_BYTES)?,
                    device.buffer(128)?,
                    device.buffer(128)?,
                ],
                products: [row(1, QUERY_WIDTH)?, row(2, KEY_WIDTH)?, row(3, KEY_WIDTH)?],
                index_queries: device.buffer_of(&noise(4, PROMPT * INDEX_QUERY_WIDTH))?,
                turns: device.buffer_of(&noise(6, PROMPT * 64))?,
                norm: device.buffer_of(&[1.0_f32; 256])?,
                queries: device.buffer(ROWS * OUTPUT_WIDTH * 4)?,
                output: device.buffer(ROWS * OUTPUT_WIDTH * 4)?,
                device,
            })
        }

        /// Runs a part in all blocks, each after the one before, and gives its time in
        /// ms. A command before it reads 256 MB, so the caches hold nothing of the
        /// history and the GPU is at speed. The time starts when that read has ended.
        fn run(
            &self,
            (kernels, choice): &(Kernels, Choice),
            cache: &Cache,
            rows: &Rows,
            part: Part,
        ) -> io::Result<f64> {
            let [bytes, read, copy] = self.flushed.each_ref().map(Buffer::whole);
            let mut command = self.device.command()?;
            command.dispatch::<u32>(
                &self.flush,
                &[&bytes, &read],
                &[],
                FLUSH_BYTES / (2048 * 32 * 16),
            );
            let flush = command.commit();
            let views: [View; 3] = self.products.each_ref().map(Buffer::whole);
            let products = Products {
                queries: &views[0],
                keys: &views[1],
                values: &views[2],
            };
            let (norm, queries, output) =
                (self.norm.whole(), self.queries.whole(), self.output.whole());
            let (turns, index_queries) = (self.turns.whole(), self.index_queries.whole());
            let prompt = matches!(part, Part::PromptScore | Part::PromptSelect);
            let seen = if prompt {
                prompt_of(rows, &turns)
            } else {
                Seen::Pass(rows)
            };
            let mut command = self.device.command()?;
            command.dispatch::<u32>(&self.after, &[&read, &copy], &[], 1);
            command.barrier();
            if part == Part::Keep {
                kernels.keep(&mut command, cache, rows, rows.count() - 1);
            }
            for block in 0..BLOCKS {
                let step = Step {
                    cache,
                    block,
                    rows,
                    products,
                    queries: &queries,
                };
                if matches!(part, Part::Both | Part::Store) {
                    kernels.store(&mut command, &step, [&norm; 3])?;
                }
                // The scores need nothing that the store writes.
                if chooses(rows) && matches!(part, Part::Both | Part::Score | Part::PromptScore) {
                    choice.score(&mut command, cache, block, seen, &index_queries, [&norm; 2])?;
                }
                command.barrier();
                if chooses(rows) && matches!(part, Part::Both | Part::Select | Part::PromptSelect) {
                    choice.select(&mut command, cache, block, seen);
                    command.barrier();
                }
                if matches!(part, Part::Both | Part::Attend) {
                    if chooses(rows) {
                        choice.attend(kernels, &mut command, &step, &output);
                    } else {
                        kernels.attend(&mut command, &step, &output);
                    }
                    command.barrier();
                }
            }
            let times = command.commit().wait()?;
            Ok((times.end - times.start.max(flush.wait()?.end)) * 1e3)
        }

        fn visit(
            &self,
            kernels: &(Kernels, Choice),
            cache: &Cache,
            rows: &Rows,
            part: Part,
        ) -> io::Result<f64> {
            self.run(kernels, cache, rows, part)?;
            let times = [0; 3].map(|_| self.run(kernels, cache, rows, part));
            let mut found = times.into_iter().collect::<io::Result<Vec<_>>>()?;
            Ok(median(&mut found))
        }
    }

    /// The last tokens of the history as rows of a prompt.
    fn prompt_of<'a>(rows: &Rows, rotations: &'a View) -> Seen<'a> {
        Seen::Prompt {
            first: rows.committed() - PROMPT as u32,
            rows: PROMPT,
            rotations,
        }
    }

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let mut arguments = std::env::args().skip(1).peekable();
        // `choice` before the rounds times the choice alone, and all parts in the first arm.
        let choosing = arguments.next_if_eq("choice").is_some();
        let rounds: usize = arguments.next().map_or(Ok(6), |rounds| rounds.parse())?;
        let mut histories = arguments
            .map(|history| history.parse())
            .collect::<Result<Vec<u32>, _>>()?;
        if histories.is_empty() {
            histories.extend(HISTORIES);
        }
        let bench = Bench::new()?;
        let mut all = ARMS
            .iter()
            .map(|&(_, macros, form)| {
                Ok((
                    Kernels::compile(&bench.device, macros)?.always(form),
                    Choice::compile(&bench.device, macros)?.always(if has(macros, "NEAR") {
                        Scoring::Near
                    } else {
                        Scoring::Exact
                    }),
                ))
            })
            .collect::<io::Result<Vec<_>>>()?;
        println!("history,rows,part,arm,median ms,lowest,highest,median difference from the first arm,lowest,highest,chosen");
        for history in histories {
            let mut cache = Cache::new(&bench.device)?;
            for block in 0..BLOCKS {
                // Every pass reads these raw index keys. The rotation by position still
                // gives each block of tokens its own key.
                // SAFETY: no command uses the new cache yet.
                unsafe {
                    cache
                        .index_rows(block)?
                        .write(0, &noise(5 + block as u64, ROWS * INDEX_WIDTH))
                };
            }
            for start in (0..history).step_by(ROWS) {
                let rows = Rows::chain(start, ROWS.min((history - start) as usize));
                cache.prepare(&bench.device, &rows)?;
                bench.run(&all[0], &cache, &rows, Part::Store)?;
                // Moves the index keys of the complete blocks to the extents. Without them
                // every score of the choice is zero.
                bench.run(&all[0], &cache, &rows, Part::Keep)?;
            }
            for count in COUNTS {
                // Two rows follow the history, so a kept path moves its rows.
                let parents: Vec<_> = (0..count)
                    .map(|row| row.checked_sub(1).filter(|&parent| parent > 0))
                    .collect();
                let rows = Rows::new(history, &parents);
                cache.prepare(&bench.device, &rows)?;
                if chooses(&rows) {
                    for (_, choice) in &mut all {
                        choice.prepare(&bench.device, Seen::Pass(&rows))?;
                        choice.prepare(&bench.device, prompt_of(&rows, &bench.turns.whole()))?;
                    }
                    // Each arm lists the same blocks before the attention is timed alone.
                    for part in [
                        Part::PromptScore,
                        Part::PromptSelect,
                        Part::Score,
                        Part::Select,
                    ] {
                        all.iter()
                            .try_for_each(|arm| bench.run(arm, &cache, &rows, part).map(drop))?;
                    }
                    // The work after the scores depends on them, so they must not all be equal.
                    // SAFETY: every command has ended.
                    let scores = unsafe { all[0].1.scored(0, history as usize / 4) };
                    assert!(
                        scores.iter().any(|&score| score != scores[0]),
                        "the history has no index keys"
                    );
                }
                let best = Form::new(&rows);
                let apart = |part| match part {
                    Part::Store | Part::Attend | Part::Keep if choosing => false,
                    Part::Both => true,
                    Part::Score | Part::Select => chooses(&rows),
                    // They do not depend on the rows of the pass.
                    Part::PromptScore | Part::PromptSelect => chooses(&rows) && count == COUNTS[0],
                    _ => history == APART || chooses(&rows),
                };
                for part in PARTS.into_iter().filter(|&part| apart(part)) {
                    let arms: Vec<_> = ARMS
                        .iter()
                        .zip(&all)
                        .enumerate()
                        .filter(|(index, (arm, _))| {
                            *index < 2
                                || (differs(arm, part, &rows)
                                    && !(choosing && part == Part::Both && !has(arm.1, "NEAR")))
                        })
                        .map(|(_, arm)| arm)
                        .collect();
                    let mut found = vec![Vec::new(); arms.len()];
                    for _ in 0..rounds {
                        for arm in (0..arms.len()).chain((0..arms.len()).rev()) {
                            found[arm].push(bench.visit(arms[arm].1, &cache, &rows, part)?);
                        }
                    }
                    let first = found[0].clone();
                    for (times, ((name, macros, form), _)) in found.iter_mut().zip(&arms) {
                        let mut differences: Vec<_> = times
                            .iter()
                            .zip(&first)
                            .map(|(time, first)| time - first)
                            .collect();
                        let difference = median(&mut differences);
                        let middle = median(times);
                        println!(
                            "{history},{count},{part:?},{name},{middle:.4},{:.4},{:.4},{difference:+.4},{:+.4},{:+.4},{}",
                            times[0], times[times.len() - 1], differences[0], differences[differences.len() - 1],
                            if *form == best && macros.is_empty() { "chosen" } else { "" },
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
