//! Times the attention of the ten blocks for a chunk of a prompt. It needs no model.
//!
//!     cargo run --release --example prompt_attention_time -- [rounds] [alike] [arms] [history ...]
//!
//! `arms` is `all`, or the numbers of some with commas between them. The first two
//! always run.
//!
//! A chunk has 2,048 rows and ends at the history. Each part runs in the order of a
//! chunk: all of its rows in one block, and then the next block. `Score` has the
//! scores of the blocks of tokens, `Choose` the scores and the lists, and `Whole`
//! the store, the choice and the attention. So the lists cost `Choose` less `Score`,
//! and the attention costs `Whole` less `Choose` and `Store`. With a history of 2,048
//! tokens every row reads all of it, and there is nothing to choose.
//!
//! The keys are made up, so how much the lists of neighboring rows have in common is
//! too. `alike`, from 0 to 1, is the part of the index queries that all rows share.
//! The last column has the blocks of a joined list, to compare with a real prompt.
//!
//! Every visit is one unmeasured command and the median of three. Every round visits
//! all the arms, forwards and then backwards. The first arm runs twice in a round, and
//! the difference of the two is the noise.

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
    use lwie_qwen4_metal::attention::choice::{Choice, Scoring, Seen};
    use lwie_qwen4_metal::attention::{
        rotation, Cache, ATTENDED, BLOCKS, INDEX_QUERY_WIDTH, INDEX_WIDTH, KEY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH,
    };
    use lwie_qwen4_metal::metal::{Device, View};
    use lwie_qwen4_metal::prompt::attention::{Attention, Chunk, Memory};
    use lwie_qwen4_metal::prompt::ATTENTION_BATCH;
    use std::error::Error;
    use std::io;

    /// Rows of a chunk.
    const ROWS: usize = 2048;
    const FLOAT: usize = 4;
    const HISTORIES: [usize; 4] = [4_098, 32_000, 100_000, 129_000];

    /// How the blocks are scored, the rows that share a list, and the tokens in a run of
    /// stored values. The store writes runs of 32. The reads in runs of 4 take codes of
    /// other places, which the time does not depend on.
    /// Tiles without stored scores have the macros of their kernels.
    type Arm = (&'static str, Scoring, usize, usize, Option<&'static [(&'static str, i64)]>);
    const ARMS: [Arm; 16] = [
        ("near apart in fours", Scoring::Near, 0, 4, None),
        ("near apart in fours again", Scoring::Near, 0, 4, None),
        ("near apart", Scoring::Near, 0, 32, None),
        ("exact apart", Scoring::Exact, 0, 32, None),
        ("near with lists of 1", Scoring::Near, 1, 32, None),
        ("near with lists of 2", Scoring::Near, 2, 32, None),
        ("near with lists of 4", Scoring::Near, 4, 32, None),
        ("near with lists of 4 in fours", Scoring::Near, 4, 4, None),
        ("tiles of 1", Scoring::Near, 0, 4, Some(&[])),
        ("tiles of 2", Scoring::Near, 2, 4, Some(&[])),
        ("tiles of 4", Scoring::Near, 4, 4, Some(&[])),
        ("tiles of 1 with turns of the heads", Scoring::Near, 0, 4, Some(&[("SIDES_APART", 0)])),
        ("tiles of 4 with turns of the heads", Scoring::Near, 4, 4, Some(&[("SIDES_APART", 0)])),
        ("tiles of 1 without values", Scoring::Near, 0, 4, Some(&[("ADDS", 0)])),
        ("tiles of 2 without values", Scoring::Near, 2, 4, Some(&[("ADDS", 0)])),
        ("tiles of 4 without values", Scoring::Near, 4, 4, Some(&[("ADDS", 0)])),
    ];

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Part {
        Store,
        Score,
        Choose,
        Whole,
    }

    fn noise(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count).map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / (1 << 23) as f32 - 1.0
        }).collect()
    }

    fn median(values: &mut [f64]) -> f64 {
        values.sort_by(f64::total_cmp);
        (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
    }

    struct Bench {
        device: Device,
        /// `Memory` in its order.
        views: [View; 10],
        rotations: View,
        norms: [View; 3],
    }

    /// The history, and the kernels of an arm that read it.
    struct Read<'a> {
        cache: &'a Cache,
        extents: &'a [View],
        addresses: &'a View,
        attention: &'a Attention,
        choice: &'a Choice,
    }

    impl Bench {
        fn new(alike: f32) -> io::Result<Self> {
            let device = Device::open()?;
            let common = noise(99, INDEX_QUERY_WIDTH);
            let queries: Vec<_> = noise(5, ROWS * INDEX_QUERY_WIDTH).iter().zip(common.iter().cycle())
                .map(|(own, common)| own * (1.0 - alike) + common * alike).collect();
            let row = |seed, width: usize| device.buffer_of(&noise(seed, ROWS * width)).map(|buffer| buffer.whole());
            let empty = |bytes| device.buffer(bytes).map(|buffer| buffer.whole());
            let ones = device.buffer_of(&[1.0_f32; 256])?.whole();
            Ok(Self {
                views: [
                    row(1, QUERY_WIDTH)?, row(2, KEY_WIDTH)?, row(3, KEY_WIDTH)?, row(4, INDEX_WIDTH)?, device.buffer_of(&queries)?.whole(),
                    empty(ROWS * OUTPUT_WIDTH * FLOAT)?, empty(ROWS * OUTPUT_WIDTH * 2)?,
                    empty(ATTENTION_BATCH / 3 * 2)?, empty(ATTENTION_BATCH / 3)?, empty(ROWS * OUTPUT_WIDTH * 2)?,
                ],
                rotations: empty((ROWS + 4).next_power_of_two() * 64 * FLOAT)?,
                norms: [ones.clone(), ones.clone(), ones],
                device,
            })
        }

        /// Puts the rotations of a chunk and of the three tokens before it in their places.
        fn turn(&self, attention: &Attention, position: usize) {
            for position in position.saturating_sub(3)..position + ROWS {
                // SAFETY: every command has ended.
                unsafe { self.rotations.write(position % attention.ring() * 64, &rotation(position as u32)) };
            }
        }

        /// Runs a part for the chunk from `position` on in all blocks. Gives its time in ms.
        fn run(&self, read: &Read<'_>, position: usize, part: Part) -> io::Result<f64> {
            let [queries, keys, values, index_keys, index_queries, rotated, rounded, scores, entry_weights, attended] = &self.views;
            let memory = Memory { queries, keys, values, index_keys, index_queries, rotated, rounded, scores, entry_weights, attended };
            let Read { cache, extents, addresses, attention, choice } = *read;
            let mut command = self.device.command()?;
            for block in 0..BLOCKS {
                let chunk = Chunk {
                    cache, choice, extents, addresses, rotations: &self.rotations, memory, block, position, rows: ROWS,
                    norms: &self.norms, index_query_norm: &self.norms[0],
                };
                match part {
                    Part::Store => attention.store(&mut command, &chunk)?,
                    Part::Score => self.score(&mut command, &chunk, attention.ring())?,
                    Part::Choose => attention.choose(&mut command, &chunk, 0..ROWS, &|_, _| Ok(()))?,
                    Part::Whole => attention.encode(&mut command, &chunk, true, &|_, _| Ok(()))?,
                }
                command.barrier();
            }
            let times = command.commit().wait()?;
            Ok((times.end - times.start) * 1e3)
        }

        /// The scores alone, for the same rows at once as `Attention::choose`.
        fn score(&self, command: &mut lwie_qwen4_metal::metal::Command, chunk: &Chunk<'_>, ring: usize) -> io::Result<()> {
            let mut first = 0;
            while first < ROWS {
                let start = chunk.position + first;
                let rows = (ROWS - first).min(chunk.choice.prompt_rows(chunk.position + ROWS)).min(ring - start % ring);
                let rotations = chunk.rotations.part(start % ring * 64 * FLOAT, rows * 64 * FLOAT)?;
                let width = INDEX_QUERY_WIDTH * FLOAT;
                let queries = chunk.memory.index_queries.part(first * width, rows * width)?;
                let seen = Seen::Prompt { first: start as u32, rows, rotations: &rotations };
                chunk.choice.score(command, chunk.cache, chunk.block, seen, &queries, [chunk.index_query_norm, &chunk.norms[2]])?;
                command.barrier();
                first += rows;
            }
            Ok(())
        }
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let mut arguments = std::env::args().skip(1);
        let rounds: usize = arguments.next().map_or(Ok(3), |rounds| rounds.parse())?;
        let alike: f32 = arguments.next().map_or(Ok(0.5), |alike| alike.parse())?;
        let some = arguments.next().filter(|arms| arms != "all");
        let some = some.map(|arms| arms.split(',').map(str::parse).collect::<Result<Vec<usize>, _>>()).transpose()?;
        let mut histories = arguments.map(|history| history.parse()).collect::<Result<Vec<usize>, _>>()?;
        if histories.is_empty() {
            histories.extend(HISTORIES);
        }
        if histories.iter().any(|&history| history != ROWS && history < ATTENDED as usize + ROWS - 1) {
            return Err("Every row of the chunk has to choose its blocks, or none: a history has 2,048 tokens, or 4,098 and more".into());
        }
        let bench = Bench::new(alike)?;
        println!("{}", bench.device.name());
        let mut arms = ARMS.into_iter().map(|(_, scoring, together, run, tiles)| {
            let mut attention = Attention::with_values_in(&bench.device, ROWS, together, run)?;
            if let Some(macros) = tiles {
                attention = attention.with_tiles_of(&bench.device, macros)?;
            }
            Ok((attention, Choice::new(&bench.device)?.always(scoring)))
        }).collect::<io::Result<Vec<_>>>()?;
        println!("history,part,arm,median ms,lowest,highest,median difference from the first arm,lowest,highest,blocks of a list");
        for history in histories {
            let mut cache = Cache::new(&bench.device)?;
            let extents = cache.reserve(&bench.device, history as u64)?;
            let addresses = extents.iter().map(View::address).collect::<io::Result<Vec<_>>>()?;
            let addresses = bench.device.buffer_of(&addresses)?.whole();
            let seen = Seen::Prompt { first: history as u32 - 1, rows: 1, rotations: &bench.rotations };
            arms.iter_mut().try_for_each(|(_, choice)| choice.prepare(&bench.device, seen))?;
            let read = |arm: usize| Read { cache: &cache, extents: &extents, addresses: &addresses, attention: &arms[arm].0, choice: &arms[arm].1 };
            // The chunks have the same products. The rotations still give each block of
            // tokens a key of its own.
            for first in (0..history - ROWS).step_by(ROWS).chain([history - ROWS]) {
                bench.turn(&arms[0].0, first);
                bench.run(&read(0), first, Part::Store)?;
            }
            let first = history - ROWS;
            let chooses = first > 0;
            if chooses {
                bench.run(&read(0), first, Part::Score)?;
                // SAFETY: every command has ended.
                let scores = unsafe { arms[0].1.scored(0, first / 4) };
                assert!(scores.iter().any(|&score| score != scores[0]), "the history has no index keys");
            }
            for part in [Part::Store, Part::Score, Part::Choose, Part::Whole] {
                if !chooses && matches!(part, Part::Score | Part::Choose) {
                    continue;
                }
                // The lists of an arm do not depend on the rows that share them.
                let runs: Vec<_> = (0..ARMS.len())
                    .filter(|&arm| arm < 2 || (part == Part::Whole && some.as_ref().is_none_or(|some| some.contains(&arm)))).collect();
                let mut found = vec![Vec::new(); runs.len()];
                // SAFETY: every command has ended.
                let earlier: Vec<_> = runs.iter().map(|&arm| unsafe { arms[arm].0.joined() }).collect();
                for _ in 0..rounds {
                    for run in (0..runs.len()).chain((0..runs.len()).rev()) {
                        let read = read(runs[run]);
                        bench.run(&read, first, part)?;
                        let mut times = [0; 3].map(|_| bench.run(&read, first, part)).into_iter().collect::<io::Result<Vec<_>>>()?;
                        found[run].push(median(&mut times));
                    }
                }
                let base = found[0].clone();
                for ((times, &arm), earlier) in found.iter_mut().zip(&runs).zip(&earlier) {
                    let mut differences: Vec<_> = times.iter().zip(&base).map(|(time, base)| time - base).collect();
                    let (difference, middle) = (median(&mut differences), median(times));
                    // SAFETY: every command has ended.
                    let joined = unsafe { arms[arm].0.joined() };
                    let [sets, blocks]: [u32; 2] = std::array::from_fn(|count| joined[count].wrapping_sub(earlier[count]));
                    println!(
                        "{history},{part:?},{},{middle:.3},{:.3},{:.3},{difference:+.3},{:+.3},{:+.3},{:.0}",
                        ARMS[arm].0, times[0], times[times.len() - 1], differences[0], differences[differences.len() - 1],
                        f64::from(blocks) / f64::from(sets.max(1)),
                    );
                }
            }
        }
        Ok(())
    }
}
