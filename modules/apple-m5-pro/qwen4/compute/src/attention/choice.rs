//! The choice of 512 blocks of tokens past [`ATTENDED`] tokens, and the attention
//! over them.
//!
//! `../../../attention.md` holds the design. For a pass with a row that sees more
//! than `ATTENDED` tokens, this order replaces step 3 of the module's:
//!
//! 1. The products, with that of the index queries.
//! 2. `Kernels::store`, and `Choice::score` beside it with no barrier between them.
//! 3. `Choice::select` lists each row's blocks.
//! 4. `Choice::attend` reads them.
//!
//! The rows of the pass that see fewer tokens take the same way and give the same
//! bits as `Kernels::attend` in registers.

use super::device::{
    constants, in_largest_groups, Cache, Kernels, Step, FLOAT, OPEN_BYTES, SOURCE as ATTENTION,
};
use super::{Rows, ATTENDED, BLOCKS, INDEX_QUERY_WIDTH, ROWS};
use crate::memory::EXTENT_TOKENS;
use crate::metal::{Command, Device, Pipeline, Pool, View, HARDWARE};
use std::io;

const SOURCE: &str = include_str!("choice.metal");
const UNITS: &str = include_str!("choice_units.metal");
const SIFT: &str = include_str!("choice_sift.metal");

/// Tokens in a block of the index.
const POOL: u32 = 4;
/// Complete blocks that a row attends to.
const BUDGET: usize = 512;
/// Places of a row's list: its blocks and the one after the last complete one.
pub(crate) const LIST: usize = 520;
/// Rows that a group of `lwie_choice_score_own` takes.
const OWN_ROWS: usize = 8;
/// Blocks that a group of `lwie_choice_near` scores.
const NEAR_RUN: usize = 256;
/// Blocks that share a pair of peaks.
const NEIGHBORS: usize = 8;
/// The least rows of a prompt that one call takes, and the most.
const PROMPT_ROWS: [usize; 2] = [64, 512];
/// Bytes for the scores of the rows of one call, unless the least rows take more.
const PROMPT_SCORES: usize = 8 << 20;
/// Complete blocks of the longest history that the near scores take.
const NEAR_BLOCKS: u32 = 32_768;

/// The rows whose blocks are chosen.
#[derive(Debug, Clone, Copy)]
pub enum Seen<'a> {
    /// A pass. `store` for the same rows runs before `select` or beside `score`.
    Pass(&'a Rows),
    /// Rows of a prompt that follow each other from `first` on, at most
    /// `Choice::prompt_rows`. The extents hold the index keys of all the blocks that end
    /// in them. Scoring waits only for commands that write what it binds, so what
    /// stores a prompt's index keys has to write the raw keys of the open block of
    /// four too, as `Kernels::keep` does. In one command, a barrier is enough.
    /// `rotations` has 32 cosines and then 32 sines for each row.
    Prompt {
        first: u32,
        rows: usize,
        rotations: &'a View,
    },
}

impl Seen<'_> {
    fn count(&self) -> usize {
        match self {
            Self::Pass(rows) => rows.count(),
            Self::Prompt { rows, .. } => *rows,
        }
    }

    fn longest(&self) -> u32 {
        match self {
            Self::Pass(rows) => rows.longest(),
            Self::Prompt { first, rows, .. } => first + *rows as u32,
        }
    }

    /// Blocks whose keys the extents hold.
    fn stored(&self) -> u32 {
        match self {
            Self::Pass(rows) => rows.committed() / POOL,
            Self::Prompt { .. } => self.longest() / POOL,
        }
    }
}

/// Rows of one product of the sifted scores in a pass of no more rows.
const FEW: usize = 4;

/// How the blocks are scored. Every way chooses the same ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scoring {
    /// Every score is exact.
    Exact,
    /// Near scores in the matrix units, and exact ones for the blocks that they
    /// leave open. Only where the GPU has the matrix units.
    Near,
    /// The same with FP16 queries, and the choice reads only the scores of the blocks
    /// that can be among the best (`choice_sift.metal`).
    Sifted,
}

/// The kernels of `Scoring::Near` and `Scoring::Sifted`, and what they pass on.
#[derive(Debug)]
struct Near {
    /// The kernels that round the queries, score and settle, for each of the two ways.
    kernels: [[Pipeline; 3]; 2],
    /// `lwie_sift_near` with products of `FEW` rows, for passes of no more.
    few: Option<Pipeline>,
    /// Blocks that share a peak in `Scoring::Sifted`.
    beside: usize,
    /// Rows for one group of `near`.
    rows: usize,
    memory: Option<NearMemory>,
}

#[derive(Debug)]
struct NearMemory {
    /// The queries of each row, as they are and rounded.
    exact: View,
    rounded: View,
    /// The bound of each row's near scores for a key of length one.
    bounds: View,
    /// The length of each key. `Scoring::Sifted` keeps the longest one alone.
    sizes: View,
    /// The highest of the highest possible scores of `NEIGHBORS` blocks, and the highest
    /// of their lowest ones. For `Scoring::Sifted`, the highest score of `beside` blocks,
    /// and after those of a row as many places for its list.
    peaks: View,
}

impl NearMemory {
    /// Bytes of each part for some rows with `stride` scores each. A shorter history
    /// has more rows at once, `most` of them.
    fn sizes(most: usize, rows: usize, stride: usize, beside: usize) -> [usize; 5] {
        let queries = most * INDEX_QUERY_WIDTH;
        [
            queries * FLOAT,
            queries * size_of::<u16>(),
            most * FLOAT,
            stride * FLOAT,
            rows * stride / NEIGHBORS.min(beside) * 2 * FLOAT,
        ]
    }

    fn all(&self) -> [&View; 5] {
        [
            &self.exact,
            &self.rounded,
            &self.bounds,
            &self.sizes,
            &self.peaks,
        ]
    }
}

/// The kernels and what they write for the rows of one block. The blocks of a
/// pass run one after the other, so they share it.
#[derive(Debug)]
pub struct Choice {
    /// Scores stored blocks for one row, and for rows by two.
    score: [Pipeline; 2],
    /// Scores the blocks that a pass completes.
    own: Pipeline,
    select: Pipeline,
    near: Option<Near>,
    /// Without one, a pass takes the way that costs it less, and a prompt exact scores.
    scoring: Option<Scoring>,
    /// Blocks in one group of `score`, if not by the length of the history.
    run: Option<usize>,
    scores: Option<View>,
    /// Places for the scores of a row.
    stride: usize,
    lists: View,
}

impl Choice {
    pub fn new(device: &Device) -> io::Result<Self> {
        Self::compile(device, &[])
    }

    /// With the macros that the two sources list, and `RUN_BLOCKS` for the blocks of
    /// one group: 64, 128, 256 or 512. A GPU that refuses groups of
    /// 1,024 threads gets smaller ones, as in `Kernels::compile`.
    pub fn compile(device: &Device, macros: &[(&str, i64)]) -> io::Result<Self> {
        let value = |name| {
            macros
                .iter()
                .find(|(known, _)| *known == name)
                .map(|(_, value)| *value as usize)
        };
        let scorers = value("SCORERS").unwrap_or(8);
        let source = format!("{ATTENTION}\n{SOURCE}");
        // Equal scores have to be equal bits, and the reference states their sums.
        // GitHub's virtual M1 reads the last sums of a turn before they are written, in
        // spite of the barrier of the SIMD group. Only the M5 Pro is tested to keep it.
        let crossed = value("CROSSED").unwrap_or(usize::from(device.name() == HARDWARE)) as i64;
        let holding = |held| {
            let own = [("HELD", held), ("CROSSED", crossed)];
            let macros: Vec<_> = macros
                .iter()
                .copied()
                .filter(|(name, _)| *name != "CROSSED")
                .chain(own)
                .collect();
            device
                .safe_library(&source, &macros)?
                .pipeline("lwie_choice_score", 32 * scorers)
        };
        let near = if device.name() == HARDWARE {
            let library = device.safe_library(&format!("{source}\n{UNITS}\n{SIFT}"), macros)?;
            // Blocks that a group of `lwie_sift_near` scores.
            let run = 1024 / value("SET").unwrap_or(8);
            let three = |names: [&str; 3], run: usize| -> io::Result<[Pipeline; 3]> {
                let [queries, near, settle] = names;
                Ok([
                    library.pipeline(queries, 128)?,
                    library.pipeline(near, run)?,
                    library.pipeline(settle, 256)?,
                ])
            };
            let few = match value("SET") {
                None => {
                    let own: Vec<_> = macros
                        .iter()
                        .copied()
                        .chain([("SET", FEW as i64)])
                        .collect();
                    Some(
                        device
                            .safe_library(&format!("{source}\n{UNITS}\n{SIFT}"), &own)?
                            .pipeline("lwie_sift_near", 1024 / FEW)?,
                    )
                }
                Some(_) => None,
            };
            Some(Near {
                few,
                kernels: [
                    three(
                        [
                            "lwie_choice_queries",
                            "lwie_choice_near",
                            "lwie_choice_settle",
                        ],
                        NEAR_RUN,
                    )?,
                    three(
                        ["lwie_sift_queries", "lwie_sift_near", "lwie_sift_settle"],
                        run,
                    )?,
                ],
                beside: value("BESIDE").unwrap_or(8),
                rows: value("NEAR_ROWS").unwrap_or(16),
                memory: None,
            })
        } else {
            None
        };
        Ok(Self {
            near,
            scoring: None,
            score: [holding(1)?, holding(2)?],
            own: device
                .safe_library(&source, macros)?
                .pipeline("lwie_choice_score_own", 32 * scorers)?,
            select: in_largest_groups("COUNTERS", macros, |macros, threads| {
                device
                    .safe_library(&source, macros)?
                    .pipeline("lwie_choice_select", threads)
            })?,
            run: value("RUN_BLOCKS"),
            scores: None,
            stride: 0,
            lists: device
                .buffer(PROMPT_ROWS[1] * LIST * size_of::<u16>())?
                .whole(),
        })
    }

    /// Scores every pass in one way. Panics on the matrix units of a GPU without them.
    #[must_use]
    pub fn always(mut self, scoring: Scoring) -> Self {
        self.set_scoring(Some(scoring));
        self
    }

    /// As `always`, from the next `prepare` on. `None` leaves it to each pass.
    pub fn set_scoring(&mut self, scoring: Option<Scoring>) {
        assert!(
            matches!(scoring, None | Some(Scoring::Exact)) || self.near.is_some(),
            "This GPU has no matrix units"
        );
        self.scoring = scoring;
    }

    /// The most rows of a prompt that `score` takes at once if the last one sees no
    /// more than `longest` tokens. A shorter history leaves room for more rows.
    pub fn prompt_rows(&self, longest: usize) -> usize {
        Self::rows_in(self.scores().length(), Self::places(longest))
    }

    fn rows_in(bytes: usize, stride: usize) -> usize {
        let [least, most] = PROMPT_ROWS;
        (bytes / FLOAT / stride / least * least).clamp(least, most)
    }

    /// SIMD groups in one group of `select`.
    pub fn simds(&self) -> i64 {
        self.select.threads() as i64 / 32
    }

    /// Makes room for the scores of the rows. It grows by whole extents.
    pub fn prepare(&mut self, device: &Device, seen: Seen<'_>) -> io::Result<()> {
        self.prepare_in(&Pool::of(device), seen)
    }

    /// As `prepare`, with memory of a pool. `release` comes before its end.
    pub(crate) fn prepare_in(&mut self, pool: &Pool<'_>, seen: Seen<'_>) -> io::Result<()> {
        let stride = Self::places(seen.longest() as usize).max(self.stride);
        let (most, rows) = match seen {
            Seen::Pass(_) => (ROWS, ROWS),
            Seen::Prompt { .. } => (PROMPT_ROWS[1], Self::rows_in(PROMPT_SCORES, stride)),
        };
        let bytes = rows * stride * FLOAT;
        if self
            .scores
            .as_ref()
            .is_none_or(|scores| scores.length() < bytes)
        {
            // The old buffer goes back first. A command that still runs holds its own reference.
            self.scores = None;
            self.scores = Some(pool.view(bytes)?);
        }
        // The rows of a later pass can take the other way, so all passes have the memory.
        let needed = match self.scoring {
            None => matches!(seen, Seen::Pass(_)),
            Some(scoring) => scoring != Scoring::Exact,
        };
        if let (true, Some(near)) = (needed, &mut self.near) {
            let sizes = NearMemory::sizes(most, rows, stride, near.beside);
            if near.memory.as_ref().is_none_or(|memory| {
                memory
                    .all()
                    .into_iter()
                    .zip(sizes)
                    .any(|(part, size)| part.length() < size)
            }) {
                near.memory = None;
                let [exact, rounded, bounds, sizes, peaks] = sizes.map(|size| pool.view(size));
                near.memory = Some(NearMemory {
                    exact: exact?,
                    rounded: rounded?,
                    bounds: bounds?,
                    sizes: sizes?,
                    peaks: peaks?,
                });
            }
        }
        self.stride = stride;
        Ok(())
    }

    /// Bytes that `prepare` takes for rows of a prompt that ends at `longest` tokens.
    pub fn prompt_bytes(&self, longest: usize) -> usize {
        let places = Self::places(longest);
        let rows = Self::rows_in(PROMPT_SCORES, places);
        let near = match (self.scoring, &self.near) {
            (Some(Scoring::Near | Scoring::Sifted), Some(near)) => {
                NearMemory::sizes(PROMPT_ROWS[1], rows, places, near.beside)
                    .iter()
                    .sum()
            }
            _ => 0,
        };
        rows * places * FLOAT + near
    }

    /// Blocks of the extents that hold `longest` tokens.
    fn places(longest: usize) -> usize {
        (longest / POOL as usize).next_multiple_of(EXTENT_TOKENS as usize / POOL as usize)
    }

    /// Gives the memory of the scores back until the next `prepare`.
    pub fn release(&mut self) {
        (self.scores, self.stride) = (None, 0);
        if let Some(near) = &mut self.near {
            near.memory = None;
        }
    }

    /// `LIST` places for each row, which `select` fills.
    pub(crate) fn lists(&self) -> &View {
        &self.lists
    }

    /// Bytes of the scores and the lists, and of what the near scores need.
    pub fn bytes(&self) -> usize {
        let near = self
            .near
            .as_ref()
            .and_then(|near| near.memory.as_ref())
            .map_or(0, |memory| memory.all().map(View::length).iter().sum());
        self.lists.length() + self.scores.as_ref().map_or(0, View::length) + near
    }

    /// Scores the blocks that each row sees. `index_queries` holds the product of
    /// `Attention::indexer_q`, `INDEX_QUERY_WIDTH` values for each row, and `norms`
    /// are `Attention::indexer_q_norm` and `Attention::indexer_k_norm`.
    pub fn score(
        &self,
        command: &mut Command,
        cache: &Cache,
        block: usize,
        seen: Seen<'_>,
        index_queries: &View,
        norms: [&View; 2],
    ) -> io::Result<()> {
        let count = seen.count();
        assert!(index_queries.length() >= count * INDEX_QUERY_WIDTH * FLOAT);
        let own = cache.rotations.whole();
        let rotations = match &seen {
            Seen::Pass(_) => &own,
            Seen::Prompt {
                rows, rotations, ..
            } => {
                assert!(rotations.length() >= rows * 64 * FLOAT);
                rotations
            }
        };
        let [index_in, _] = cache.index_views(block)?;
        // `open` is bound so that the command waits for the one that wrote the last keys.
        let (scores, open) = (
            self.scores().clone(),
            cache.open.view(block * OPEN_BYTES, OPEN_BYTES)?,
        );
        let stored = seen.stored() as usize;
        let run = self.run.unwrap_or_else(|| run_of(stored, count));
        let constants = self.constants(block, seen, [count, 0, run]);
        if matches!(seen, Seen::Pass(_)) && seen.longest() / POOL > seen.stored() {
            command.dispatch(
                &self.own,
                &[
                    index_queries,
                    norms[0],
                    norms[1],
                    rotations,
                    &index_in,
                    &open,
                    &scores,
                ],
                &constants,
                count.div_ceil(OWN_ROWS),
            );
        }
        if stored == 0 {
            return Ok(());
        }
        if let Some((near, memory)) = self.near(seen) {
            let [exact, rounded, bounds, sizes, peaks] = memory.all().map(View::clone);
            let sifted = self.scoring_of(seen) == Scoring::Sifted;
            let [queries, scoring, _] = &near.kernels[usize::from(sifted)];
            let scoring = near
                .few
                .as_ref()
                .filter(|_| sifted && count <= FEW)
                .unwrap_or(scoring);
            // The views that one of the two ways alone takes come last.
            let views = [
                index_queries,
                norms[0],
                rotations,
                &exact,
                &rounded,
                &bounds,
                &sizes,
            ];
            command.dispatch(
                queries,
                &views[..6 + usize::from(sifted)],
                &constants,
                count,
            );
            command.barrier();
            let views = [
                &rounded,
                &open,
                &cache.addresses.whole(),
                &scores,
                &sizes,
                &peaks,
                &bounds,
            ];
            command.dispatch(
                scoring,
                &views[..7 - usize::from(sifted)],
                &constants,
                stored.div_ceil(scoring.threads()) * count.div_ceil(near.rows),
            );
            return Ok(());
        }
        let mut dispatch = |held: usize, start: usize, rows: usize| {
            if rows > 0 {
                command.dispatch(
                    &self.score[held - 1],
                    &[
                        index_queries,
                        norms[0],
                        rotations,
                        &open,
                        &cache.addresses.whole(),
                        &scores,
                    ],
                    &self.constants(block, seen, [rows, start, run]),
                    stored.div_ceil(run) * rows.div_ceil(2 * held),
                );
            }
        };
        dispatch(2, 0, count / 2 * 2);
        dispatch(1, count / 2 * 2, count % 2);
        Ok(())
    }

    /// Lists the blocks of each row from its scores. `block` and `seen` are those of
    /// `score`.
    pub fn select(&self, command: &mut Command, cache: &Cache, block: usize, seen: Seen<'_>) {
        self.select_into(command, cache, block, seen, &self.lists);
    }

    /// As `select`, into `LIST` places of 16 bits for each row.
    pub(crate) fn select_into(
        &self,
        command: &mut Command,
        cache: &Cache,
        block: usize,
        seen: Seen<'_>,
        lists: &View,
    ) {
        let (scores, constants) = (
            self.scores().clone(),
            self.constants(block, seen, [seen.count(), 0, 0]),
        );
        assert!(lists.length() >= seen.count() * LIST * size_of::<u16>());
        if let Some((near, memory)) = self.near(seen) {
            let [exact, _, bounds, sizes, peaks] = memory.all().map(View::clone);
            command.dispatch(
                &near.kernels[usize::from(self.scoring_of(seen) == Scoring::Sifted)][2],
                &[
                    &exact,
                    &bounds,
                    &sizes,
                    &peaks,
                    &cache.addresses.whole(),
                    &scores,
                    lists,
                ],
                &constants,
                seen.count(),
            );
        } else {
            command.dispatch(&self.select, &[&scores, lists], &constants, seen.count());
        }
    }

    /// The near ways and their memory, if one of them scores these rows.
    fn near(&self, seen: Seen<'_>) -> Option<(&Near, &NearMemory)> {
        let near = self
            .near
            .as_ref()
            .filter(|_| self.scoring_of(seen) != Scoring::Exact)?;
        Some((
            near,
            near.memory
                .as_ref()
                .expect("`prepare` makes room for the near scores"),
        ))
    }

    fn scoring_of(&self, seen: Seen<'_>) -> Scoring {
        self.scoring.unwrap_or(match seen {
            Seen::Pass(_) if self.near.is_some() => scoring_for(seen.stored(), seen.count()),
            _ => Scoring::Exact,
        })
    }

    /// Attends from each row to the tokens of its list. `Kernels::store` for the
    /// same rows has to run before it in the same command, because it binds what
    /// earlier commands write, and this one reaches the extents by address. `kernels`
    /// are those of that store, and their form is the one that attends.
    pub fn attend(&self, kernels: &Kernels, command: &mut Command, step: &Step<'_>, output: &View) {
        kernels.attend_to(command, step, Some(&self.lists), output);
    }

    /// The blocks that a row attends to, in order. The last one holds the tokens
    /// after its last complete block and can be empty.
    ///
    /// # Safety
    /// No command that writes the lists runs during the call.
    pub unsafe fn list(&self, seen: Seen<'_>, row: usize) -> Vec<u16> {
        let (depth, first) = match seen {
            Seen::Pass(rows) => (rows.path(row).len() as u32 - 1, rows.committed()),
            Seen::Prompt { first, .. } => (row as u32, first),
        };
        let blocks = ((first + depth + 1) / POOL) as usize;
        // SAFETY: the caller keeps writers away.
        unsafe { self.lists.read(row * LIST, blocks.min(BUDGET) + 1) }
    }

    /// The scores of a row for its first `blocks` blocks after `score` and before
    /// `select`, and how far each one can be from the exact one.
    ///
    /// # Safety
    /// No command that writes them runs during the call.
    pub unsafe fn near_scores(&self, row: usize, blocks: usize) -> (Vec<f32>, Vec<f32>) {
        let memory = self
            .near
            .as_ref()
            .and_then(|near| near.memory.as_ref())
            .expect("the scores are near ones");
        // SAFETY: the caller keeps writers away.
        unsafe {
            let bound = memory.bounds.read::<f32>(row, 1)[0];
            let sizes = match self.scoring {
                Some(Scoring::Sifted) => vec![memory.sizes.read::<f32>(0, 1)[0]; blocks],
                _ => memory.sizes.read::<f32>(0, blocks),
            };
            (
                self.scored(row, blocks),
                sizes.iter().map(|size| bound * size).collect(),
            )
        }
    }

    /// The scores of a row for its first `blocks` blocks.
    ///
    /// # Safety
    /// No command that writes the scores runs during the call.
    pub unsafe fn scored(&self, row: usize, blocks: usize) -> Vec<f32> {
        // SAFETY: the caller keeps writers away.
        unsafe { self.scores().clone().read(row * self.stride, blocks) }
    }

    fn scores(&self) -> &View {
        self.scores
            .as_ref()
            .expect("`prepare` makes room for the scores")
    }

    /// `scored` has the rows to score, the first of them, and the blocks of a group.
    fn constants(&self, block: usize, seen: Seen<'_>, scored: [usize; 3]) -> Vec<u32> {
        assert!(block < BLOCKS);
        assert!(
            seen.longest() as usize / POOL as usize <= self.stride,
            "`prepare` was called for fewer tokens"
        );
        // A list holds blocks in 16 bits.
        assert!(seen.longest() / POOL <= u32::from(u16::MAX));
        let count = seen.count();
        let (first, tree) = match seen {
            Seen::Pass(rows) => (rows.committed(), true),
            Seen::Prompt { first, .. } => (first, false),
        };
        assert!((1..=if tree {
            ROWS
        } else {
            self.prompt_rows(seen.longest() as usize)
        })
            .contains(&count));
        assert!(
            self.scoring_of(seen) == Scoring::Exact || seen.longest() / POOL <= NEAR_BLOCKS,
            "the near scores take a shorter history"
        );
        let [rows, start, run] = scored.map(|value| value as u32);
        let stride = if tree {
            self.stride
        } else {
            Self::places(seen.longest() as usize)
        };
        let mut all = vec![
            block as u32,
            first,
            rows,
            seen.stored(),
            stride as u32,
            tree.into(),
            start,
            run,
        ];
        if let Seen::Pass(rows) = seen {
            all.extend(&constants(block, rows)[2..]);
        }
        all.resize(8 + 3 * ROWS, 0);
        all
    }
}

/// The way that costs a pass of `count` rows over `stored` blocks less time on an M5 Pro
/// (QWEN4-96), between the measured ones at the longer one. The sifted scores cost almost
/// the same for any rows, and settling them has a cost of its own, which few rows or a short
/// history do not earn back. They took less time than the near ones at every size.
fn scoring_for(stored: u32, count: usize) -> Scoring {
    match (count, stored) {
        (6.., 6_000..=NEAR_BLOCKS) | (4.., 8_000..=NEAR_BLOCKS) | (2.., 24_000..=NEAR_BLOCKS) => {
            Scoring::Sifted
        }
        _ => Scoring::Exact,
    }
}

/// Blocks for one group of `lwie_choice_score`. The measured times jump once a
/// dispatch has more than about 32 groups with two rows for each lane, or 64 with
/// one, so a longer history takes longer runs. Past those the length matters little.
fn run_of(stored: usize, count: usize) -> usize {
    let sets = (count / 2).div_ceil(2) + count % 2;
    let (groups, longest, past) = match count {
        1 => (64, 256, 256),
        2 | 3 => (32, 512, 512),
        _ => (32, 512, 256),
    };
    [64, 128, 256, 512]
        .into_iter()
        .filter(|&run| run <= longest)
        .find(|&run| stored.div_ceil(run) * sets <= groups)
        .unwrap_or(past)
}

/// Whether a row of the pass sees more tokens than it can attend to.
pub fn chooses(rows: &Rows) -> bool {
    rows.longest() > ATTENDED
}
