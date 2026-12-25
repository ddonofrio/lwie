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

use super::device::{constants, in_largest_groups, Cache, Kernels, Step, FLOAT, OPEN_BYTES, SOURCE as ATTENTION};
use super::{Rows, ATTENDED, BLOCKS, INDEX_QUERY_WIDTH, ROWS};
use crate::memory::EXTENT_TOKENS;
use crate::metal::{Buffer, Command, Device, Pipeline, View, HARDWARE};
use std::io;

const SOURCE: &str = include_str!("choice.metal");

/// Tokens in a block of the index.
const POOL: u32 = 4;
/// Complete blocks that a row attends to.
const BUDGET: usize = 512;
/// Places of a row's list: its blocks and the one after the last complete one.
const LIST: usize = 520;
/// Rows that a group of `lwie_choice_score_own` takes.
const OWN_ROWS: usize = 8;
/// Rows of a prompt that one call takes.
pub const PROMPT_ROWS: usize = 64;

/// The rows whose blocks are chosen.
#[derive(Debug, Clone, Copy)]
pub enum Seen<'a> {
    /// A pass. `store` for the same rows runs before `select` or beside `score`.
    Pass(&'a Rows),
    /// Rows of a prompt that follow each other from `first` on, at most
    /// `PROMPT_ROWS`. The extents hold the index keys of all the blocks that end
    /// in them. Scoring waits only for commands that write what it binds, so what
    /// stores a prompt's index keys has to write the raw keys of the open block of
    /// four too, as `Kernels::keep` does. In one command, a barrier is enough.
    /// `rotations` has 32 cosines and then 32 sines for each row.
    Prompt { first: u32, rows: usize, rotations: &'a View },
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

/// The kernels and what they write for the rows of one block. The blocks of a
/// pass run one after the other, so they share it.
#[derive(Debug)]
pub struct Choice {
    /// Scores stored blocks for one row, and for rows by two.
    score: [Pipeline; 2],
    /// Scores the blocks that a pass completes.
    own: Pipeline,
    select: Pipeline,
    /// Blocks in one group of `score`, if not by the length of the history.
    run: Option<usize>,
    scores: Option<Buffer>,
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
        let value = |name| macros.iter().find(|(known, _)| *known == name).map(|(_, value)| *value as usize);
        let scorers = value("SCORERS").unwrap_or(8);
        let source = format!("{ATTENTION}\n{SOURCE}");
        // Equal scores have to be equal bits, and the reference states their sums.
        // GitHub's virtual M1 reads the last sums of a turn before they are written, in
        // spite of the barrier of the SIMD group. Only the M5 Pro is tested to keep it.
        let crossed = value("CROSSED").unwrap_or(usize::from(device.name() == HARDWARE)) as i64;
        let holding = |held| {
            let own = [("HELD", held), ("CROSSED", crossed)];
            let macros: Vec<_> = macros.iter().copied().filter(|(name, _)| *name != "CROSSED").chain(own).collect();
            device.safe_library(&source, &macros)?.pipeline("lwie_choice_score", 32 * scorers)
        };
        Ok(Self {
            score: [holding(1)?, holding(2)?],
            own: device.safe_library(&source, macros)?.pipeline("lwie_choice_score_own", 32 * scorers)?,
            select: in_largest_groups("COUNTERS", macros, |macros, threads| {
                device.safe_library(&source, macros)?.pipeline("lwie_choice_select", threads)
            })?,
            run: value("RUN_BLOCKS"),
            scores: None,
            stride: 0,
            lists: device.buffer(PROMPT_ROWS * LIST * size_of::<u16>())?.whole(),
        })
    }

    /// SIMD groups in one group of `select`.
    pub fn simds(&self) -> i64 {
        self.select.threads() as i64 / 32
    }

    /// Makes room for the scores of the rows. It grows by whole extents.
    pub fn prepare(&mut self, device: &Device, seen: Seen<'_>) -> io::Result<()> {
        let stride = Self::places(seen.longest() as usize).max(self.stride);
        let rows = if matches!(seen, Seen::Pass(_)) { ROWS } else { PROMPT_ROWS };
        let bytes = rows * stride * FLOAT;
        if self.scores.as_ref().is_none_or(|scores| scores.length() < bytes) {
            // The old buffer goes back first. A command that still runs holds its own reference.
            self.scores = None;
            self.scores = Some(device.buffer(bytes)?);
        }
        self.stride = stride;
        Ok(())
    }

    /// Bytes that `prepare` takes for rows of a prompt that ends at `longest` tokens.
    pub fn prompt_bytes(longest: usize) -> usize {
        PROMPT_ROWS * Self::places(longest) * FLOAT
    }

    /// Blocks of the extents that hold `longest` tokens.
    fn places(longest: usize) -> usize {
        (longest / POOL as usize).next_multiple_of(EXTENT_TOKENS as usize / POOL as usize)
    }

    /// Gives the memory of the scores back until the next `prepare`.
    pub fn release(&mut self) {
        (self.scores, self.stride) = (None, 0);
    }

    /// `LIST` places for each row, which `select` fills.
    pub(crate) fn lists(&self) -> &View {
        &self.lists
    }

    /// Bytes of the scores and the lists.
    pub fn bytes(&self) -> usize {
        self.lists.length() + self.scores.as_ref().map_or(0, Buffer::length)
    }

    /// Scores the blocks that each row sees. `index_queries` holds the product of
    /// `Attention::indexer_q`, `INDEX_QUERY_WIDTH` values for each row, and `norms`
    /// are `Attention::indexer_q_norm` and `Attention::indexer_k_norm`.
    pub fn score(
        &self, command: &mut Command, cache: &Cache, block: usize, seen: Seen<'_>, index_queries: &View,
        norms: [&View; 2],
    ) -> io::Result<()> {
        let count = seen.count();
        assert!(index_queries.length() >= count * INDEX_QUERY_WIDTH * FLOAT);
        let own = cache.rotations.whole();
        let rotations = match &seen {
            Seen::Pass(_) => &own,
            Seen::Prompt { rows, rotations, .. } => {
                assert!(rotations.length() >= rows * 64 * FLOAT);
                rotations
            }
        };
        let [index_in, _] = cache.index_views(block)?;
        // `open` is bound so that the command waits for the one that wrote the last keys.
        let (scores, open) = (self.scores().whole(), cache.open.view(block * OPEN_BYTES, OPEN_BYTES)?);
        let stored = seen.stored() as usize;
        let run = self.run.unwrap_or_else(|| run_of(stored, count));
        let mut dispatch = |held: usize, start: usize, rows: usize| {
            if rows > 0 && stored > 0 {
                command.dispatch(
                    &self.score[held - 1],
                    &[index_queries, norms[0], rotations, &open, &cache.addresses.whole(), &scores],
                    &self.constants(block, seen, [rows, start, run]), stored.div_ceil(run) * rows.div_ceil(2 * held),
                );
            }
        };
        dispatch(2, 0, count / 2 * 2);
        dispatch(1, count / 2 * 2, count % 2);
        if matches!(seen, Seen::Pass(_)) && seen.longest() / POOL > seen.stored() {
            command.dispatch(
                &self.own, &[index_queries, norms[0], norms[1], rotations, &index_in, &open, &scores],
                &self.constants(block, seen, [count, 0, run]), count.div_ceil(OWN_ROWS),
            );
        }
        Ok(())
    }

    /// Lists the blocks of each row from its scores.
    pub fn select(&self, command: &mut Command, seen: Seen<'_>) {
        command.dispatch(
            &self.select, &[&self.scores().whole(), &self.lists], &self.constants(0, seen, [seen.count(), 0, 0]), seen.count(),
        );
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

    /// The scores of a row for its first `blocks` blocks.
    ///
    /// # Safety
    /// No command that writes the scores runs during the call.
    pub unsafe fn scored(&self, row: usize, blocks: usize) -> Vec<f32> {
        // SAFETY: the caller keeps writers away.
        unsafe { self.scores().whole().read(row * self.stride, blocks) }
    }

    fn scores(&self) -> &Buffer {
        self.scores.as_ref().expect("`prepare` makes room for the scores")
    }

    /// `scored` has the rows to score, the first of them, and the blocks of a group.
    fn constants(&self, block: usize, seen: Seen<'_>, scored: [usize; 3]) -> Vec<u32> {
        assert!(block < BLOCKS);
        assert!(seen.longest() as usize / POOL as usize <= self.stride, "`prepare` was called for fewer tokens");
        // A list holds blocks in 16 bits.
        assert!(seen.longest() / POOL <= u32::from(u16::MAX));
        let count = seen.count();
        let (first, tree) = match seen {
            Seen::Pass(rows) => (rows.committed(), true),
            Seen::Prompt { first, .. } => (first, false),
        };
        assert!((1..=if tree { ROWS } else { PROMPT_ROWS }).contains(&count));
        let [rows, start, run] = scored.map(|value| value as u32);
        let mut all = vec![block as u32, first, rows, seen.stored(), self.stride as u32, tree.into(), start, run];
        if let Seen::Pass(rows) = seen {
            all.extend(&constants(block, rows)[2..]);
        }
        all.resize(8 + 3 * ROWS, 0);
        all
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
    [64, 128, 256, 512].into_iter().filter(|&run| run <= longest)
        .find(|&run| stored.div_ceil(run) * sets <= groups).unwrap_or(past)
}

/// Whether a row of the pass sees more tokens than it can attend to.
pub fn chooses(rows: &Rows) -> bool {
    rows.longest() > ATTENDED
}
