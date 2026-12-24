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
//! bits as `Kernels::attend`.

use super::device::{constants, in_largest_groups, Cache, Step, FLOAT, OPEN_BYTES, SOURCE as ATTENTION};
use super::{Rows, ATTENDED, BLOCKS, INDEX_QUERY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH, ROWS};
use crate::memory::EXTENT_TOKENS;
use crate::metal::{Buffer, Command, Device, Pipeline, View};
use crate::qwen4::HEADS;
use std::io;

const SOURCE: &str = include_str!("choice.metal");

/// Tokens in a block of the index.
const POOL: u32 = 4;
/// Complete blocks that a row attends to.
const BUDGET: usize = 512;
/// Places of a row's list: its blocks and the one after the last complete one.
const LIST: usize = 520;
/// Rows that a group of the score kernel takes.
const TOGETHER: usize = 8;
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
    score: Pipeline,
    select: Pipeline,
    attend: Pipeline,
    /// Query heads in one group of `attend`.
    queries: usize,
    /// Blocks in one group of `score`.
    run: usize,
    scores: Option<Buffer>,
    /// Places for the scores of a row.
    stride: usize,
    lists: View,
}

impl Choice {
    pub fn new(device: &Device) -> io::Result<Self> {
        Self::compile(device, &[])
    }

    /// With the macros that the two sources list. A GPU that refuses groups of
    /// 1,024 threads gets smaller ones, as in `Kernels::compile`.
    pub fn compile(device: &Device, macros: &[(&str, i64)]) -> io::Result<Self> {
        let value = |name, default| macros.iter().find(|(known, _)| *known == name).map_or(default, |(_, value)| *value) as usize;
        let scorers = value("SCORERS", 8);
        let source = format!("{ATTENTION}\n{SOURCE}");
        // Equal scores have to be equal bits, and the reference states their sums.
        let choice = device.safe_library(&source, macros)?;
        // As `Kernels::compile` builds its attention: a row has to have the same bits in both.
        let chosen = [macros, &[("CHOSEN", 1)]].concat();
        Ok(Self {
            score: choice.pipeline("lwie_choice_score", 32 * scorers)?,
            select: in_largest_groups(|macros| device.safe_library(&source, macros), "lwie_choice_select", "COUNTERS", macros)?,
            attend: in_largest_groups(|macros| device.library(ATTENTION, macros), "lwie_attention", "SIMDS", &chosen)?,
            queries: value("QUERIES", 1),
            run: 32 * scorers,
            scores: None,
            stride: 0,
            lists: device.buffer(PROMPT_ROWS * LIST * size_of::<u16>())?.whole(),
        })
    }

    /// SIMD groups in one group of `select` and in one of `attend`.
    pub fn simds(&self) -> [i64; 2] {
        [&self.select, &self.attend].map(|kernel| kernel.threads() as i64 / 32)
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
        let parts = (seen.stored() as usize).div_ceil(self.run) + usize::from(matches!(seen, Seen::Pass(_)));
        command.dispatch(
            &self.score,
            &[
                index_queries, norms[0], norms[1], rotations, &index_in, &cache.open.view(block * OPEN_BYTES, OPEN_BYTES)?,
                &cache.addresses.whole(), &self.scores().whole(),
            ],
            &self.constants(block, seen), parts * count.div_ceil(TOGETHER),
        );
        Ok(())
    }

    /// Lists the blocks of each row from its scores.
    pub fn select(&self, command: &mut Command, seen: Seen<'_>) {
        command.dispatch(
            &self.select, &[&self.scores().whole(), &self.lists], &self.constants(0, seen), seen.count(),
        );
    }

    /// Attends from each row to the tokens of its list. `Kernels::store` for the
    /// same rows has to run before it in the same command, because it binds what
    /// earlier commands write, and this one reaches the extents by address.
    pub fn attend(&self, command: &mut Command, step: &Step<'_>, output: &View) {
        let Step { cache, block, rows, products, queries } = *step;
        let count = rows.count();
        assert!(queries.length().min(output.length()) >= count * OUTPUT_WIDTH * FLOAT);
        assert!(products.queries.length() >= count * QUERY_WIDTH * FLOAT);
        command.dispatch(
            &self.attend,
            &[&cache.addresses.whole(), queries, products.queries, output, &self.lists],
            &constants(block, rows), count * HEADS as usize / self.queries,
        );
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

    fn scores(&self) -> &Buffer {
        self.scores.as_ref().expect("`prepare` makes room for the scores")
    }

    fn constants(&self, block: usize, seen: Seen<'_>) -> Vec<u32> {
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
        let mut all = vec![block as u32, first, count as u32, seen.stored(), self.stride as u32, tree.into()];
        if let Seen::Pass(rows) = seen {
            all.extend(&constants(block, rows)[2..]);
        }
        all.resize(6 + 3 * ROWS, 0);
        all
    }
}

/// Whether a row of the pass sees more tokens than it can attend to.
pub fn chooses(rows: &Rows) -> bool {
    rows.longest() > ATTENDED
}
