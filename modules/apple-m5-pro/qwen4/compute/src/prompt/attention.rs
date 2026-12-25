//! The attention of the rows of a chunk.
//!
//! Past [`ATTENDED`] tokens each row chooses 512 blocks of tokens. By `Way`, a row
//! then reads its own list, or a set of rows next to each other reads one joined
//! list, in which a mask keeps each row to its own blocks. Both attend to the same
//! tokens. With `with_tiles` one kernel does the attention of a tile of rows, over the
//! whole history or over either kind of list. `../../../prompt-pass.md` has the order of the commands.

use super::{ATTENTION_BATCH, ATTENTION_SOURCE, ATTENTION_TILE_SOURCE, ROWS_SOURCE, SHARED_SOURCE};
use crate::attention::choice::{Choice, Seen, LIST};
use crate::attention::{self, Cache, ATTENDED, BLOCKS, INDEX_QUERY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH};
use crate::memory::EXTENT_TOKENS;
use crate::metal::{Buffer, Command, Device, Pipeline, View};
use crate::qwen4::{HEADS, KV_HEADS};
use std::io;
use std::ops::Range;

const FLOAT: usize = size_of::<f32>();
const ROUNDED: usize = size_of::<u16>();
/// Rotated values of a position.
const ROTATION: usize = 64;
/// Tokens in a page of stored values.
const PAGE: usize = 32;

/// Positions whose rotations a chunk of up to `width` rows needs.
pub const fn ring(width: usize) -> usize {
    (width + 4).next_power_of_two()
}

/// Kernels for rows that each read their own entries.
struct Attend {
    score: Pipeline,
    weigh: Pipeline,
    add: Pipeline,
}

/// Kernels for sets of rows over one list.
struct Share {
    rows: usize,
    join: Pipeline,
    sides: Pipeline,
    share: Pipeline,
}

/// Kernels for tiles of rows that store no scores.
struct Tiles {
    /// Of `WHOLE_TILE` rows, over the whole history.
    whole: Pipeline,
    whole_sides: Pipeline,
    /// Over the lists of one row, or of the rows of `Share`.
    listed: Pipeline,
    listed_sides: Pipeline,
}

/// Rows of a tile that reads the whole history: the matrix units are fastest with the
/// 32 query heads of four rows.
const WHOLE_TILE: usize = 4;

/// Gets the name of what the command has done since the last call, and may commit it.
pub type Ends<'a> = dyn Fn(&mut Command, &'static str) -> io::Result<()> + 'a;

pub struct Attention {
    store: Pipeline,
    open: Pipeline,
    round: Pipeline,
    /// Over the whole history, and over chosen blocks of tokens.
    attend: [Attend; 2],
    share: Option<Share>,
    tiles: Option<Tiles>,
    /// Tokens in a run of stored values.
    run: usize,
    /// Positions whose rotations a chunk has.
    ring: usize,
    /// Sets that shared a list, and the blocks of their lists.
    joined: Buffer,
}

/// What a chunk of `rows` rows reads and writes. The parts from `queries` to
/// `index_queries` are the products of the rows, and `attended` gets their outputs.
#[derive(Clone, Copy)]
pub struct Memory<'a> {
    pub queries: &'a View,
    pub keys: &'a View,
    pub values: &'a View,
    pub index_keys: &'a View,
    pub index_queries: &'a View,
    pub rotated: &'a View,
    pub rounded: &'a View,
    /// Two thirds of `ATTENTION_BATCH` bytes, and one.
    pub scores: &'a View,
    pub entry_weights: &'a View,
    pub attended: &'a View,
}

/// The rows of a chunk in one attention block.
#[derive(Clone, Copy)]
pub struct Chunk<'a> {
    pub cache: &'a Cache,
    /// Chooses among the blocks of tokens past `ATTENDED` tokens.
    pub choice: &'a Choice,
    /// The memory of the cache, and where each part of it lies.
    pub extents: &'a [View],
    pub addresses: &'a View,
    /// By position modulo `Attention::ring`.
    pub rotations: &'a View,
    pub memory: Memory<'a>,
    pub block: usize,
    pub position: usize,
    pub rows: usize,
    pub norms: &'a [View; 3],
    pub index_query_norm: &'a View,
}

impl Attention {
    /// For chunks of up to `width` rows. `together` rows share a list of blocks: 1, 2
    /// or 4, or 0 for the kernels without shared lists.
    pub fn new(device: &Device, width: usize, together: usize) -> io::Result<Self> {
        Self::with_values_in(device, width, together, PAGE)
    }

    /// `new`, whose rows with a list of blocks read values stored in runs of `run`
    /// tokens. The store writes runs of `PAGE`, so another run serves to time the reads.
    pub fn with_values_in(device: &Device, width: usize, together: usize, run: usize) -> io::Result<Self> {
        let stored = run;
        let run = ("RUN", run as i64);
        let attend = |chosen| {
            let library = device.library(ATTENTION_SOURCE, &[("CHOSEN", chosen), run])?;
            io::Result::Ok(Attend {
                score: library.pipeline("lwie_prompt_score", 256)?,
                weigh: library.pipeline("lwie_prompt_weigh", 256)?,
                add: library.pipeline("lwie_prompt_attend", 256)?,
            })
        };
        let share = if together > 0 {
            let library = device.library(&format!("{ATTENTION_SOURCE}\n{SHARED_SOURCE}"), &[("TOGETHER", together as i64), run])?;
            Some(Share {
                rows: together,
                join: library.pipeline("lwie_prompt_join", 256)?,
                sides: library.pipeline("lwie_prompt_sides", 256)?,
                share: library.pipeline("lwie_prompt_share", 256)?,
            })
        } else {
            None
        };
        let ring = ring(width);
        Ok(Self {
            store: device.safe_library(attention::SOURCE, &[("CHAIN", 1), ("RING", ring as i64)])?.pipeline("lwie_attention_store", 32)?,
            open: device.library(ATTENTION_SOURCE, &[])?.pipeline("lwie_prompt_open", 64)?,
            round: device.library(ROWS_SOURCE, &[])?.pipeline("lwie_prompt_round", 256)?,
            attend: [attend(0)?, attend(1)?],
            share,
            tiles: None,
            run: stored,
            ring,
            joined: device.buffer_of(&[0_u32; 2])?,
        })
    }

    /// The same attention in tiles of rows without stored scores (`attention_tile.metal`).
    /// Rows share the lists that they shared before.
    pub fn with_tiles(self, device: &Device) -> io::Result<Self> {
        self.with_tiles_of(device, &[])
    }

    /// `with_tiles` whose kernels take other macros than the usual ones, for tests and timing.
    pub fn with_tiles_of(mut self, device: &Device, macros: &[(&str, i64)]) -> io::Result<Self> {
        let source = format!("{ATTENTION_SOURCE}\n{SHARED_SOURCE}\n{ATTENTION_TILE_SOURCE}");
        let kernels = |chosen, rows: usize| {
            let own = [("CHOSEN", chosen), ("TOGETHER", rows as i64), ("RUN", self.run as i64)];
            let library = device.library(&source, &[&own, macros].concat())?;
            io::Result::Ok([library.pipeline("lwie_prompt_tile", 256)?, library.pipeline("lwie_prompt_sides", 256)?])
        };
        let [whole, whole_sides] = kernels(0, WHOLE_TILE)?;
        let [listed, listed_sides] = kernels(1, self.share.as_ref().map_or(1, |share| share.rows))?;
        self.tiles = Some(Tiles { whole, whole_sides, listed, listed_sides });
        Ok(self)
    }

    /// Positions whose rotations `Chunk::rotations` holds.
    pub fn ring(&self) -> usize {
        self.ring
    }

    /// Sets of rows that have shared a list, and the blocks of all those lists.
    ///
    /// # Safety
    /// No command of this attention runs during the call.
    pub unsafe fn joined(&self) -> [u32; 2] {
        // SAFETY: the caller keeps writers away.
        unsafe { self.joined.whole().read(0, 2) }.try_into().expect("two counts")
    }

    /// Stores the keys and values of the rows. With `attends` each row then reads
    /// what it sees.
    pub fn encode(&self, command: &mut Command, chunk: &Chunk<'_>, attends: bool, ends: &Ends<'_>) -> io::Result<()> {
        self.store(command, chunk)?;
        if !attends {
            return Ok(());
        }
        command.barrier();
        let own = (ATTENDED as usize).saturating_sub(chunk.position).min(chunk.rows);
        if let Some(tiles) = &self.tiles {
            ends(command, "attention store")?;
            return self.attend_tiles(tiles, command, chunk, own, ends);
        }
        let Some(share) = &self.share else {
            self.round(command, chunk, 0..chunk.rows)?;
            command.barrier();
            ends(command, "attention store")?;
            self.attend_whole(command, chunk, 0..own, ends)?;
            return self.attend_apart(command, chunk, own..chunk.rows, ends);
        };
        ends(command, "attention store")?;
        if own > 0 {
            self.round(command, chunk, 0..own)?;
            command.barrier();
            self.attend_whole(command, chunk, 0..own, ends)?;
        }
        if own < chunk.rows {
            self.choose(command, chunk, own..chunk.rows, ends)?;
            self.attend_together(share, command, chunk, own..chunk.rows, ends)?;
        }
        Ok(())
    }

    /// Stores the keys and values of the rows.
    pub fn store(&self, command: &mut Command, chunk: &Chunk<'_>) -> io::Result<()> {
        let Chunk { cache, extents, rotations, block, position, rows, norms, .. } = *chunk;
        let Memory { queries, keys, values, index_keys, rotated, .. } = chunk.memory;
        assert!(block < BLOCKS);
        let extent = position / EXTENT_TOKENS as usize;
        let next = (extent + 1).min(extents.len() - 1);
        let open = cache.open(block)?;
        command.dispatch(&self.store, &[
            queries, keys, values, &norms[0], &norms[1], &norms[2], rotations, index_keys, &open,
            rotated, index_keys, &extents[extent], &extents[next],
        ], &[block as u32, position as u32], rows * (HEADS + 2 * KV_HEADS + 1) as usize);
        command.barrier();
        command.dispatch(&self.open, &[index_keys, &open], &[position as u32, rows as u32], 8);
        Ok(())
    }

    /// Rounds the queries of some rows to BF16.
    fn round(&self, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>) -> io::Result<()> {
        let from = part(chunk.memory.rotated, &rows, OUTPUT_WIDTH * FLOAT)?;
        let to = part(chunk.memory.rounded, &rows, OUTPUT_WIDTH * ROUNDED)?;
        command.dispatch::<u32>(&self.round, &[&from, &to], &[], (rows.len() * OUTPUT_WIDTH).div_ceil(4 * 256));
        Ok(())
    }

    /// Attends from rows to the whole history before them.
    fn attend_whole(&self, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>, ends: &Ends<'_>) -> io::Result<()> {
        let mut first = rows.start;
        while first < rows.end {
            let batch = first..first + fitting(chunk.position + first, rows.end - first);
            self.attend_batch(command, chunk, batch.clone(), false, ends)?;
            first = batch.end;
        }
        Ok(())
    }

    /// Chooses the blocks of rows and attends to them, each row over its own list.
    fn attend_apart(&self, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>, ends: &Ends<'_>) -> io::Result<()> {
        let mut first = rows.start;
        while first < rows.end {
            let start = chunk.position + first;
            let count = fitting(start, self.chosen(chunk, first..rows.end));
            self.choose_batch(command, chunk, first..first + count, chunk.choice.lists(), ends)?;
            self.attend_batch(command, chunk, first..first + count, true, ends)?;
            first += count;
        }
        Ok(())
    }

    /// How many of the first rows can choose together. Their rotations lie in one piece.
    fn chosen(&self, chunk: &Chunk<'_>, rows: Range<usize>) -> usize {
        rows.len().min(chunk.choice.prompt_rows(chunk.position + rows.end)).min(self.ring - (chunk.position + rows.start) % self.ring)
    }

    fn choose_batch(&self, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>, lists: &View, ends: &Ends<'_>) -> io::Result<()> {
        let start = chunk.position + rows.start;
        let rotations = chunk.rotations.part(start % self.ring * ROTATION * FLOAT, rows.len() * ROTATION * FLOAT)?;
        let seen = Seen::Prompt { first: start as u32, rows: rows.len(), rotations: &rotations };
        let index_queries = part(chunk.memory.index_queries, &rows, INDEX_QUERY_WIDTH * FLOAT)?;
        chunk.choice.score(command, chunk.cache, chunk.block, seen, &index_queries, [chunk.index_query_norm, &chunk.norms[2]])?;
        command.barrier();
        ends(command, "attention scores of blocks")?;
        chunk.choice.select_into(command, chunk.cache, chunk.block, seen, lists);
        command.barrier();
        ends(command, "attention choice of blocks")?;
        Ok(())
    }

    /// Attends from rows to the whole history, or to the blocks of the lists of `Choice`.
    fn attend_batch(&self, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>, chosen: bool, ends: &Ends<'_>) -> io::Result<()> {
        let Memory { queries, rounded, scores, entry_weights, attended, .. } = chunk.memory;
        let (addresses, start, count) = (chunk.addresses, chunk.position + rows.start, rows.len());
        let pages = entries(start + count) / PAGE;
        let constants = [chunk.block, start, count, pages].map(|value| value as u32);
        let own = part(rounded, &rows, OUTPUT_WIDTH * ROUNDED)?;
        let gated = part(queries, &rows, QUERY_WIDTH * FLOAT)?;
        let output = part(attended, &rows, OUTPUT_WIDTH * ROUNDED)?;
        let Attend { score, weigh, add } = &self.attend[usize::from(chosen)];
        // The lists come after the other views.
        let listed = |views: usize| views + usize::from(chosen);
        let lists = chunk.choice.lists();
        command.dispatch(score, &[addresses, &own, scores, lists][..listed(3)], &constants, (count * 2 * pages).div_ceil(8));
        command.barrier();
        ends(command, "attention, scores")?;
        command.dispatch(weigh, &[addresses, scores, entry_weights, lists][..listed(3)], &constants, count * HEADS as usize);
        command.barrier();
        ends(command, "attention, weights")?;
        command.dispatch(add, &[addresses, entry_weights, &gated, &output, lists][..listed(4)], &constants, count * 2);
        command.barrier();
        ends(command, "attention, values")?;
        Ok(())
    }

    /// Lists the blocks of rows that all see more than `ATTENDED` tokens. The lists
    /// lie where rows with their own entries have weights.
    pub fn choose(&self, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>, ends: &Ends<'_>) -> io::Result<()> {
        let mut first = rows.start;
        while first < rows.end {
            let count = self.chosen(chunk, first..rows.end);
            let lists = part(chunk.memory.entry_weights, &(first..first + count), LIST * ROUNDED)?;
            self.choose_batch(command, chunk, first..first + count, &lists, ends)?;
            first += count;
        }
        Ok(())
    }

    /// Attends from rows to the blocks that `choose` listed, a set of rows over one list.
    fn attend_together(
        &self, share: &Share, command: &mut Command, chunk: &Chunk<'_>, rows: Range<usize>, ends: &Ends<'_>,
    ) -> io::Result<()> {
        let Memory { queries, rotated, rounded, attended, .. } = chunk.memory;
        let constants = [chunk.block, chunk.position + rows.start, rows.len()].map(|value| value as u32);
        let sets = rows.len().div_ceil(share.rows);
        // The rows before these have read their queries. A set that is not whole reads
        // what lies after its own, and the masks leave it out.
        assert!(rounded.length() >= rows.len().next_multiple_of(share.rows) * OUTPUT_WIDTH * ROUNDED);
        let joined = self.join(share, command, chunk, &rows)?;
        command.dispatch(&share.sides, &[&part(rotated, &rows, OUTPUT_WIDTH * FLOAT)?, rounded], &constants, rows.len() * HEADS as usize / 4);
        command.barrier();
        ends(command, "attention, joined lists")?;
        command.dispatch(
            &share.share,
            &[chunk.addresses, rounded, &joined, &part(queries, &rows, QUERY_WIDTH * FLOAT)?, &part(attended, &rows, OUTPUT_WIDTH * ROUNDED)?],
            &constants, sets * KV_HEADS as usize,
        );
        command.barrier();
        ends(command, "attention over joined lists")?;
        Ok(())
    }

    /// Joins the lists that `choose` made for each set of rows. Gives the joined ones.
    fn join(&self, share: &Share, command: &mut Command, chunk: &Chunk<'_>, rows: &Range<usize>) -> io::Result<View> {
        let sets = rows.len().div_ceil(share.rows);
        let constants = [chunk.block, chunk.position + rows.start, rows.len()].map(|value| value as u32);
        // One place of 32 bits for each place of the lists.
        let joined = chunk.memory.scores.part(0, sets * share.rows * LIST * size_of::<u32>())?;
        let lists = part(chunk.memory.entry_weights, rows, LIST * ROUNDED)?;
        command.dispatch(&share.join, &[&lists, &joined, &self.joined.whole()], &constants, sets);
        Ok(joined)
    }

    /// Attends from the first `own` rows to the whole history, and from the others to
    /// the blocks that they choose.
    fn attend_tiles(&self, tiles: &Tiles, command: &mut Command, chunk: &Chunk<'_>, own: usize, ends: &Ends<'_>) -> io::Result<()> {
        let Memory { queries, rotated, rounded, entry_weights, attended, .. } = chunk.memory;
        for rows in [0..own, own..chunk.rows] {
            if rows.is_empty() {
                continue;
            }
            let chosen = rows.end > own;
            let (tile, sides, height) = if chosen {
                (&tiles.listed, &tiles.listed_sides, self.share.as_ref().map_or(1, |share| share.rows))
            } else {
                (&tiles.whole, &tiles.whole_sides, WHOLE_TILE)
            };
            // The rows before these have read their queries. A tile that is not whole
            // reads what lies after its own, and gives it no weight.
            assert!(rounded.length() >= rows.len().next_multiple_of(height) * OUTPUT_WIDTH * ROUNDED);
            let constants = [chunk.block, chunk.position + rows.start, rows.len()].map(|value| value as u32);
            if chosen {
                self.choose(command, chunk, rows.clone(), ends)?;
            }
            let lists = match &self.share {
                Some(share) if chosen => self.join(share, command, chunk, &rows)?,
                _ if chosen => part(entry_weights, &rows, LIST * ROUNDED)?,
                _ => entry_weights.clone(),
            };
            command.dispatch(sides, &[&part(rotated, &rows, OUTPUT_WIDTH * FLOAT)?, rounded], &constants, rows.len() * HEADS as usize / 4);
            command.barrier();
            ends(command, "attention, queries of tiles")?;
            let (gated, output) = (part(queries, &rows, QUERY_WIDTH * FLOAT)?, part(attended, &rows, OUTPUT_WIDTH * ROUNDED)?);
            let views = [chunk.addresses, rounded, &gated, &output, &lists];
            command.dispatch(tile, &views[..4 + usize::from(chosen)], &constants, rows.len().div_ceil(height) * KV_HEADS as usize);
            command.barrier();
            ends(command, if chosen { "attention over lists, in tiles" } else { "attention over the history, in tiles" })?;
        }
        Ok(())
    }
}

/// The bytes of some rows of a view.
fn part(view: &View, rows: &Range<usize>, bytes: usize) -> io::Result<View> {
    view.part(rows.start * bytes, rows.len() * bytes)
}

/// Places for what a row that sees `seen` tokens attends to, in whole pages.
fn entries(seen: usize) -> usize {
    seen.min(ATTENDED as usize).next_multiple_of(PAGE)
}

/// How many of the `rows` rows from position `first` on have scores that fit in
/// `ATTENTION_BATCH`.
fn fitting(first: usize, rows: usize) -> usize {
    // The score and the weight of an entry take six bytes for each head.
    let fits = |count: usize| count * entries(first + count) <= ATTENTION_BATCH / 6 / HEADS as usize;
    (1..=rows).rev().find(|&count| fits(count)).expect("the scores of a row fit")
}
