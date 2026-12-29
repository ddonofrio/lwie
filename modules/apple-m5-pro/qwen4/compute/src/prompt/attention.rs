//! The attention of the rows of a chunk.
//!
//! Past [`ATTENDED`] tokens each row chooses 512 blocks of tokens. Three kernels score,
//! weigh and add what each row reads. With `Attention::with_tiles` one kernel does that
//! for a tile of rows, over the whole history or over lists of blocks, which can be
//! joined for neighboring rows. A mask then keeps each row to its own blocks, so every
//! form attends to the same tokens. `../../../prompt-pass.md` has the order of the commands.

use super::{ATTENTION_BATCH, ATTENTION_SOURCE, ATTENTION_TILE_SOURCE, ROWS_SOURCE, SHARED_SOURCE};
use crate::attention::choice::{Choice, Seen, LIST};
use crate::attention::{
    self, Cache, ATTENDED, BLOCKS, INDEX_QUERY_WIDTH, OUTPUT_WIDTH, QUERY_WIDTH,
};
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

/// Kernels for tiles of rows that store no scores.
struct Tiles {
    /// Neighboring rows with one list of blocks: 1, 2 or 4.
    listed_rows: usize,
    /// Of `WHOLE_TILE` rows, over the whole history.
    whole: Pipeline,
    whole_sides: Pipeline,
    /// Over lists of blocks.
    listed: Pipeline,
    listed_sides: Pipeline,
    join: Pipeline,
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
    tiles: Option<Tiles>,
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
    /// For chunks of up to `width` rows.
    pub fn new(device: &Device, width: usize) -> io::Result<Self> {
        let attend = |chosen| {
            let library = device.library(ATTENTION_SOURCE, &[("CHOSEN", chosen)])?;
            io::Result::Ok(Attend {
                score: library.pipeline("lwie_prompt_score", 256)?,
                weigh: library.pipeline("lwie_prompt_weigh", 256)?,
                add: library.pipeline("lwie_prompt_attend", 256)?,
            })
        };
        let ring = ring(width);
        Ok(Self {
            store: device
                .safe_library(attention::SOURCE, &[("CHAIN", 1), ("RING", ring as i64)])?
                .pipeline("lwie_attention_store", 32)?,
            open: device
                .library(ATTENTION_SOURCE, &[])?
                .pipeline("lwie_prompt_open", 64)?,
            round: device
                .library(ROWS_SOURCE, &[])?
                .pipeline("lwie_prompt_round", 256)?,
            attend: [attend(0)?, attend(1)?],
            tiles: None,
            ring,
            joined: device.buffer_of(&[0_u32; 2])?,
        })
    }

    /// The same attention in tiles of rows without stored scores (`attention_tile.metal`).
    /// `rows` neighbors read one list of blocks: 1, 2 or 4.
    pub fn with_tiles(self, device: &Device, rows: usize) -> io::Result<Self> {
        self.with_tiles_of(device, rows, &[])
    }

    /// `with_tiles` whose kernels take other macros than the usual ones, for tests and timing.
    pub fn with_tiles_of(
        mut self,
        device: &Device,
        rows: usize,
        macros: &[(&str, i64)],
    ) -> io::Result<Self> {
        assert!([1, 2, 4].contains(&rows));
        let source = format!("{ATTENTION_SOURCE}\n{SHARED_SOURCE}\n{ATTENTION_TILE_SOURCE}");
        let kernels = |chosen, rows: usize| {
            let own = [("CHOSEN", chosen), ("TOGETHER", rows as i64)];
            device.library(&source, &[&own, macros].concat())
        };
        let (whole, listed) = (kernels(0, WHOLE_TILE)?, kernels(1, rows)?);
        self.tiles = Some(Tiles {
            listed_rows: rows,
            whole: whole.pipeline("lwie_prompt_tile", 256)?,
            whole_sides: whole.pipeline("lwie_prompt_sides", 256)?,
            listed: listed.pipeline("lwie_prompt_tile", 256)?,
            listed_sides: listed.pipeline("lwie_prompt_sides", 256)?,
            join: listed.pipeline("lwie_prompt_join", 256)?,
        });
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
        unsafe { self.joined.whole().read(0, 2) }
            .try_into()
            .expect("two counts")
    }

    /// Stores the keys and values of the rows. With `attends` each row then reads
    /// what it sees.
    pub fn encode(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        attends: bool,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        self.store(command, chunk)?;
        if !attends {
            return Ok(());
        }
        command.barrier();
        let own = (ATTENDED as usize)
            .saturating_sub(chunk.position)
            .min(chunk.rows);
        if let Some(tiles) = &self.tiles {
            ends(command, "attention store")?;
            return self.attend_tiles(tiles, command, chunk, own, 0, ends);
        }
        self.round(command, chunk, 0..chunk.rows)?;
        command.barrier();
        ends(command, "attention store")?;
        self.attend_whole(command, chunk, 0..own, ends)?;
        self.attend_apart(command, chunk, own..chunk.rows, ends)
    }

    /// Lets the last row of a chunk read what it sees, after `encode` has stored the rows
    /// without that. It needs tiles, and leaves the bits that it has among the other rows.
    pub fn attend_last(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let tiles = self.tiles.as_ref().expect("the caller has asked for tiles");
        let own = (ATTENDED as usize)
            .saturating_sub(chunk.position)
            .min(chunk.rows);
        self.attend_tiles(
            tiles,
            command,
            chunk,
            own,
            self.with_last(chunk.position, chunk.rows),
            ends,
        )
    }

    /// The first of the rows that share a list with the last one.
    pub fn with_last(&self, position: usize, rows: usize) -> usize {
        let set = self.tiles.as_ref().map_or(1, |tiles| tiles.listed_rows);
        ((position + rows - 1) / set * set).saturating_sub(position)
    }

    /// Stores the keys and values of the rows.
    pub fn store(&self, command: &mut Command, chunk: &Chunk<'_>) -> io::Result<()> {
        let Chunk {
            cache,
            extents,
            rotations,
            block,
            position,
            rows,
            norms,
            ..
        } = *chunk;
        let Memory {
            queries,
            keys,
            values,
            index_keys,
            rotated,
            ..
        } = chunk.memory;
        assert!(block < BLOCKS);
        let extent = position / EXTENT_TOKENS as usize;
        let next = (extent + 1).min(extents.len() - 1);
        let open = cache.open(block)?;
        command.dispatch(
            &self.store,
            &[
                queries,
                keys,
                values,
                &norms[0],
                &norms[1],
                &norms[2],
                rotations,
                index_keys,
                &open,
                rotated,
                index_keys,
                &extents[extent],
                &extents[next],
            ],
            &[block as u32, position as u32],
            rows * (HEADS + 2 * KV_HEADS + 1) as usize,
        );
        command.barrier();
        command.dispatch(
            &self.open,
            &[index_keys, &open],
            &[position as u32, rows as u32],
            8,
        );
        Ok(())
    }

    /// Rounds the queries of some rows to BF16.
    fn round(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: Range<usize>,
    ) -> io::Result<()> {
        let from = part(chunk.memory.rotated, &rows, OUTPUT_WIDTH * FLOAT)?;
        let to = part(chunk.memory.rounded, &rows, OUTPUT_WIDTH * ROUNDED)?;
        command.dispatch::<u32>(
            &self.round,
            &[&from, &to],
            &[],
            (rows.len() * OUTPUT_WIDTH).div_ceil(4 * 256),
        );
        Ok(())
    }

    /// Attends from rows to the whole history before them.
    fn attend_whole(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: Range<usize>,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let mut first = rows.start;
        while first < rows.end {
            let batch = first..first + fitting(chunk.position + first, rows.end - first);
            self.attend_batch(command, chunk, batch.clone(), false, ends)?;
            first = batch.end;
        }
        Ok(())
    }

    /// Chooses the blocks of rows and attends to them, each row over its own list.
    fn attend_apart(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: Range<usize>,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let mut first = rows.start;
        while first < rows.end {
            let start = chunk.position + first;
            let count = fitting(start, self.chosen(chunk, first..rows.end));
            self.choose_batch(
                command,
                chunk,
                first..first + count,
                chunk.choice.lists(),
                ends,
            )?;
            self.attend_batch(command, chunk, first..first + count, true, ends)?;
            first += count;
        }
        Ok(())
    }

    /// How many of the first rows can choose together. Their rotations lie in one piece.
    fn chosen(&self, chunk: &Chunk<'_>, rows: Range<usize>) -> usize {
        rows.len()
            .min(chunk.choice.prompt_rows(chunk.position + rows.end))
            .min(self.ring - (chunk.position + rows.start) % self.ring)
    }

    fn choose_batch(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: Range<usize>,
        lists: &View,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let start = chunk.position + rows.start;
        let rotations = chunk.rotations.part(
            start % self.ring * ROTATION * FLOAT,
            rows.len() * ROTATION * FLOAT,
        )?;
        let seen = Seen::Prompt {
            first: start as u32,
            rows: rows.len(),
            rotations: &rotations,
        };
        let index_queries = part(chunk.memory.index_queries, &rows, INDEX_QUERY_WIDTH * FLOAT)?;
        chunk.choice.score(
            command,
            chunk.cache,
            chunk.block,
            seen,
            &index_queries,
            [chunk.index_query_norm, &chunk.norms[2]],
        )?;
        command.barrier();
        ends(command, "attention scores of blocks")?;
        chunk
            .choice
            .select_into(command, chunk.cache, chunk.block, seen, lists);
        command.barrier();
        ends(command, "attention choice of blocks")?;
        Ok(())
    }

    /// Attends from rows to the whole history, or to the blocks of the lists of `Choice`.
    fn attend_batch(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: Range<usize>,
        chosen: bool,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let Memory {
            queries,
            rounded,
            scores,
            entry_weights,
            attended,
            ..
        } = chunk.memory;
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
        command.dispatch(
            score,
            &[addresses, &own, scores, lists][..listed(3)],
            &constants,
            (count * 2 * pages).div_ceil(8),
        );
        command.barrier();
        ends(command, "attention, scores")?;
        command.dispatch(
            weigh,
            &[addresses, scores, entry_weights, lists][..listed(3)],
            &constants,
            count * HEADS as usize,
        );
        command.barrier();
        ends(command, "attention, weights")?;
        command.dispatch(
            add,
            &[addresses, entry_weights, &gated, &output, lists][..listed(4)],
            &constants,
            count * 2,
        );
        command.barrier();
        ends(command, "attention, values")?;
        Ok(())
    }

    /// Lists the blocks of rows that all see more than `ATTENDED` tokens. The lists
    /// lie where rows with their own entries have weights.
    pub fn choose(
        &self,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: Range<usize>,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let mut first = rows.start;
        while first < rows.end {
            let count = self.chosen(chunk, first..rows.end);
            let lists = part(
                chunk.memory.entry_weights,
                &(first..first + count),
                LIST * ROUNDED,
            )?;
            self.choose_batch(command, chunk, first..first + count, &lists, ends)?;
            first += count;
        }
        Ok(())
    }

    /// Joins the lists that `choose` made for each set of rows. Gives the joined ones.
    fn join(
        &self,
        tiles: &Tiles,
        command: &mut Command,
        chunk: &Chunk<'_>,
        rows: &Range<usize>,
    ) -> io::Result<View> {
        let sets = rows.len().div_ceil(tiles.listed_rows);
        let constants =
            [chunk.block, chunk.position + rows.start, rows.len()].map(|value| value as u32);
        // One place of 32 bits for each place of the lists.
        let joined = chunk
            .memory
            .scores
            .part(0, sets * tiles.listed_rows * LIST * size_of::<u32>())?;
        let lists = part(chunk.memory.entry_weights, rows, LIST * ROUNDED)?;
        command.dispatch(
            &tiles.join,
            &[&lists, &joined, &self.joined.whole()],
            &constants,
            sets,
        );
        Ok(joined)
    }

    /// Attends from the first `own` rows to the whole history, and from the others to
    /// the blocks that they choose. Those before `from` read nothing.
    fn attend_tiles(
        &self,
        tiles: &Tiles,
        command: &mut Command,
        chunk: &Chunk<'_>,
        own: usize,
        from: usize,
        ends: &Ends<'_>,
    ) -> io::Result<()> {
        let Memory {
            queries,
            rotated,
            rounded,
            entry_weights,
            attended,
            ..
        } = chunk.memory;
        // The rows that share a list are the same ones wherever the chunk starts, because
        // the order of a list changes how the sums of a row round.
        // A chunk that starts at an odd position leaves its first row without its pair. Prompts
        // whose bits have to repeat start at 0 or at a copy, at a multiple of 4.
        let set = tiles.listed_rows;
        let whole_sets =
            ((chunk.position + own).next_multiple_of(set) - chunk.position).min(chunk.rows);
        for rows in [0..own, own..whole_sets, whole_sets..chunk.rows]
            .map(|rows| rows.start.max(from)..rows.end)
        {
            if rows.is_empty() {
                continue;
            }
            let chosen = rows.end > own;
            let (tile, sides, height) = if chosen {
                (&tiles.listed, &tiles.listed_sides, tiles.listed_rows)
            } else {
                (&tiles.whole, &tiles.whole_sides, WHOLE_TILE)
            };
            // The rows before these have read their queries. A tile that is not whole
            // reads what lies after its own, and gives it no weight.
            assert!(
                rounded.length() >= rows.len().next_multiple_of(height) * OUTPUT_WIDTH * ROUNDED
            );
            let constants =
                [chunk.block, chunk.position + rows.start, rows.len()].map(|value| value as u32);
            if chosen {
                self.choose(command, chunk, rows.clone(), ends)?;
            }
            let lists = if chosen && tiles.listed_rows > 1 {
                self.join(tiles, command, chunk, &rows)?
            } else {
                part(entry_weights, &rows, LIST * ROUNDED)?
            };
            command.dispatch(
                sides,
                &[&part(rotated, &rows, OUTPUT_WIDTH * FLOAT)?, rounded],
                &constants,
                rows.len() * HEADS as usize / 4,
            );
            command.barrier();
            ends(command, "attention, queries of tiles")?;
            let (gated, output) = (
                part(queries, &rows, QUERY_WIDTH * FLOAT)?,
                part(attended, &rows, OUTPUT_WIDTH * ROUNDED)?,
            );
            let views = [chunk.addresses, rounded, &gated, &output, &lists];
            command.dispatch(
                tile,
                &views[..4 + usize::from(chosen)],
                &constants,
                rows.len().div_ceil(height) * KV_HEADS as usize,
            );
            command.barrier();
            ends(
                command,
                if chosen {
                    "attention over lists, in tiles"
                } else {
                    "attention over the history, in tiles"
                },
            )?;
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
    let fits =
        |count: usize| count * entries(first + count) <= ATTENTION_BATCH / 6 / HEADS as usize;
    (1..=rows)
        .rev()
        .find(|&count| fits(count))
        .expect("the scores of a row fit")
}
