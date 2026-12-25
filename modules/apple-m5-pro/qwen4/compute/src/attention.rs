//! Full attention over int8 keys and values, for the rows of a tree.
//!
//! `../../attention.md` holds the layout of the stored bytes. A pass runs in this
//! order for each attention block, and a barrier stands between two steps:
//!
//! 1. The products of queries, keys, values and index keys.
//! 2. `Kernels::store` norms, rotates and stores them.
//! 3. `Kernels::attend` gives the rows that the output product reads. When a row
//!    sees more than [`ATTENDED`] tokens, `choice` chooses among them instead.
//!
//! Once the host knows which rows stay, `Kernels::keep` makes them committed
//! tokens in all blocks at once. It has to come before the next pass.

use crate::memory::{EXTENT_TOKENS, KEY_VALUE_BYTES};
use crate::qwen4::{ATTENTION_INTERVAL, HEAD, HEADS, INDEXER_HEAD, INDEXER_HEADS, KV_HEADS, LAYERS};

/// Blocks with attention in the trunk. Kernels count them from zero.
pub const BLOCKS: usize = LAYERS / ATTENTION_INTERVAL;
/// The most rows in a pass.
pub const ROWS: usize = 16;
/// The most tokens that a row can see and attend to all of them: 512 blocks of
/// four, and three tokens of the next block. The row itself is one of them.
pub const ATTENDED: u32 = 2051;

/// Bytes of one attention block in an extent.
pub const REGION_BYTES: u64 = EXTENT_TOKENS * KEY_VALUE_BYTES / BLOCKS as u64;
/// The first tokens, whose values lie a second time in pages of 32.
pub const PAGED: usize = 2080;
/// Bytes of the values of those tokens in all attention blocks.
pub const PAGED_BYTES: u64 = BLOCKS as u64 * PAGED as u64 * KV_HEADS * HEAD;
/// The place of their address, after those of the extents that a sequence can have,
/// 262,144 tokens.
pub const PAGED_PLACE: usize = 64;

/// Values of a row in the product of `Attention::q`: each head's query and then its gate.
pub const QUERY_WIDTH: usize = (2 * HEADS * HEAD) as usize;
/// Values of a row in the products of `Attention::k` and `Attention::v`.
pub const KEY_WIDTH: usize = (KV_HEADS * HEAD) as usize;
/// Values of a row that the output product reads.
pub const OUTPUT_WIDTH: usize = (HEADS * HEAD) as usize;
/// Values of a row in the product of `Attention::indexer_k`.
pub const INDEX_WIDTH: usize = INDEXER_HEAD as usize;
/// Values of a row in the product of `Attention::indexer_q`.
pub const INDEX_QUERY_WIDTH: usize = (INDEXER_HEADS * INDEXER_HEAD) as usize;

/// The rows of a pass as a tree over the committed tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rows {
    committed: u32,
    /// The rows from the first after the committed tokens to the row itself.
    paths: Vec<Vec<usize>>,
}

impl Rows {
    /// `parents` names for each row the earlier row that it follows, or none for a
    /// row that follows the committed tokens. Panics on no rows, on more than
    /// `ROWS` and on a parent that is not an earlier row.
    pub fn new(committed: u32, parents: &[Option<usize>]) -> Self {
        assert!((1..=ROWS).contains(&parents.len()), "A pass has 1 to {ROWS} rows, not {}", parents.len());
        let mut paths: Vec<Vec<usize>> = Vec::with_capacity(parents.len());
        for (row, parent) in parents.iter().enumerate() {
            let mut path = parent.map_or(Vec::new(), |parent| {
                assert!(parent < row, "Row {row} follows row {parent}, which does not come before it");
                paths[parent].clone()
            });
            path.push(row);
            paths.push(path);
        }
        Self { committed, paths }
    }

    /// Rows that follow each other.
    pub fn chain(committed: u32, count: usize) -> Self {
        Self::new(committed, &(0..count).map(|row| row.checked_sub(1)).collect::<Vec<_>>())
    }

    pub fn committed(&self) -> u32 {
        self.committed
    }

    pub fn count(&self) -> usize {
        self.paths.len()
    }

    /// The row and its ancestors, the oldest first.
    pub fn path(&self, row: usize) -> &[usize] {
        &self.paths[row]
    }

    pub fn position(&self, row: usize) -> u32 {
        self.committed + self.paths[row].len() as u32 - 1
    }

    /// The most tokens that a row sees, itself included.
    pub fn longest(&self) -> u32 {
        self.committed + self.paths.iter().map(Vec::len).max().unwrap_or(0) as u32
    }

    /// The path in two words. Four bits hold the row at each depth.
    fn packed(&self, row: usize) -> [u32; 2] {
        let mut words = [0; 2];
        for (depth, row) in self.paths[row].iter().enumerate() {
            words[depth / 8] |= (*row as u32) << (4 * (depth % 8));
        }
        words
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::rotation;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use device::{Cache, Form, Kernels, Norms, Products, Read, Step, MOST_TOKENS, SOURCE};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod choice;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{
        kept_words, table, Rows, ATTENDED, BLOCKS, INDEX_WIDTH, KEPT_WORDS, KEY_WIDTH, OUTPUT_WIDTH, PAGED, PAGED_BYTES,
        PAGED_PLACE, QUERY_WIDTH, REGION_BYTES, ROWS, TABLE_WORDS,
    };
    use crate::memory::{extent_bytes, EXTENT_TOKENS};
    use crate::metal::{Buffer, Command, Device, Pipeline, View, HARDWARE};
    use crate::qwen4::{HEAD, HEADS, KV_HEADS};
    use std::io;
    use std::sync::LazyLock;

    pub const SOURCE: &str = include_str!("attention.metal");
    const CHOSEN_UNITS: &str = include_str!("attention/chosen_units.metal");

    pub(super) const FLOAT: usize = size_of::<f32>();
    /// Tokens in a block of the index.
    const POOL: u32 = 4;
    /// Positions whose rotation the cache holds, more than any pass reaches back.
    const RING: usize = 64;
    /// Rotated pairs of a head. Each has a cosine and a sine.
    const PAIRS: usize = 32;
    /// The most tokens that a sequence can hold.
    pub const MOST_TOKENS: u64 = PAGED_PLACE as u64 * EXTENT_TOKENS;
    const ROPE_BASE: f64 = 1e7;
    /// One block's raw index keys of a pass in f32, and an index key in BF16 for each row.
    const RAW_BYTES: usize = ROWS * INDEX_WIDTH * FLOAT;
    const ROW_BYTES: usize = RAW_BYTES + ROWS * INDEX_WIDTH * size_of::<u16>();
    pub(super) const OPEN_BYTES: usize = POOL as usize * INDEX_WIDTH * FLOAT;

    /// The cosines of a position and then its sines.
    pub fn rotation(position: u32) -> [f32; 2 * PAIRS] {
        static STEPS: LazyLock<[f64; PAIRS]> =
            LazyLock::new(|| std::array::from_fn(|pair| ROPE_BASE.powf(-2.0 * pair as f64 / (2 * PAIRS) as f64)));
        let steps: &[f64; PAIRS] = &STEPS;
        std::array::from_fn(|index| {
            let angle = f64::from(position) * steps[index % PAIRS];
            if index < PAIRS { angle.cos() as f32 } else { angle.sin() as f32 }
        })
    }

    /// The stored keys and values of one sequence, in all attention blocks.
    ///
    /// It has to outlive every command that scored or attended through `choice`:
    /// those kernels reach the extents by address, and a command keeps only the
    /// buffers that it binds.
    #[derive(Debug)]
    pub struct Cache {
        extents: Vec<Buffer>,
        /// The address of each extent, and that of `pages` at `PAGED_PLACE`.
        pub(crate) addresses: Buffer,
        /// The values of the first `PAGED` tokens for rows that attend to all of them.
        pages: Buffer,
        /// What the last pass left for `keep`.
        rows: Buffer,
        /// The raw index keys of the last tokens, by position modulo `POOL`.
        pub(super) open: Buffer,
        pub(super) rotations: Buffer,
        /// The position in each place of `rotations`.
        held: [Option<u32>; RING],
    }

    impl Cache {
        pub fn new(device: &Device) -> io::Result<Self> {
            let pages = device.buffer(PAGED_BYTES as usize)?;
            let addresses = device.buffer((PAGED_PLACE + 1) * size_of::<u64>())?;
            // SAFETY: no command uses a new buffer.
            unsafe { addresses.whole().write(PAGED_PLACE, &[pages.whole().address()?]) };
            Ok(Self {
                extents: Vec::new(),
                addresses,
                pages,
                rows: device.buffer(BLOCKS * ROW_BYTES)?,
                open: device.buffer(BLOCKS * OPEN_BYTES)?,
                rotations: device.buffer(RING * 2 * PAIRS * FLOAT)?,
                held: [None; RING],
            })
        }

        /// Makes room for a pass: extents for its rows, which take one place each
        /// after the committed tokens, and the rotations of their positions.
        ///
        /// Commands of the last two passes may still run. An older one has to have
        /// ended, and all of them before the committed tokens go back.
        pub fn prepare(&mut self, device: &Device, rows: &Rows) -> io::Result<()> {
            let places = u64::from(rows.committed()) + rows.count() as u64;
            self.reserve(device, places)?;
            // A block that ends in this pass rotates by its first position.
            for position in rows.committed().saturating_sub(POOL - 1)..rows.longest() {
                let place = position as usize % RING;
                if self.held[place] == Some(position) {
                    continue;
                }
                // SAFETY: the new position is at most 15 past the committed tokens, so
                // the place held one at least 49 before them. The commands that can
                // still run are two passes back at most, and read from 35 before them.
                unsafe { self.rotations.whole().write(place * 2 * PAIRS, &rotation(position)) };
                self.held[place] = Some(position);
            }
            Ok(())
        }

        /// Makes room for `tokens` tokens, and gives the memory of all of them.
        pub fn reserve(&mut self, device: &Device, tokens: u64) -> io::Result<Vec<View>> {
            while (self.extents.len() as u64) * EXTENT_TOKENS < tokens {
                let extent = device.buffer(extent_bytes() as usize)?;
                assert!(self.extents.len() < PAGED_PLACE, "A sequence holds at most {MOST_TOKENS} tokens");
                // SAFETY: no command has read the place of a new extent.
                unsafe { self.addresses.whole().write(self.extents.len(), &[extent.whole().address()?]) };
                self.extents.push(extent);
            }
            Ok(self.extents.iter().map(Buffer::whole).collect())
        }

        /// Gives back the memory past `tokens` tokens. Every command that uses the
        /// cache has ended, and no token past them is committed.
        pub(crate) fn release(&mut self, tokens: u64) {
            self.extents.truncate(tokens.div_ceil(EXTENT_TOKENS) as usize);
        }

        /// The values of the first tokens in pages, for the kernels that store them.
        pub(crate) fn pages(&self) -> View {
            self.pages.whole()
        }

        /// The raw index keys of a block's last tokens, by position modulo four.
        pub(crate) fn open(&self, block: usize) -> io::Result<View> {
            self.open.view(block * OPEN_BYTES, OPEN_BYTES)
        }

        /// Where the product of `Attention::indexer_k` goes, for up to `ROWS` rows.
        pub fn index_rows(&self, block: usize) -> io::Result<View> {
            self.rows.view(block * ROW_BYTES, RAW_BYTES)
        }

        /// The raw index keys of a pass, and the place of its index keys.
        pub(super) fn index_views(&self, block: usize) -> io::Result<[View; 2]> {
            Ok([self.index_rows(block)?, self.rows.view(block * ROW_BYTES + RAW_BYTES, ROW_BYTES - RAW_BYTES)?])
        }

        /// What a block stores for the first `tokens` tokens, for comparisons.
        ///
        /// # Safety
        /// No command that writes the cache runs during the call.
        pub unsafe fn read(&self, block: usize, tokens: usize) -> io::Result<Read> {
            const PAGE: usize = 32;
            let mut read = Read::default();
            let (extent, heads, four) = (EXTENT_TOKENS as usize, KV_HEADS as usize, POOL as usize);
            // SAFETY: the caller keeps writers away.
            let paged = unsafe { self.pages.whole().read::<i8>(block * heads * PAGED * HEAD as usize, heads * PAGED * HEAD as usize) };
            let codes = heads * extent * HEAD as usize;
            for (index, buffer) in self.extents.iter().enumerate() {
                let count = tokens.saturating_sub(index * extent).min(extent);
                let region = buffer.view(block * REGION_BYTES as usize, REGION_BYTES as usize)?;
                // SAFETY: the caller keeps writers away.
                let (keys, values, scales, index_keys) = unsafe {
                    let scales = region.part(2 * codes, 2 * heads * extent * FLOAT)?.read::<f32>(0, 2 * heads * extent);
                    let index_keys = region.part(2 * codes + scales.len() * FLOAT, extent / POOL as usize * INDEX_WIDTH * 2)?;
                    (
                        region.read::<i8>(0, codes), region.read::<i8>(codes, codes), scales,
                        index_keys.read::<u16>(0, count / POOL as usize * INDEX_WIDTH),
                    )
                };
                for token in 0..count {
                    for head in 0..heads {
                        let (place, scale) = (head * extent + token, |part: usize| scales[(part * heads + head) * extent + token]);
                        let key = &keys[place * HEAD as usize..][..HEAD as usize];
                        read.keys.extend(key.iter().map(|&code| f32::from(code) * scale(0)));
                        // The values of four tokens lie together for each dimension.
                        let codes = &values[(head * extent + token / four * four) * HEAD as usize..];
                        read.values.extend((0..HEAD as usize).map(|i| f32::from(codes[i * four + token % four]) * scale(1)));
                        if index == 0 && token < PAGED {
                            let page = &paged[(head * PAGED + token / PAGE * PAGE) * HEAD as usize..];
                            read.paged_values.extend((0..HEAD as usize).map(|i| f32::from(page[i * PAGE + token % PAGE]) * scale(1)));
                        }
                    }
                }
                read.block_keys.extend(index_keys.iter().map(|&bits| f32::from_bits(u32::from(bits) << 16)));
            }
            Ok(read)
        }

        /// Writes index keys in BF16 from block of tokens `first` on, for tests and
        /// timings of long histories. `prepare` made room for them.
        ///
        /// # Safety
        /// No command that uses the cache runs during the call.
        pub unsafe fn write_block_keys(&self, block: usize, first: usize, keys: &[[u16; INDEX_WIDTH]]) -> io::Result<()> {
            let blocks = (EXTENT_TOKENS / u64::from(POOL)) as usize;
            let index = REGION_BYTES as usize - blocks * INDEX_WIDTH * size_of::<u16>();
            for (place, key) in (first..).zip(keys) {
                let region = self.extents[place / blocks].view(block * REGION_BYTES as usize + index, REGION_BYTES as usize - index)?;
                // SAFETY: the caller keeps commands away.
                unsafe { region.write(place % blocks * INDEX_WIDTH, key) };
            }
            Ok(())
        }

        /// The extent of the committed tokens' end, and the next one if it exists.
        fn around(&self, committed: u32) -> [View; 2] {
            let first = (u64::from(committed) / EXTENT_TOKENS) as usize;
            let next = (first + 1).min(self.extents.len() - 1);
            [self.extents[first].whole(), self.extents[next].whole()]
        }
    }

    /// Stored values as attention reads them, one token after the other.
    #[derive(Debug, Default)]
    pub struct Read {
        pub keys: Vec<f32>,
        pub values: Vec<f32>,
        /// The values of the first `PAGED` tokens as their pages hold them.
        pub paged_values: Vec<f32>,
        /// The index key of each complete block of four tokens.
        pub block_keys: Vec<f32>,
    }

    /// The products of a block's input rows, in f32.
    #[derive(Debug, Clone, Copy)]
    pub struct Products<'a> {
        /// `QUERY_WIDTH` values for each row.
        pub queries: &'a View,
        /// `KEY_WIDTH` values for each row.
        pub keys: &'a View,
        pub values: &'a View,
    }

    /// The rows of a pass in one attention block.
    #[derive(Debug, Clone, Copy)]
    pub struct Step<'a> {
        pub cache: &'a Cache,
        /// Below `BLOCKS`.
        pub block: usize,
        pub rows: &'a Rows,
        pub products: Products<'a>,
        /// The rotated queries, with room for `OUTPUT_WIDTH` values of f32 for each
        /// row. `store` writes them and `attend` reads them, in the order of the form.
        pub queries: &'a View,
    }

    /// `Attention::q_norm`, `Attention::k_norm` and `Attention::indexer_k_norm`.
    pub type Norms<'a> = [&'a View; 3];

    /// Builds a kernel, or several, for groups of 32, 16 or 8 SIMD groups, the first
    /// that the GPU can run. The macro `size` tells the source, and a given one is the
    /// only one tried. `build` takes the macros and the threads of a group.
    pub(super) fn in_largest_groups<T>(
        size: &str, macros: &[(&str, i64)], build: impl Fn(&[(&str, i64)], usize) -> io::Result<T>,
    ) -> io::Result<T> {
        let build = |simds: i64| {
            let mut macros: Vec<_> = macros.iter().copied().filter(|(name, _)| *name != size).collect();
            macros.push((size, simds));
            build(&macros, 32 * simds as usize)
        };
        match macros.iter().find(|(name, _)| *name == size) {
            Some((_, simds)) => build(*simds),
            // The first error says why, also when the source does not compile.
            None => build(32).or_else(|first| build(16).or_else(|_| build(8)).map_err(|_| first)),
        }
    }

    /// Rows times parts that the sums of a history's parts have room for.
    const PARTED: usize = 64;
    /// The most parts of a history.
    const PARTS: usize = 8;

    /// Queries that read the same keys in one group of the matrix units.
    const TILE: usize = 16;
    /// Tokens that a group of the matrix units reads at once.
    const TURN: usize = 256;

    /// How a pass attends.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Form {
        /// In registers. A group takes one query head, or two that read the same
        /// keys. A row of a tree has the bits of its plain step.
        Registers { heads: usize },
        /// In the matrix units, with queries and weights in BF16. A group takes 16
        /// queries that read the same keys, and one of `parts` of the history. More
        /// than one part takes a second dispatch, which joins them.
        Units { parts: usize },
    }

    impl Form {
        /// The form that takes the least time for the rows of a pass on an M5 Pro
        /// (QWEN4-34, and QWEN4-44 for the choice of blocks).
        pub fn new(rows: &Rows) -> Self {
            let (count, tokens) = (rows.count(), rows.longest());
            // Each row has its own 512 blocks, whatever the length of the history.
            if tokens > ATTENDED {
                return match count {
                    1 | 2 => Self::Registers { heads: count },
                    3 | 4 => Self::Units { parts: 8 },
                    5..=8 => Self::Units { parts: 4 },
                    _ => Self::Units { parts: 2 },
                };
            }
            let (heads, longest) = match count {
                1 => (1, 950),
                2 if tokens <= 95 => (1, 95),
                2 => (2, 790),
                3 => (2, 340),
                4 => (2, 300),
                _ => (2, 0),
            };
            if tokens <= longest {
                return Self::Registers { heads };
            }
            // Enough parts for each to read its tokens at once. More rows leave fewer
            // groups for the parts: 8 take the least time up to 4 rows, 4 up to 12.
            let most = match count {
                0..=4 => 8,
                5..=12 => 4,
                _ => 2,
            };
            let parts = (tokens as usize).div_ceil(TURN).next_power_of_two().min(most);
            Self::Units { parts }
        }
    }

    /// The kernels of the matrix units.
    #[derive(Debug)]
    struct Units {
        store: Pipeline,
        attend: Pipeline,
        /// Attends to the blocks that `choice` lists.
        chosen: Pipeline,
        join: Pipeline,
        /// The sums of each part, their highest score and their weight.
        partial: Buffer,
    }

    impl Units {
        /// With the lists of `choice`, a group takes one row and not two, because each
        /// row has blocks of its own.
        fn attend(&self, command: &mut Command, step: &Step<'_>, lists: Option<&View>, output: &View, parts: usize, later: Option<&View>) {
            let Step { cache, block, rows, products, queries } = *step;
            let count = rows.count();
            assert!((1..=PARTS).contains(&parts) && count * parts <= PARTED);
            let partial = self.partial.whole();
            let words = [table(block, rows), vec![parts as u32]].concat();
            let groups = parts * KV_HEADS as usize;
            if let Some(lists) = lists {
                command.dispatch(
                    &self.chosen, &[&cache.addresses.whole(), queries, products.queries, output, &partial, lists], &words,
                    count * groups,
                );
            } else {
                dispatch(
                    command, &self.attend, &[&cache.extents[0].whole(), queries, products.queries, output, &partial, &cache.pages()], &words, later,
                    (count * (HEADS / KV_HEADS) as usize).div_ceil(TILE) * groups,
                );
            }
            if parts > 1 {
                command.barrier();
                command.dispatch(&self.join, &[&partial, products.queries, output], &[parts as u32], count * HEADS as usize);
            }
        }
    }

    #[derive(Debug)]
    pub struct Kernels {
        store: Pipeline,
        /// For groups of one and of two query heads.
        attend: [Pipeline; 2],
        /// The same over the blocks that `Choice` lists.
        chosen: [Pipeline; 2],
        /// Only where the GPU has the matrix units.
        units: Option<Units>,
        form: Option<Form>,
        keep: Pipeline,
        /// Bytes of a value of an attended row.
        value: usize,
    }

    impl Kernels {
        pub fn new(device: &Device) -> io::Result<Self> {
            Self::compile(device, &[])
        }

        /// With the macros that the source lists. Without `SIMDS`, the attention takes
        /// the largest group that the GPU can run: 32 SIMD groups on an M5 Pro, fewer
        /// where a thread has fewer registers. A given `SIMDS` is the only one tried.
        /// The attention to every token and the one to chosen blocks take the same size,
        /// because the size changes the order of the sums and so the bits of a row.
        pub fn compile(device: &Device, macros: &[(&str, i64)]) -> io::Result<Self> {
            let value = |name| macros.iter().find(|(known, _)| *known == name).map(|(_, value)| *value);
            // Only the outputs of `attend` and `chosen` may add in another order.
            let library = if value("PRECISE") == Some(1) { Device::safe_library } else { Device::library };
            let [attend, chosen] = in_largest_groups("SIMDS", macros, |macros, threads| {
                let build = |heads, chosen| {
                    library(device, SOURCE, &[macros, &[("QUERIES", heads), ("CHOSEN", chosen)]].concat())?.pipeline("lwie_attention", threads)
                };
                Ok([[build(1, 0)?, build(2, 0)?], [build(1, 1)?, build(2, 1)?]])
            })?;
            let exact = device.safe_library(SOURCE, macros)?;
            let units = if device.name() == HARDWARE {
                let macros: Vec<_> = macros.iter().copied().chain([("TILE", TILE as i64)]).collect();
                let library = device.library(SOURCE, &macros)?;
                // One row has eight queries for each key head.
                let chosen: Vec<_> = macros.iter().copied().filter(|(name, _)| *name != "TILE").chain([("TILE", 8), ("CHOSEN", 1)]).collect();
                Some(Units {
                    store: device.safe_library(SOURCE, &macros)?.pipeline("lwie_attention_store", 32)?,
                    attend: library.pipeline("lwie_attention_units", 256)?,
                    chosen: device.library(&format!("{SOURCE}\n{CHOSEN_UNITS}"), &chosen)?.pipeline("lwie_attention_chosen", 256)?,
                    join: library.pipeline("lwie_attention_join", 32)?,
                    partial: device.buffer(PARTED * HEADS as usize * (HEAD as usize + 2) * FLOAT)?,
                })
            } else {
                None
            };
            Ok(Self {
                store: exact.pipeline("lwie_attention_store", 32)?,
                attend,
                chosen,
                units,
                form: None,
                keep: exact.pipeline("lwie_attention_keep", 32)?,
                value: if value("ROUNDED") == Some(1) { 2 } else { FLOAT },
            })
        }

        /// Runs every pass in one form, for tests, timings and passes that have to
        /// give the bits of a plain step. Panics on the matrix units of a GPU without
        /// them.
        pub fn always(self, form: Form) -> Self {
            assert!(matches!(form, Form::Registers { .. }) || self.units.is_some(), "This GPU has no matrix units");
            Self { form: Some(form), ..self }
        }

        /// Keeps the partial sums where `other` does. The two then never run at once.
        pub fn sharing(mut self, other: &Self) -> Self {
            if let (Some(own), Some(other)) = (&mut self.units, &other.units) {
                own.partial = other.partial.clone();
            }
            self
        }

        /// The form of a pass. A GPU without the matrix units takes registers. `store`
        /// writes the queries in the order that the form reads.
        fn choose(&self, rows: &Rows) -> Form {
            match self.form.unwrap_or_else(|| Form::new(rows)) {
                Form::Units { .. } if self.units.is_none() => Form::Registers { heads: rows.count().min(2) },
                form => form,
            }
        }

        /// The last word that a pass reads after `table`: the parts of the history in
        /// which its form attends.
        pub fn parts(&self, rows: &Rows) -> u32 {
            match self.choose(rows) {
                Form::Units { parts } => parts as u32,
                Form::Registers { .. } => 1,
            }
        }

        /// SIMD groups in one group of the attention in registers.
        pub fn simds(&self) -> i64 {
            self.attend[0].threads() as i64 / 32
        }

        /// Stores the keys and values of the rows, and writes `Step::queries`.
        pub fn store(&self, command: &mut Command, step: &Step<'_>, norms: Norms<'_>) -> io::Result<()> {
            self.store_with(command, step, norms, None)
        }

        /// As `store`. With `later`, the device finds the words of `table` there, and
        /// `parts` after them, when it comes to the step. `Step::rows` then gives only
        /// the number of rows, the committed tokens and the form.
        pub fn store_with(&self, command: &mut Command, step: &Step<'_>, norms: Norms<'_>, later: Option<&View>) -> io::Result<()> {
            let Step { cache, block, rows, products, queries } = *step;
            let count = rows.count();
            assert!(products.queries.length() >= count * QUERY_WIDTH * FLOAT);
            assert!(products.keys.length().min(products.values.length()) >= count * KEY_WIDTH * FLOAT);
            assert!(queries.length() >= count * OUTPUT_WIDTH * FLOAT);
            let [index_in, index_out] = cache.index_views(block)?;
            let [extent, next] = cache.around(rows.committed());
            let store = match (self.choose(rows), &self.units) {
                (Form::Units { .. }, Some(units)) => &units.store,
                _ => &self.store,
            };
            dispatch(command, store, &[
                products.queries, products.keys, products.values, norms[0], norms[1], norms[2],
                &cache.rotations.whole(), &index_in, &cache.open.view(block * OPEN_BYTES, OPEN_BYTES)?,
                queries, &index_out, &extent, &next, &cache.pages(),
            ], &table(block, rows), later, count * (HEADS + 2 * KV_HEADS + 1) as usize);
            Ok(())
        }

        /// Attends from each row to all the tokens it sees, at most `ATTENDED`.
        /// `output` takes `OUTPUT_WIDTH` values for each row, of f32, or of BF16 with
        /// the macro `ROUNDED`. A form with parts has a barrier inside.
        pub fn attend(&self, command: &mut Command, step: &Step<'_>, output: &View) {
            self.attend_with(command, step, output, None);
        }

        /// As `attend`, with the tree as in `store_with`.
        pub fn attend_with(&self, command: &mut Command, step: &Step<'_>, output: &View, later: Option<&View>) {
            assert!(step.rows.longest() <= ATTENDED, "A row that sees {} tokens has to choose among them", step.rows.longest());
            self.attend_to(command, step, None, output, later);
        }

        /// Attends to the blocks of `lists`, or to every token without them. Lists have
        /// no tree that comes later.
        pub(super) fn attend_to(&self, command: &mut Command, step: &Step<'_>, lists: Option<&View>, output: &View, later: Option<&View>) {
            assert!(lists.is_none() || later.is_none());
            let Step { cache, block, rows, products, queries } = *step;
            let count = rows.count();
            assert!(queries.length() >= count * OUTPUT_WIDTH * FLOAT && output.length() >= count * OUTPUT_WIDTH * self.value);
            assert!(products.queries.length() >= count * QUERY_WIDTH * FLOAT);
            let heads = match (self.choose(rows), &self.units) {
                (Form::Units { parts }, Some(units)) => return units.attend(command, step, lists, output, parts, later),
                (Form::Registers { heads }, _) => heads,
                _ => unreachable!("The units were asked of a GPU that has none"),
            };
            let (words, groups) = (table(block, rows), count * HEADS as usize / heads);
            if let Some(lists) = lists {
                let views = [&cache.addresses.whole(), queries, products.queries, output, lists];
                command.dispatch(&self.chosen[heads - 1], &views, &words, groups);
            } else {
                let views = [&cache.extents[0].whole(), queries, products.queries, output, &cache.pages()];
                dispatch(command, &self.attend[heads - 1], &views, &words, later, groups);
            }
        }

        /// Makes `last` and its ancestors committed tokens in every block. The other
        /// rows leave nothing that a later pass reads.
        pub fn keep(&self, command: &mut Command, cache: &Cache, rows: &Rows, last: usize) {
            let path = rows.path(last);
            // Rows of a chain are already in their places.
            let moves = path.iter().enumerate().any(|(depth, row)| depth != *row);
            let parts = if moves { 1 + KV_HEADS as usize } else { 1 };
            let [extent, next] = cache.around(rows.committed());
            command.dispatch(
                &self.keep, &[&cache.rows.whole(), &cache.open.whole(), &extent, &next, &cache.pages()],
                &kept_words(rows, Some(last)), BLOCKS * parts,
            );
        }

        /// As `keep`, for a pass of the next `committed` tokens whose kept rows are not
        /// known yet. The device takes `kept_words` from `later` when it comes to it.
        pub fn keep_later(&self, command: &mut Command, cache: &Cache, committed: u32, later: &View) {
            assert!(KEPT_WORDS * 4 <= later.length());
            if cache.extents.is_empty() {
                return; // No pass has stored a row.
            }
            let [extent, next] = cache.around(committed);
            command.dispatch::<u32>(
                &self.keep, &[&cache.rows.whole(), &cache.open.whole(), &extent, &next, &cache.pages(), later], &[],
                BLOCKS * (1 + KV_HEADS as usize),
            );
        }
    }

    /// The words of the table come as constants, or from memory at the same place.
    fn dispatch(command: &mut Command, pipeline: &Pipeline, views: &[&View], words: &[u32], later: Option<&View>, groups: usize) {
        match later {
            Some(table) => {
                assert!(TABLE_WORDS * 4 <= table.length());
                command.dispatch::<u32>(pipeline, &[views, &[table]].concat(), &[], groups);
            }
            None => command.dispatch(pipeline, views, words, groups),
        }
    }

    const _: () = assert!(REGION_BYTES * BLOCKS as u64 == extent_bytes());
}

/// The words of `table`, and the parts of the history that the matrix units take.
pub const TABLE_WORDS: usize = 2 + 3 * ROWS + 2;
/// The words of `kept_words`.
pub const KEPT_WORDS: usize = 5;

/// The block, the committed tokens, `ROWS` places for the tree, and the rows.
pub fn table(block: usize, rows: &Rows) -> Vec<u32> {
    assert!(block < BLOCKS);
    let mut words = vec![block as u32, rows.committed()];
    for row in 0..rows.count() {
        let [low, high] = rows.packed(row);
        words.extend([rows.path(row).len() as u32 - 1, low, high]);
    }
    words.resize(2 + 3 * ROWS, 0);
    words.push(rows.count() as u32);
    words
}

/// What makes `last` and its ancestors committed tokens, or no row.
pub fn kept_words(rows: &Rows, last: Option<usize>) -> [u32; KEPT_WORDS] {
    let (count, [low, high]) = last.map_or((0, [0; 2]), |last| (rows.path(last).len(), rows.packed(last)));
    [BLOCKS as u32, rows.committed(), count as u32, low, high]
}
