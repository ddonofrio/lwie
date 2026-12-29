//! Brings the rows of the n-gram table from the SSD, and keeps recent ones.
//!
//! Two or three tokens choose eight rows at once, so the cache holds groups of
//! eight. Whether a group is present is one question instead of eight.

use crate::files::skip_cache;
use crate::gguf::Directory;
use crate::qwen4::{Ngram, NGRAM_HEADS, NGRAM_SIZE, NGRAM_WIDTH};
use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};

/// A row of the table: 128 values in IQ4_NL.
pub const ROW_BYTES: usize = NGRAM_WIDTH as usize / 32 * 18;
/// Groups of a token: the one of two tokens, then the one of three.
pub const GROUPS: usize = NGRAM_SIZE - 1;
const GROUP_ROWS: usize = NGRAM_HEADS / GROUPS;
const GROUP_BYTES: usize = GROUP_ROWS * ROW_BYTES;
/// The packed rows of a token, in the order of the heads.
pub const TOKEN_BYTES: usize = NGRAM_HEADS * ROW_BYTES;

/// The end of a text. It also stands before every text.
pub const END_TOKEN: u32 = 248_044;

/// A token and the two before it, as the table reads them. An end token hides
/// everything before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window([u32; NGRAM_SIZE]);

impl Window {
    /// Before the first token.
    pub const START: Self = Self([END_TOKEN; NGRAM_SIZE]);

    /// The window of `token` when it follows this one.
    pub fn then(self, token: u32) -> Self {
        let [last, before, _] = self.0;
        Self([
            token,
            last,
            if last == END_TOKEN { END_TOKEN } else { before },
        ])
    }

    /// One number for each group, and never zero.
    fn keys(self) -> [u64; GROUPS] {
        const BITS: u32 = 21;
        const NONE: u32 = (1 << BITS) - 1;
        let [token, last, before] = self.0;
        debug_assert!(self.0.iter().all(|&token| token < NONE));
        [NONE, before].map(|third| {
            1 + (u64::from(token) | u64::from(last) << BITS | u64::from(third) << (2 * BITS))
        })
    }
}

/// The constants that turn tokens into row numbers.
#[derive(Debug, Clone, Copy)]
struct Hash {
    multipliers: [u64; NGRAM_SIZE],
    offsets: [u64; NGRAM_HEADS],
    sizes: [u64; NGRAM_HEADS],
}

impl Hash {
    fn rows(&self, window: Window, group: usize) -> [u64; GROUP_ROWS] {
        let mixed = window
            .0
            .iter()
            .zip(self.multipliers)
            .take(group + 2)
            .fold(0, |mixed, (&token, multiplier)| {
                mixed ^ u64::from(token).wrapping_mul(multiplier)
            });
        std::array::from_fn(|index| {
            let head = group * GROUP_ROWS + index;
            mixed % self.sizes[head] + self.offsets[head]
        })
    }
}

/// How rows are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reads {
    /// Threads that read at once, the calling one included.
    pub readers: usize,
    /// Reads start and end at multiples of this, up to `MOST_BLOCK`. At 1 they
    /// take the bytes of the row alone.
    pub block: usize,
    /// Whether reads go through the system's file cache.
    pub file_cache: bool,
    /// Whether a fetch takes its rows in the order of the file. Those that start
    /// in the same block then cost one read.
    pub sorted: bool,
}

pub const MOST_BLOCK: usize = 16_384;

impl Default for Reads {
    fn default() -> Self {
        Self {
            readers: 48,
            block: 4096,
            file_cache: false,
            sorted: true,
        }
    }
}

/// The groups that a fetch asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fetched {
    pub groups: usize,
    /// Those read from the SSD. A group that a fetch needs twice is read once.
    pub read: usize,
}

#[derive(Debug)]
pub struct RowStore {
    hash: Hash,
    cache: Cache,
    readers: Readers,
}

impl RowStore {
    /// `cache_bytes` bounds the memory of the cached rows and their index.
    pub fn open(
        directory: &Directory,
        ngram: &Ngram<'_>,
        cache_bytes: u64,
        reads: Reads,
    ) -> io::Result<Self> {
        let invalid =
            |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_owned());
        if reads.readers == 0 || !reads.block.is_power_of_two() || reads.block > MOST_BLOCK {
            return Err(invalid(
                "The n-gram table needs a reader, and blocks of a power of two up to 16,384 bytes",
            ));
        }
        let wrong = |_| invalid("The n-gram arrays have another length");
        let hash = Hash {
            multipliers: ngram.layer_multipliers.try_into().map_err(wrong)?,
            offsets: ngram.head_offsets.try_into().map_err(wrong)?,
            sizes: ngram.head_vocab_sizes.try_into().map_err(wrong)?,
        };
        let rows = ngram.table.bytes / ROW_BYTES as u64;
        if hash.offsets.iter().zip(hash.sizes).any(|(offset, size)| {
            size == 0 || offset.checked_add(size).is_none_or(|end| end > rows)
        }) {
            return Err(invalid("The n-gram heads extend past the table"));
        }
        let path = &directory.parts[ngram.table.part].path;
        let open = || {
            let file = File::open(path)?;
            if !reads.file_cache {
                skip_cache(&file)?;
            }
            Ok(file)
        };
        let file = open().map_err(|error: io::Error| {
            io::Error::new(error.kind(), format!("{}: {error}", path.display()))
        })?;
        let table = Table {
            file,
            start: ngram.table.offset,
            block: reads.block as u64,
        };
        Ok(Self {
            hash,
            cache: Cache::new(cache_bytes),
            readers: Readers::new(table, reads)?,
        })
    }

    /// The table rows of a token, one for each head.
    pub fn rows(&self, window: Window) -> [u64; NGRAM_HEADS] {
        let groups: [_; GROUPS] = std::array::from_fn(|group| self.hash.rows(window, group));
        std::array::from_fn(|head| groups[head / GROUP_ROWS][head % GROUP_ROWS])
    }

    /// Lets this many threads read at once from now on. 0 is the number of `Reads::default`.
    pub fn set_readers(&mut self, count: usize) -> io::Result<()> {
        self.readers.set(if count == 0 {
            Reads::default().readers
        } else {
            count
        })
    }

    /// Drops every cached row, so that the next fetch reads all of its own. For measurements.
    pub fn forget(&mut self) {
        self.cache.keys.fill([0; WAYS]);
    }

    /// Writes `TOKEN_BYTES` for each window, and returns when all are there.
    pub fn fetch(&mut self, windows: &[Window], output: &mut [u8]) -> io::Result<Fetched> {
        assert_eq!(
            output.len(),
            windows.len() * TOKEN_BYTES,
            "The output holds the rows of each window"
        );
        let groups = output.as_chunks_mut::<GROUP_BYTES>().0;
        self.cache.clock += 1;
        let mut absent = Vec::new();
        for (index, group) in groups.iter_mut().enumerate() {
            let key = windows[index / GROUPS].keys()[index % GROUPS];
            match self.cache.find(key) {
                Some(rows) => group.copy_from_slice(rows),
                None => absent.push((key, index)),
            }
        }
        absent.sort_unstable();
        let same: Vec<_> = absent.chunk_by(|a, b| a.0 == b.0).collect();
        let wanted = same
            .iter()
            .flat_map(|uses| {
                let index = uses[0].1;
                self.hash.rows(windows[index / GROUPS], index % GROUPS)
            })
            .collect();
        self.readers.read(wanted, |place, row| {
            groups[same[place / GROUP_ROWS][0].1][place % GROUP_ROWS * ROW_BYTES..][..ROW_BYTES]
                .copy_from_slice(row);
        })?;
        for uses in &same {
            let (key, first) = uses[0];
            let rows = groups[first];
            self.cache.insert(key, &rows);
            for &(_, index) in &uses[1..] {
                groups[index] = rows;
            }
        }
        Ok(Fetched {
            groups: groups.len(),
            read: same.len(),
        })
    }
}

/// Groups that can take the place of one another.
const WAYS: usize = 8;

/// The groups used last, in sets of `WAYS`. The key picks the set, and in a full
/// set the group unused for longest leaves.
#[derive(Debug)]
struct Cache {
    /// Zero is an empty place.
    keys: Vec<[u64; WAYS]>,
    /// The fetch that last used each group.
    used: Vec<[u32; WAYS]>,
    rows: Vec<u8>,
    clock: u32,
}

impl Cache {
    fn new(bytes: u64) -> Self {
        let set = WAYS * (GROUP_BYTES + size_of::<u64>() + size_of::<u32>());
        let sets = (bytes as usize / set).max(1);
        Self {
            keys: vec![[0; WAYS]; sets],
            used: vec![[0; WAYS]; sets],
            rows: vec![0; sets * WAYS * GROUP_BYTES],
            clock: 0,
        }
    }

    fn set(&self, key: u64) -> usize {
        // The high half of the product depends on every bit of the key.
        let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32;
        ((mixed * self.keys.len() as u64) >> 32) as usize
    }

    fn find(&mut self, key: u64) -> Option<&[u8]> {
        let set = self.set(key);
        let way = self.keys[set].iter().position(|&held| held == key)?;
        self.used[set][way] = self.clock;
        Some(&self.rows[(set * WAYS + way) * GROUP_BYTES..][..GROUP_BYTES])
    }

    fn insert(&mut self, key: u64, rows: &[u8]) {
        let set = self.set(key);
        let way = (0..WAYS)
            .min_by_key(|&way| self.used[set][way])
            .expect("a set has ways");
        self.keys[set][way] = key;
        self.used[set][way] = self.clock;
        self.rows[(set * WAYS + way) * GROUP_BYTES..][..GROUP_BYTES].copy_from_slice(rows);
    }
}

type Row = [u8; ROW_BYTES];

#[derive(Debug)]
struct Table {
    file: File,
    /// Where the first row starts in the file.
    start: u64,
    block: u64,
}

/// Whole blocks around one row. The system can fill page-aligned memory straight from the SSD.
#[repr(align(16384))]
#[derive(Debug)]
struct Blocks([u8; 2 * MOST_BLOCK]);

impl Blocks {
    fn new() -> Box<Self> {
        Box::new(Self([0; 2 * MOST_BLOCK]))
    }
}

impl Table {
    fn block_of(&self, row: u64) -> u64 {
        (self.start + row * ROW_BYTES as u64) / self.block
    }

    /// Reads rows that start in the same block, in the order of the file.
    fn read(
        &self,
        rows: &[(u64, usize)],
        blocks: &mut Blocks,
        found: &mut Vec<(usize, Row)>,
    ) -> io::Result<()> {
        let from = self.block_of(rows[0].0) * self.block;
        let skip = |row: u64| (self.start + row * ROW_BYTES as u64 - from) as usize;
        let end = skip(rows[rows.len() - 1].0) + ROW_BYTES;
        let length = end.next_multiple_of(self.block as usize);
        // The last block of the file can be short.
        let mut held = 0;
        while held < end {
            match self
                .file
                .read_at(&mut blocks.0[held..length], from + held as u64)
            {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "The n-gram table ends early",
                    ))
                }
                Ok(bytes) => held += bytes,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        found.extend(rows.iter().map(|&(row, place)| {
            (
                place,
                blocks.0[skip(row)..][..ROW_BYTES]
                    .try_into()
                    .expect("a row has this length"),
            )
        }));
        Ok(())
    }
}

/// What a thread read, with the place of each row in its batch.
type Found = io::Result<Vec<(usize, Row)>>;

/// The rows of one fetch with their places in it. The threads take a run after another.
#[derive(Debug)]
struct Batch {
    rows: Vec<(u64, usize)>,
    /// Rows that one read brings.
    runs: Vec<Range<usize>>,
    next: AtomicUsize,
}

impl Batch {
    fn new(rows: Vec<u64>, table: &Table, sorted: bool) -> Self {
        let mut rows: Vec<_> = rows.into_iter().zip(0..).collect();
        let mut runs: Vec<Range<usize>> = Vec::new();
        if sorted {
            rows.sort_unstable();
        }
        for (index, &(row, _)) in rows.iter().enumerate() {
            match runs.last_mut() {
                Some(run) if sorted && table.block_of(rows[run.start].0) == table.block_of(row) => {
                    run.end = index + 1
                }
                _ => runs.push(index..index + 1),
            }
        }
        Self {
            rows,
            runs,
            next: AtomicUsize::new(0),
        }
    }

    /// Reads until no run is left. An error leaves none for the other threads.
    fn work(&self, table: &Table, blocks: &mut Blocks) -> Found {
        let mut found = Vec::new();
        loop {
            let Some(run) = self.runs.get(self.next.fetch_add(1, Ordering::Relaxed)) else {
                return Ok(found);
            };
            table
                .read(&self.rows[run.clone()], blocks, &mut found)
                .inspect_err(|_| self.next.store(self.runs.len(), Ordering::Relaxed))?;
        }
    }
}

/// The threads that read. They wait for batches and end when this drops.
#[derive(Debug)]
struct Readers {
    table: Arc<Table>,
    sorted: bool,
    blocks: Box<Blocks>,
    helpers: Vec<(mpsc::Sender<Work>, JoinHandle<()>)>,
    /// Those that take part in a batch.
    used: usize,
}

/// A batch, and where a thread sends what it read.
type Work = (Arc<Batch>, mpsc::Sender<Found>);

impl Readers {
    fn new(table: Table, reads: Reads) -> io::Result<Self> {
        let mut readers = Self {
            table: Arc::new(table),
            sorted: reads.sorted,
            blocks: Blocks::new(),
            helpers: Vec::new(),
            used: 0,
        };
        readers.set(reads.readers)?;
        Ok(readers)
    }

    /// Lets `count` threads take part, the calling one included, and starts those that lack.
    /// A thread that takes no part sleeps in its channel until a batch needs it or this drops.
    fn set(&mut self, count: usize) -> io::Result<()> {
        self.used = count.saturating_sub(1);
        for index in self.helpers.len() + 1..count {
            let (sender, batches) = mpsc::channel::<Work>();
            let table = self.table.clone();
            let run = move || {
                let mut blocks = Blocks::new();
                while let Ok((batch, found)) = batches.recv() {
                    // After an error the caller no longer listens.
                    let _ = found.send(batch.work(&table, &mut blocks));
                }
            };
            self.helpers.push((
                sender,
                thread::Builder::new()
                    .name(format!("ngram-{index}"))
                    .spawn(run)?,
            ));
        }
        Ok(())
    }

    /// Reads every row and shows each one with its place in `rows`.
    fn read(&mut self, rows: Vec<u64>, mut see: impl FnMut(usize, &Row)) -> io::Result<()> {
        let count = rows.len();
        if count == 0 {
            return Ok(());
        }
        let (sender, found) = mpsc::channel();
        let batch = Arc::new(Batch::new(rows, &self.table, self.sorted));
        // The calling thread reads too.
        for (helper, _) in self
            .helpers
            .iter()
            .take(self.used.min(batch.runs.len() - 1))
        {
            // The others read the rows of a thread that is gone.
            let _ = helper.send((batch.clone(), sender.clone()));
        }
        let _ = sender.send(batch.work(&self.table, &mut self.blocks));
        // The channel closes with the last thread that still reads.
        drop(sender);
        // A thread that wakes late finds no run left. The fetch does not wait for it.
        let mut left = count;
        while left > 0 {
            let read = found
                .recv()
                .map_err(|_| io::Error::other("A reader of the n-gram table ended early"))??;
            left -= read.len();
            read.iter().for_each(|(place, row)| see(*place, row));
        }
        Ok(())
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        for (sender, helper) in self.helpers.drain(..) {
            drop(sender);
            let _ = helper.join();
        }
    }
}
