//! The token table outside the GPU's wired memory. The file keeps it mapped,
//! and a small resident buffer holds the rows that the session has read.
//!
//! A command wires every buffer that it binds, whole. Prompts and replies
//! read few of the 248,320 rows, so commands bind the resident rows and the
//! mapped table only serves a token that they lack.

use crate::{metal::Slice, qwen35::VOCABULARY};
use std::{cell::RefCell, io};

/// Bytes of one packed Q8_0 row.
pub const ROW_BYTES: usize = crate::embedding::ROW_BYTES;
/// Rows that the resident buffer holds: 136 MiB of the table's 1,031.
pub const HELD_ROWS: usize = 32_768;
/// Rows resident from the load on. Low IDs are the most frequent pieces, and
/// the draft vocabulary begins with the same ones.
pub const FIRST_ROWS: usize = 16_384;
/// A request that starts above this count begins again with the first rows.
const TRIM_ROWS: usize = HELD_ROWS / 4 * 3;
/// Marks an ID without a resident row, for the CPU and `lwie_mtp_embed_held`.
const ABSENT: u32 = u32::MAX;
const IDS: usize = VOCABULARY as usize;
/// Bytes of the device's list of the row that holds each ID.
pub const SLOT_BYTES: usize = IDS * size_of::<u32>();

/// Where a command finds the row of a token that only the GPU knows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceRows {
    /// Every row, by token ID.
    Whole(Slice),
    /// The resident rows and the row of each ID.
    Held { rows: Slice, slots: Slice },
}

/// CPU addresses of the mapped table and of the two shared buffers.
#[derive(Clone, Copy)]
pub(crate) struct Memory {
    pub table: *const u8,
    pub rows: *mut u8,
    pub slots: *mut u8,
}

struct Held {
    rows: Slice,
    slots: Slice,
    state: RefCell<State>,
}

struct State {
    memory: Option<Memory>,
    /// The resident row of each ID.
    row: Vec<u32>,
    /// The ID of each resident row.
    ids: Vec<u32>,
    /// A token found the resident rows full since the last trim.
    spilled: bool,
    /// Trims so far. A list of held IDs is complete only until the next one.
    trims: usize,
}

pub struct EmbeddingTable {
    whole: Slice,
    held: Option<Held>,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

impl EmbeddingTable {
    /// A table that every command binds whole.
    pub fn resident(whole: Slice) -> Self {
        Self { whole, held: None }
    }

    /// A mapped table with resident rows. Nothing is held before `attach`.
    pub fn mapped(whole: Slice, rows: Slice, slots: Slice) -> Self {
        let state = State {
            memory: None,
            row: vec![ABSENT; IDS],
            ids: Vec::new(),
            spilled: false,
            trims: 0,
        };
        Self {
            whole,
            held: Some(Held {
                rows,
                slots,
                state: RefCell::new(state),
            }),
        }
    }

    /// The whole table's binding.
    pub fn whole(&self) -> Slice {
        self.whole
    }

    /// The buffers that hold the resident rows and the row of each ID.
    pub fn held_buffers(&self) -> Option<[Slice; 2]> {
        self.held.as_ref().map(|h| [h.rows, h.slots])
    }

    /// Resident rows, or `None` for a table bound whole.
    pub fn held_rows(&self) -> Option<usize> {
        self.held.as_ref().map(|h| h.state.borrow().ids.len())
    }

    /// Give the table its memory and hold the first rows.
    ///
    /// # Safety
    /// `table` is readable for the whole table, `rows` writable for
    /// `HELD_ROWS` rows and `slots` for `SLOT_BYTES`, aligned to four bytes,
    /// until the last use of this table. Only it writes the two buffers.
    pub(crate) unsafe fn attach(&self, memory: Memory) {
        let Some(held) = &self.held else { return };
        let mut state = held.state.borrow_mut();
        state.memory = Some(memory);
        // SAFETY: the caller's promise; every byte set means `ABSENT`.
        unsafe { std::ptr::write_bytes(memory.slots, 0xff, SLOT_BYTES) };
        for id in 0..FIRST_ROWS as u32 {
            state.hold(id);
        }
    }

    /// Bind the rows of `ids` for one dispatch: the binding, with each ID in
    /// `ids` replaced by its row there. The rows it adds are free ones, so
    /// commands in flight keep theirs.
    pub(crate) fn locate(&self, ids: &mut [u32]) -> io::Result<Slice> {
        if ids.iter().any(|&id| u64::from(id) >= VOCABULARY) {
            return Err(invalid("Invalid embedding token"));
        }
        let Some(held) = &self.held else {
            return Ok(self.whole);
        };
        let mut state = held.state.borrow_mut();
        if !state.hold_all(ids) {
            return Ok(self.whole);
        }
        for id in ids {
            *id = state.row[*id as usize];
        }
        Ok(held.rows)
    }

    /// Hold the rows of `ids`, for tokens that the GPU will choose among them.
    pub(crate) fn hold(&self, ids: &[u32]) {
        if let Some(held) = &self.held {
            held.state.borrow_mut().hold_all(ids);
        }
    }

    /// Trims so far, to keep beside a list of IDs passed to `hold`.
    pub(crate) fn trims(&self) -> usize {
        self.held.as_ref().map_or(0, |h| h.state.borrow().trims)
    }

    /// Whether every new token has found room for its row since the last trim.
    pub(crate) fn has_room(&self) -> bool {
        self.held
            .as_ref()
            .is_some_and(|h| !h.state.borrow().spilled)
    }

    /// Whether `id` had no resident row when `held` rows were held. Rows only
    /// follow each other between trims, so a later one says that it did not.
    pub(crate) fn lacked(&self, id: u32, held: usize) -> bool {
        self.held.as_ref().is_some_and(|h| {
            h.state
                .borrow()
                .row
                .get(id as usize)
                .is_some_and(|&row| row as usize >= held)
        })
    }

    /// Drop the rows of `ids` as a trim does, for a device check.
    #[cfg(all(test, feature = "sequences", feature = "mtp", feature = "kv-fp16"))]
    pub(crate) fn forget(&self, ids: &[u32]) {
        let mut state = self.held.as_ref().unwrap().state.borrow_mut();
        for &id in ids {
            state.set_row(id, ABSENT);
        }
        state.trims += 1;
    }

    /// The binding for a token that the GPU chooses. `listed` says that it
    /// chooses among IDs passed to `hold` since the last trim, or that the
    /// caller looks for tokens without a row afterwards.
    pub fn device_rows(&self, listed: bool) -> DeviceRows {
        match &self.held {
            Some(held) if listed && !held.state.borrow().spilled => DeviceRows::Held {
                rows: held.rows,
                slots: held.slots,
            },
            _ => DeviceRows::Whole(self.whole),
        }
    }

    /// Make room for a new request. No command may be in flight. With `full`,
    /// wait until a token has found no room.
    pub(crate) fn trim(&self, full: bool) {
        let Some(held) = &self.held else { return };
        let mut state = held.state.borrow_mut();
        if if full {
            !state.spilled
        } else {
            state.ids.len() <= TRIM_ROWS
        } {
            return;
        }
        while state.ids.len() > FIRST_ROWS {
            let id = state.ids.pop().unwrap();
            state.set_row(id, ABSENT);
        }
        state.spilled = false;
        state.trims += 1;
    }
}

impl State {
    fn hold_all(&mut self, ids: &[u32]) -> bool {
        // Ask for the pages together, so that a cold file is read ahead.
        if let (Some(memory), true) = (self.memory, ids.len() > 1) {
            for &id in ids {
                if self.row.get(id as usize) == Some(&ABSENT) {
                    will_need(memory.table, id as usize * ROW_BYTES, ROW_BYTES);
                }
            }
        }
        let held = ids.iter().fold(true, |all, &id| self.hold(id) && all);
        self.spilled |= !held;
        held
    }

    fn hold(&mut self, id: u32) -> bool {
        match self.row.get(id as usize) {
            Some(&ABSENT) => (),
            found => return found.is_some(),
        }
        let (Some(memory), at) = (self.memory, self.ids.len()) else {
            return false;
        };
        if at == HELD_ROWS {
            return false;
        }
        // SAFETY: `attach`'s promise, with `id` in the vocabulary and `at`
        // below `HELD_ROWS`. No command reads a row before it has an ID.
        unsafe {
            std::ptr::copy_nonoverlapping(
                memory.table.add(id as usize * ROW_BYTES),
                memory.rows.add(at * ROW_BYTES),
                ROW_BYTES,
            );
        }
        self.ids.push(id);
        self.set_row(id, at as u32);
        true
    }

    fn set_row(&mut self, id: u32, row: u32) {
        self.row[id as usize] = row;
        // SAFETY: `attach`'s promise, with `id` in the vocabulary.
        if let Some(memory) = self.memory {
            unsafe {
                memory
                    .slots
                    .cast::<u32>()
                    .add(id as usize)
                    .write(row.to_le())
            };
        }
    }
}

/// Ask the system to read `len` mapped bytes at `offset` ahead of their use.
/// It is advice: a failure only means a later page fault.
pub(crate) fn will_need(base: *const u8, offset: usize, len: usize) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        extern "C" {
            fn madvise(address: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const WILL_NEED: i32 = 3;
        let start = base as usize + offset;
        let page = start & !(PAGE - 1);
        // SAFETY: the range lies in the caller's mapping and is only advised.
        unsafe { madvise(page as *mut _, start + len - page, WILL_NEED) };
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let _ = (base, offset, len);
}

/// Page size of Apple silicon.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) const PAGE: usize = 16_384;

#[cfg(test)]
mod tests {
    use super::*;

    const WHOLE: Slice = Slice {
        buffer: 1,
        byte_offset: 32,
    };
    const ROWS: Slice = Slice {
        buffer: 2,
        byte_offset: 0,
    };
    const SLOTS: Slice = Slice {
        buffer: 3,
        byte_offset: 0,
    };

    struct Bench {
        table: EmbeddingTable,
        source: Vec<u8>,
        rows: Vec<u8>,
        slots: Vec<u32>,
    }

    /// A sparse table whose rows each begin with their own ID.
    fn bench() -> Bench {
        let mut b = Bench {
            table: EmbeddingTable::mapped(WHOLE, ROWS, SLOTS),
            source: vec![0; IDS * ROW_BYTES],
            rows: vec![0; HELD_ROWS * ROW_BYTES],
            slots: vec![0; IDS],
        };
        for id in 0..IDS {
            b.source[id * ROW_BYTES..][..4].copy_from_slice(&(id as u32).to_le_bytes());
        }
        let memory = Memory {
            table: b.source.as_ptr(),
            rows: b.rows.as_mut_ptr(),
            slots: b.slots.as_mut_ptr().cast(),
        };
        unsafe { b.table.attach(memory) };
        b
    }

    impl Bench {
        fn id_at(&self, row: u32) -> u32 {
            u32::from_le_bytes(
                self.rows[row as usize * ROW_BYTES..][..4]
                    .try_into()
                    .unwrap(),
            )
        }
    }

    #[test]
    fn a_located_row_holds_the_bytes_of_its_token() {
        let b = bench();
        assert_eq!(b.table.held_rows(), Some(FIRST_ROWS));
        let ids = [5, 200_000, 248_319, 200_000, 16_384];
        let mut rows = ids;
        assert_eq!(b.table.locate(&mut rows).unwrap(), ROWS);
        assert_eq!(rows.map(|row| b.id_at(row)), ids);
        // The device's list agrees, and a repeated token takes no second row.
        assert_eq!(ids.map(|id| b.slots[id as usize]), rows);
        assert_eq!(b.table.held_rows(), Some(FIRST_ROWS + 3));
        assert_eq!(b.slots[100_000], ABSENT);
        let now = b.table.held_rows().unwrap();
        assert!(b.table.lacked(100_000, now) && !b.table.lacked(200_000, now));
        // A token held after a command lacked its row there.
        b.table.hold(&[100_000]);
        assert!(
            b.table.lacked(100_000, now)
                && !b.table.lacked(100_000, now + 1)
                && !b.table.lacked(200_000, now)
        );
        assert!(b.table.locate(&mut [VOCABULARY as u32]).is_err());
    }

    #[test]
    fn a_full_buffer_falls_back_to_the_whole_table_until_a_trim() {
        let b = bench();
        let listed = DeviceRows::Held {
            rows: ROWS,
            slots: SLOTS,
        };
        for id in FIRST_ROWS as u32..HELD_ROWS as u32 {
            b.table.locate(&mut [id]).unwrap();
        }
        assert_eq!(b.table.device_rows(true), listed);
        assert_eq!(b.table.device_rows(false), DeviceRows::Whole(WHOLE));

        let mut ids = [7, 240_000];
        assert_eq!(b.table.locate(&mut ids).unwrap(), WHOLE);
        assert_eq!(ids, [7, 240_000], "The whole table is read by token ID");
        assert_eq!(b.table.device_rows(true), DeviceRows::Whole(WHOLE));
        assert!(!b.table.has_room() && b.table.lacked(240_000, HELD_ROWS));
        // Held tokens still avoid the whole table.
        assert_eq!(b.table.locate(&mut [7]).unwrap(), ROWS);

        b.table.trim(true);
        assert_eq!(
            (b.table.held_rows(), b.table.trims()),
            (Some(FIRST_ROWS), 1)
        );
        assert_eq!(b.slots[FIRST_ROWS], ABSENT);
        assert_eq!(b.table.device_rows(true), listed);
        let mut ids = [240_000];
        assert_eq!(b.table.locate(&mut ids).unwrap(), ROWS);
        assert_eq!(b.id_at(ids[0]), 240_000);
    }

    #[test]
    fn a_trim_keeps_the_rows_of_a_short_session() {
        let b = bench();
        b.table.hold(&[90_000]);
        b.table.trim(false);
        assert_eq!(
            (b.table.held_rows(), b.table.trims()),
            (Some(FIRST_ROWS + 1), 0)
        );
        assert_eq!(b.id_at(b.slots[90_000]), 90_000);
    }

    #[test]
    fn several_sequences_keep_their_rows_until_one_finds_no_room() {
        let b = bench();
        for id in FIRST_ROWS as u32..HELD_ROWS as u32 {
            b.table.hold(&[id]);
        }
        b.table.trim(true);
        assert_eq!((b.table.held_rows(), b.table.trims()), (Some(HELD_ROWS), 0));
        b.table.hold(&[240_000]);
        b.table.trim(true);
        assert_eq!(
            (b.table.held_rows(), b.table.trims()),
            (Some(FIRST_ROWS), 1)
        );
    }

    #[test]
    fn a_resident_table_is_always_bound_whole() {
        let table = EmbeddingTable::resident(WHOLE);
        let mut ids = [7, 240_000];
        assert_eq!(table.locate(&mut ids).unwrap(), WHOLE);
        assert_eq!((ids, table.held_rows()), ([7, 240_000], None));
        assert!(!table.has_room() && !table.lacked(240_000, 0));
        assert_eq!(table.device_rows(true), DeviceRows::Whole(WHOLE));
    }
}
