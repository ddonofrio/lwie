//! The token table of a model file, mapped for the CPU and for commands that
//! need a row outside the resident ones (`crate::embedding_table`).

use super::{lwie_metal_mapped_buffer, OwnedMetal};
use crate::{
    embedding_table::{will_need, PAGE, ROW_BYTES},
    gguf::Directory,
    qwen35::VOCABULARY,
};
use std::{
    ffi::c_void,
    fs::File,
    io::{BufReader, Cursor, Read, Seek},
    os::fd::{AsRawFd, RawFd},
    ptr,
};

/// Where a model is read from.
pub trait ModelSource: Read + Seek {
    /// The file behind it, whose token table can stay mapped.
    fn file(&self) -> Option<&File> {
        None
    }
}

impl ModelSource for File {
    fn file(&self) -> Option<&File> {
        Some(self)
    }
}

impl ModelSource for BufReader<File> {
    fn file(&self) -> Option<&File> {
        Some(self.get_ref())
    }
}

impl<T: AsRef<[u8]>> ModelSource for Cursor<T> {}

const TABLE_BYTES: usize = VOCABULARY as usize * ROW_BYTES;

extern "C" {
    fn mmap(
        address: *mut c_void,
        len: usize,
        protection: i32,
        flags: i32,
        fd: RawFd,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, len: usize) -> i32;
}
const READ: i32 = 1;
const SHARED: i32 = 1;

/// The file's pages that hold the table.
pub(super) struct Mapping {
    base: *mut c_void,
    len: usize,
    offset: usize,
}

impl Mapping {
    pub fn table(&self) -> *const u8 {
        self.base.cast::<u8>().wrapping_add(self.offset)
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this mapping's own range, whose Metal buffer is released.
        unsafe { munmap(self.base, self.len) };
    }
}

/// The table's first page in the file and its bytes from there.
#[derive(Clone, Copy)]
pub(super) struct Place {
    start: i64,
    pub offset: usize,
}

/// Where the file holds the table. `None` leaves the caller to load it as any
/// other weight.
pub(super) fn place(file: &File, file_len: u64, directory: &Directory) -> Option<Place> {
    let tensor = directory
        .tensors
        .iter()
        .find(|t| t.name.as_str() == "token_embd.weight")?;
    // The binding of the whole model checks the shape and reports an error.
    let end = tensor.offset.checked_add(TABLE_BYTES as u64)?;
    if tensor.bytes != TABLE_BYTES as u64 || end > file_len || file.metadata().ok()?.len() < end {
        return None;
    }
    let start = tensor.offset & !(PAGE as u64 - 1);
    Some(Place {
        start: i64::try_from(start).ok()?,
        offset: (tensor.offset - start) as usize,
    })
}

/// Map the table and wrap its pages in a Metal buffer. `None` leaves the
/// caller to load it as any other weight.
pub(super) fn map(
    file: &File,
    Place { start, offset }: Place,
    device: *const c_void,
) -> Option<(Mapping, OwnedMetal)> {
    let len = (offset + TABLE_BYTES).next_multiple_of(PAGE);
    // SAFETY: a new read-only mapping of an open file.
    let base = unsafe { mmap(ptr::null_mut(), len, READ, SHARED, file.as_raw_fd(), start) };
    if base as isize == -1 {
        return None;
    }
    let mapping = Mapping { base, len, offset };
    // SAFETY: whole pages, mapped until after the buffer's release.
    let buffer = unsafe { lwie_metal_mapped_buffer(device, base, len) };
    if buffer.is_null() {
        return None;
    }
    // Read the file ahead, as evictable cache, for the rows to come.
    will_need(mapping.table(), 0, TABLE_BYTES);
    Some((mapping, OwnedMetal(buffer)))
}
