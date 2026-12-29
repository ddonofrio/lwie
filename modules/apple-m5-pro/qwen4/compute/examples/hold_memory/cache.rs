//! Puts bytes of the model into the system's file cache, or takes them out.

use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::path::Path;

const PROT_READ: c_int = 1;
const MAP_SHARED: c_int = 1;
const MS_INVALIDATE: c_int = 2;

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        length: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn msync(address: *mut c_void, length: usize, flags: c_int) -> c_int;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
}

/// Reads the first `bytes` of a file the usual way, which leaves them in the cache.
pub fn warm(path: &Path, bytes: u64) -> io::Result<()> {
    io::copy(&mut File::open(path)?.take(bytes), &mut io::sink()).map(drop)
}

/// Asks the system to forget the pages of a file. None of them has changes.
pub fn forget(path: &Path) -> io::Result<()> {
    let file = File::open(path)?;
    let length = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
    // SAFETY: a new mapping of a file, which nothing reads and which ends below.
    let address = unsafe {
        mmap(
            std::ptr::null_mut(),
            length,
            PROT_READ,
            MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    if address as isize == -1 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the mapping is live, and the calls take its whole length.
    let results = unsafe {
        [
            msync(address, length, MS_INVALIDATE),
            munmap(address, length),
        ]
    };
    if results == [0, 0] {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
