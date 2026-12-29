//! Reads spans of the model's files into memory that the caller owns.

use crate::gguf::{Directory, Tensor};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;

/// Both files, open for reads that stay out of the system's file cache on macOS.
/// Pages that another reader left in the cache are still taken from there.
/// The weights end in device memory, and a second copy would take room from it.
#[derive(Debug)]
pub struct ModelFiles(Vec<File>);

impl ModelFiles {
    pub fn open(directory: &Directory) -> io::Result<Self> {
        directory
            .parts
            .iter()
            .map(|part| {
                let open = || {
                    let file = File::open(&part.path)?;
                    skip_cache(&file)?;
                    Ok(file)
                };
                open().map_err(|error: io::Error| {
                    io::Error::new(error.kind(), format!("{}: {error}", part.path.display()))
                })
            })
            .collect::<io::Result<_>>()
            .map(Self)
    }

    /// Fills `output` with the tensor's bytes from byte `start` on. Threads can read at once.
    pub fn read(&self, tensor: &Tensor, start: u64, output: &mut [u8]) -> io::Result<()> {
        if start
            .checked_add(output.len() as u64)
            .is_none_or(|end| end > tensor.bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("A read extends past tensor {}", tensor.name),
            ));
        }
        self.0[tensor.part]
            .read_exact_at(output, tensor.offset + start)
            .map_err(|error| {
                io::Error::new(error.kind(), format!("Tensor {}: {error}", tensor.name))
            })
    }

    /// Fills `output` from byte `offset` of a file on. The file has to hold the
    /// first `needed` bytes, and may end before the others. A read of whole
    /// pages into whole pages makes no copy on macOS.
    pub fn read_pages(
        &self,
        part: usize,
        offset: u64,
        output: &mut [u8],
        needed: usize,
    ) -> io::Result<()> {
        let mut done = 0;
        while done < needed {
            match self.0[part].read_at(&mut output[done..], offset + done as u64) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!(
                            "File {part} of the model ends before byte {}",
                            offset + needed as u64
                        ),
                    ))
                }
                Ok(bytes) => done += bytes,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn skip_cache(file: &File) -> io::Result<()> {
    use std::{ffi::c_int, os::fd::AsRawFd};
    const F_NOCACHE: c_int = 48;
    unsafe extern "C" {
        fn fcntl(file: c_int, command: c_int, ...) -> c_int;
    }
    // SAFETY: F_NOCACHE takes one int and changes only this open descriptor.
    match unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as c_int) } {
        -1 => Err(io::Error::last_os_error()),
        _ => Ok(()),
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn skip_cache(_file: &File) -> io::Result<()> {
    Ok(())
}
