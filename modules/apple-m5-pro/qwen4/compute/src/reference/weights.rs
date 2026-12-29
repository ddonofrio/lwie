//! Maps the model's files and reads their rows as f32.

use crate::gguf::Tensor;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

/// The rows of one matrix product are spread over threads from this many
/// multiplications on. The result is the same either way.
const PARALLEL_WORK: usize = 1 << 20;
/// Positions multiplied by a decoded weight row before the next row.
const POSITIONS: usize = 64;
/// Partial sums of `dot`.
const LANES: usize = 16;

// `off_t` is 64 bits wide on macOS and on 64-bit Linux, the two hosts of the checks.
#[cfg(not(target_pointer_width = "64"))]
compile_error!("The reference maps files larger than a 32-bit address space");

const PROT_READ: c_int = 1;
const MAP_PRIVATE: c_int = 2;

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        length: usize,
        protection: c_int,
        flags: c_int,
        file: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
}

/// A whole file, mapped read-only. The system loads the pages that are read, so
/// the experts that no token uses stay on disk.
#[derive(Debug)]
struct Mapping {
    address: *const u8,
    length: usize,
}

// SAFETY: the pages are read-only and stay mapped until the drop.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let length = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        // SAFETY: a new private mapping of an open file. The mapping outlives the descriptor.
        let address = unsafe {
            mmap(
                std::ptr::null_mut(),
                length,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if address as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            address: address.cast(),
            length,
        })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: `open` mapped `length` readable bytes. The model files are not
        // written while the reference reads them.
        unsafe { std::slice::from_raw_parts(self.address, self.length) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the address and the length are those of the mapping.
        unsafe { munmap(self.address.cast_mut().cast(), self.length) };
    }
}

#[derive(Debug)]
pub(super) struct Weights {
    files: Vec<Mapping>,
    threads: usize,
}

impl Weights {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> io::Result<Self> {
        let files = paths
            .iter()
            .map(|path| {
                let path = path.as_ref();
                Mapping::open(path).map_err(|error| {
                    io::Error::new(error.kind(), format!("{}: {error}", path.display()))
                })
            })
            .collect::<io::Result<_>>()?;
        Ok(Self {
            files,
            threads: std::thread::available_parallelism().map_or(1, usize::from),
        })
    }

    /// Decodes consecutive rows, counted over the whole tensor.
    pub fn rows(&self, tensor: &Tensor, first: usize, output: &mut [f32]) -> io::Result<()> {
        let mut read = || {
            let width = tensor.dimensions[0];
            let first = first as u64;
            let range = tensor
                .format
                .row_bytes(width, first..first + output.len() as u64 / width)?;
            let start = tensor.offset + range.start;
            let packed = self
                .files
                .get(tensor.part)
                .map(Mapping::bytes)
                .filter(|_| range.end <= tensor.bytes)
                .and_then(|file| {
                    file.get(start as usize..(start + range.end - range.start) as usize)
                })
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "Rows extend past the tensor")
                })?;
            tensor.format.decode(packed, output)
        };
        read().map_err(|error| {
            io::Error::new(error.kind(), format!("Tensor {}: {error}", tensor.name))
        })
    }

    pub fn whole(&self, tensor: &Tensor) -> io::Result<Vec<f32>> {
        let mut values = vec![0.0; tensor.dimensions.iter().product::<u64>() as usize];
        self.rows(tensor, 0, &mut values)?;
        Ok(values)
    }

    /// Multiplies each input row by `rows` rows of the tensor from row `first`.
    /// The output has `rows` values for each input row.
    pub fn multiply(
        &self,
        tensor: &Tensor,
        first: usize,
        rows: usize,
        input: &[f32],
    ) -> io::Result<Vec<f32>> {
        self.multiply_rounded(tensor, first, rows, input, |_| {})
    }

    /// As `multiply`, with `rounding` applied to each weight row first.
    pub fn multiply_rounded(
        &self,
        tensor: &Tensor,
        first: usize,
        rows: usize,
        input: &[f32],
        rounding: fn(&mut [f32]),
    ) -> io::Result<Vec<f32>> {
        let width = tensor.dimensions[0] as usize;
        let mut output = vec![0.0; input.len() / width * rows];
        for (input, output) in input
            .chunks(POSITIONS * width)
            .zip(output.chunks_mut(POSITIONS * rows))
        {
            let positions = input.len() / width;
            // One line for each weight row, so that a row is decoded once.
            let mut lines = vec![0.0; output.len()];
            self.each(&mut lines, positions, positions * width, |row, line| {
                let mut weights = vec![0.0; width];
                self.rows(tensor, first + row, &mut weights)?;
                rounding(&mut weights);
                for (value, input) in line.iter_mut().zip(input.chunks_exact(width)) {
                    *value = dot(&weights, input);
                }
                Ok(())
            })?;
            for (position, output) in output.chunks_exact_mut(rows).enumerate() {
                for (row, value) in output.iter_mut().enumerate() {
                    *value = lines[row * positions + position];
                }
            }
        }
        Ok(output)
    }

    /// Runs `work` on each piece of `width` values, over threads when the pieces
    /// together take enough multiplications. No piece reads another one.
    pub fn each<F>(&self, output: &mut [f32], width: usize, cost: usize, work: F) -> io::Result<()>
    where
        F: Fn(usize, &mut [f32]) -> io::Result<()> + Sync,
    {
        let pieces = output.len() / width;
        let threads = if pieces.saturating_mul(cost) < PARALLEL_WORK {
            1
        } else {
            self.threads
        };
        let share = pieces.div_ceil(threads).max(1);
        let run = |first: usize, output: &mut [f32]| {
            output
                .chunks_exact_mut(width)
                .enumerate()
                .try_for_each(|(piece, output)| work(first + piece, output))
        };
        if threads == 1 {
            return run(0, output);
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = output
                .chunks_mut(share * width)
                .enumerate()
                .map(|(index, output)| {
                    let run = &run;
                    scope.spawn(move || run(index * share, output))
                })
                .collect();
            handles
                .into_iter()
                .try_for_each(|handle| handle.join().expect("a worker does not panic"))
        })
    }
}

/// The sum of products that every matrix, norm and attention score uses. Lane
/// `i` adds the products whose index is `i` modulo 16, in order, and the lanes
/// are then added from the first to the last. Each product is rounded before its
/// addition, so hosts with and without fused multiply-add give the same bits.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.0_f32; LANES];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (a, b) in a.iter().zip(b) {
        for lane in 0..LANES {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    for (lane, (a, b)) in lanes.iter_mut().zip(a_rest.iter().zip(b_rest)) {
        *lane += a * b;
    }
    lanes.iter().fold(0.0, |sum, lane| sum + lane)
}
