//! Reads experts from the first file of the model with several threads.
//!
//! An expert is one span of each of three tensors. A read goes around the
//! system's file cache in one piece only when it starts and ends on pages, in
//! the file and in memory. So each span is widened to whole pages, and its
//! bytes start inside the first one.

use super::KeepAwake;
use crate::files::ModelFiles;
use crate::gguf::{Directory, Tensor};
use crate::memory::EXPERT_BYTES;
use crate::qwen4::{Trunk, EXPERTS};
use std::collections::VecDeque;
use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A page of memory on Apple silicon.
pub const PAGE: usize = 16_384;
/// Gate and up each take this in the file, and down the rest of an expert.
const GATE_BYTES: usize = 557_056;
const DOWN_BYTES: usize = EXPERT_BYTES as usize - 2 * GATE_BYTES;
/// The room of the three widened spans of one expert.
pub const STAGE_BYTES: usize = EXPERT_BYTES as usize + 3 * PAGE;
/// Where the pages of each span start in that room.
const STARTS: [usize; 3] = [0, GATE_BYTES + PAGE, 2 * (GATE_BYTES + PAGE)];
const SIZES: [usize; 3] = [GATE_BYTES, GATE_BYTES, DOWN_BYTES];

/// Where gate, up and down of an expert start in its room.
pub type Place = [usize; 3];

/// Takes the index of an expert that has arrived.
pub type Arrived = Box<dyn Fn(usize) + Send + Sync>;

/// How a request is divided. The defaults won the comparison of QWEN4-35.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reading {
    /// Threads beside the one that asks.
    pub threads: usize,
    /// The most bytes of one read, in whole pages.
    pub piece: usize,
}

impl Default for Reading {
    /// A piece takes a whole span. More threads gain nothing, and fewer lose from two experts on.
    fn default() -> Self {
        Self {
            threads: 8,
            piece: 1024 << 10,
        }
    }
}

struct Source {
    files: ModelFiles,
    /// Gate, up and down of each block.
    tensors: Vec<[Tensor; 3]>,
}

/// The routed experts in the file, and the threads that read them.
pub struct ExpertFiles {
    source: Arc<Source>,
    readers: Readers,
    piece: usize,
}

impl ExpertFiles {
    pub fn open(directory: &Directory, trunk: &Trunk<'_>, reading: Reading) -> io::Result<Self> {
        let tensors: Vec<_> = trunk
            .layers
            .iter()
            .map(|layer| {
                [layer.experts.gate, layer.experts.up, layer.experts.down].map(Tensor::clone)
            })
            .collect();
        if tensors
            .iter()
            .flatten()
            .zip(SIZES.iter().cycle())
            .any(|(tensor, &size)| tensor.bytes != EXPERTS * size as u64)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "The experts of the file have another size",
            ));
        }
        let source = Arc::new(Source {
            files: ModelFiles::open(directory)?,
            tensors,
        });
        Ok(Self {
            source,
            readers: Readers::new(reading.threads)?,
            piece: Self::pages(reading.piece),
        })
    }

    /// Changes how the next requests are divided.
    pub fn set_reading(&mut self, reading: Reading) -> io::Result<()> {
        self.readers = Readers::new(reading.threads)?;
        self.piece = Self::pages(reading.piece);
        Ok(())
    }

    /// A thread that, while a pass holds it, reads one page of the experts and
    /// sleeps for `every`, so that the SSD does not rest between two reads of
    /// experts. The bytes go nowhere.
    pub fn keep_awake(&self, every: Duration) -> io::Result<KeepAwake> {
        let source = self.source.clone();
        let mut memory = vec![0; 2 * PAGE];
        let start = memory.as_ptr().align_offset(PAGE);
        KeepAwake::new(every, move |count| {
            // Steps of the golden ratio come near no recent place.
            let place = (count + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let tensor = &source.tensors[(place % source.tensors.len() as u64) as usize][0];
            // Whole pages that lie inside the tensor.
            let pages = tensor.bytes / PAGE as u64 - 1;
            let offset = (tensor.offset / PAGE as u64 + 1 + (place >> 32) % pages) * PAGE as u64;
            source
                .files
                .read_pages(tensor.part, offset, &mut memory[start..][..PAGE], PAGE)
        })
    }

    fn pages(bytes: usize) -> usize {
        bytes.next_multiple_of(PAGE).max(PAGE)
    }

    /// Where [`read`](Self::read) puts the three spans of an expert, from the start of its room.
    pub fn place(&self, key: u32) -> Place {
        std::array::from_fn(|matrix| {
            STARTS[matrix] + (self.source.offset(key, matrix) % PAGE as u64) as usize
        })
    }

    /// Reads each expert into its own room of `STAGE_BYTES` from `room` on, and
    /// returns once every read has ended. The result is the time from the call
    /// to the last byte of each expert.
    ///
    /// # Safety
    /// `room` starts on a page and has the bytes of all the rooms. Nothing else
    /// uses them during the call.
    pub unsafe fn read(&self, keys: &[u32], room: *mut u8) -> io::Result<Vec<Duration>> {
        // SAFETY: the caller's promise.
        unsafe { self.read_each(keys, room, Box::new(|_| ())) }
    }

    /// As [`read`](Self::read), and calls `arrived` with the index of each expert
    /// as soon as its last byte is there, on the thread that read it.
    ///
    /// # Safety
    /// As for `read`, but others may use the room of an expert that has arrived.
    pub unsafe fn read_each(
        &self,
        keys: &[u32],
        room: *mut u8,
        arrived: Arrived,
    ) -> io::Result<Vec<Duration>> {
        assert_eq!(room as usize % PAGE, 0, "a room starts on a page");
        let start = Instant::now();
        let mut pieces = Vec::new();
        for (index, &key) in keys.iter().enumerate() {
            for (matrix, first) in STARTS.into_iter().enumerate() {
                let part = self.source.tensors[key as usize / EXPERTS as usize][matrix].part;
                let offset = self.source.offset(key, matrix);
                let inside = (offset % PAGE as u64) as usize;
                // The span ends here, and its last page may pass the end of the file.
                let end = inside + SIZES[matrix];
                for at in (0..end).step_by(self.piece) {
                    pieces.push(Piece {
                        expert: index,
                        part,
                        offset: offset - inside as u64 + at as u64,
                        // SAFETY: the caller has the room, and the pieces lie inside it.
                        to: Target(unsafe { room.add(index * STAGE_BYTES + first + at) }),
                        length: self.piece.min(end.next_multiple_of(PAGE) - at),
                        needed: self.piece.min(end - at),
                    });
                }
            }
        }
        let mut left = vec![0; keys.len()];
        pieces.iter().for_each(|piece| left[piece.expert] += 1);
        let ends = Arc::new(
            left.into_iter()
                .map(|left| (AtomicUsize::new(left), Mutex::new(Duration::ZERO)))
                .collect::<Vec<_>>(),
        );
        let (source, marks) = (self.source.clone(), ends.clone());
        let count = pieces.len();
        self.readers.run(
            count,
            Box::new(move |index| {
                let piece = &pieces[index];
                // SAFETY: the pieces do not overlap, and `run` returns after the last one.
                let output = unsafe { std::slice::from_raw_parts_mut(piece.to.0, piece.length) };
                source
                    .files
                    .read_pages(piece.part, piece.offset, output, piece.needed)?;
                let (left, time) = &marks[piece.expert];
                if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *lock(time) = start.elapsed();
                    arrived(piece.expert);
                }
                Ok(())
            }),
        )?;
        Ok(ends.iter().map(|(_, time)| *lock(time)).collect())
    }
}

impl Source {
    /// Where a matrix of an expert starts in the file.
    fn offset(&self, key: u32, matrix: usize) -> u64 {
        let (block, expert) = (key as usize / EXPERTS as usize, u64::from(key) % EXPERTS);
        self.tensors[block][matrix].offset + expert * SIZES[matrix] as u64
    }
}

struct Piece {
    expert: usize,
    part: usize,
    offset: u64,
    to: Target,
    length: usize,
    /// The bytes that have to exist.
    needed: usize,
}

struct Target(*mut u8);

// SAFETY: one task writes through it, while the caller of `read` waits.
unsafe impl Send for Target {}
// SAFETY: as above.
unsafe impl Sync for Target {}

type Task = Box<dyn Fn(usize) -> io::Result<()> + Send + Sync>;

struct Batch {
    count: usize,
    next: AtomicUsize,
    task: Task,
    /// The tasks that have ended, and the first error.
    ended: Mutex<(usize, Option<io::Error>)>,
    all_ended: Condvar,
}

impl Batch {
    /// Runs tasks until none is left to take.
    fn work(&self) {
        let mut done = 0;
        let mut error = None;
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= self.count {
                break;
            }
            // A task that panics has ended too, or `run` would wait for it for ever.
            let result = catch_unwind(AssertUnwindSafe(|| (self.task)(index)))
                .unwrap_or_else(|_| Err(io::Error::other("A task of the expert readers panicked")));
            if let Err(failure) = result {
                error.get_or_insert(failure);
            }
            done += 1;
        }
        if done > 0 {
            let mut ended = lock(&self.ended);
            ended.0 += done;
            if ended.1.is_none() {
                ended.1 = error;
            }
            if ended.0 == self.count {
                self.all_ended.notify_all();
            }
        }
    }
}

#[derive(Default)]
struct Queue {
    batches: VecDeque<Arc<Batch>>,
    stopping: bool,
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
}

/// Threads that wait for reads. They end when this drops.
struct Readers {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Readers {
    fn new(threads: usize) -> io::Result<Self> {
        let mut readers = Self {
            shared: Arc::default(),
            threads: Vec::new(),
        };
        for _ in 0..threads {
            let shared = readers.shared.clone();
            let work = move || {
                while let Some(batch) = shared.next() {
                    batch.work()
                }
            };
            readers.threads.push(
                std::thread::Builder::new()
                    .name("lwie-expert-reader".into())
                    .spawn(work)?,
            );
        }
        Ok(readers)
    }

    /// Runs `task` for every index below `count`, here and on the threads, and
    /// returns once all have ended, with the first error.
    fn run(&self, count: usize, task: Task) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let batch = Arc::new(Batch {
            count,
            next: AtomicUsize::new(0),
            task,
            ended: Mutex::new((0, None)),
            all_ended: Condvar::new(),
        });
        let helpers = self.threads.len().min(count - 1);
        if helpers > 0 {
            lock(&self.shared.queue).batches.push_back(batch.clone());
            (0..helpers).for_each(|_| self.shared.wake.notify_one());
        }
        batch.work();
        let mut ended = lock(&batch.ended);
        while ended.0 < count {
            ended = batch
                .all_ended
                .wait(ended)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        // Nothing of the task stays behind.
        lock(&self.shared.queue)
            .batches
            .retain(|other| !Arc::ptr_eq(other, &batch));
        ended.1.take().map_or(Ok(()), Err)
    }
}

impl Shared {
    /// The oldest batch with tasks left, or none when the readers stop.
    fn next(&self) -> Option<Arc<Batch>> {
        let mut queue = lock(&self.queue);
        loop {
            queue
                .batches
                .retain(|batch| batch.next.load(Ordering::Relaxed) < batch.count);
            if let Some(batch) = queue.batches.front() {
                return Some(batch.clone());
            }
            if queue.stopping {
                return None;
            }
            queue = self
                .wake
                .wait(queue)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        lock(&self.shared.queue).stopping = true;
        self.shared.wake.notify_all();
        for thread in self.threads.drain(..) {
            // A task never unwinds into its thread.
            let _ = thread.join();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_task_that_panics_is_an_error_and_the_readers_go_on() {
        let readers = Readers::new(3).unwrap();
        let ran = Arc::new(AtomicUsize::new(0));
        let count = ran.clone();
        let error = readers
            .run(
                64,
                Box::new(move |index| {
                    count.fetch_add(1, Ordering::Relaxed);
                    assert!(index % 7 != 3, "this message belongs to the test");
                    Ok(())
                }),
            )
            .unwrap_err();
        assert!(error.to_string().contains("panicked"));
        assert_eq!(ran.load(Ordering::Relaxed), 64);
        // A thread can still be about to drop the batch whose last task it ended.
        let start = Instant::now();
        while Arc::strong_count(&ran) > 1 {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "no batch stays in the queue"
            );
            std::thread::yield_now();
        }
        readers.run(64, Box::new(|_| Ok(()))).unwrap();
    }
}
