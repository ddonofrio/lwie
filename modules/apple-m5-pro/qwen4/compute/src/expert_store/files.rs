//! Reads experts from the first file of the model with several threads.
//!
//! An expert is one span of each of three tensors. A read goes around the
//! system's file cache in one piece only when it starts and ends on pages, in
//! the file and in memory. So each span is widened to whole pages, and its
//! bytes start inside the first one.
//!
//! A read is needed or it is a guess. While a needed one is open, no thread
//! starts another piece of a guess.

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

/// The most threads that read guesses at once, as in Splash (`ExpertStore.cpp:46`).
const GUESSING: usize = 4;
/// The most bytes of one read of a guess, half a span. A needed read that comes
/// during it shares the SSD with less of it.
const GUESS_PIECE: usize = 512 << 10;

/// Takes the result of a guess, on the thread that ends it.
pub type Ended = Box<dyn FnOnce(io::Result<()>) + Send>;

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
        Self { threads: 8, piece: 1024 << 10 }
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
        let tensors: Vec<_> = trunk.layers.iter()
            .map(|layer| [layer.experts.gate, layer.experts.up, layer.experts.down].map(Tensor::clone)).collect();
        if tensors.iter().flatten().zip(SIZES.iter().cycle()).any(|(tensor, &size)| tensor.bytes != EXPERTS * size as u64) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "The experts of the file have another size"));
        }
        let source = Arc::new(Source { files: ModelFiles::open(directory)?, tensors });
        Ok(Self { source, readers: Readers::new(reading.threads)?, piece: Self::pages(reading.piece) })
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
            source.files.read_pages(tensor.part, offset, &mut memory[start..][..PAGE], PAGE)
        })
    }

    fn pages(bytes: usize) -> usize {
        bytes.next_multiple_of(PAGE).max(PAGE)
    }

    /// Where [`read`](Self::read) puts the three spans of an expert, from the start of its room.
    pub fn place(&self, key: u32) -> Place {
        std::array::from_fn(|matrix| STARTS[matrix] + (self.source.offset(key, matrix) % PAGE as u64) as usize)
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
    pub unsafe fn read_each(&self, keys: &[u32], room: *mut u8, arrived: Arrived) -> io::Result<Vec<Duration>> {
        let start = Instant::now();
        // SAFETY: the caller has the rooms.
        let pieces = unsafe { self.pieces(keys, room, self.piece) };
        let mut left = vec![0; keys.len()];
        pieces.iter().for_each(|piece| left[piece.expert] += 1);
        let ends = Arc::new(left.into_iter().map(|left| (AtomicUsize::new(left), Mutex::new(Duration::ZERO))).collect::<Vec<_>>());
        let (source, marks) = (self.source.clone(), ends.clone());
        let count = pieces.len();
        self.readers.run(count, Box::new(move |index| {
            let piece = &pieces[index];
            // SAFETY: the pieces do not overlap, and `run` returns after the last one.
            unsafe { source.read(piece)? };
            let (left, time) = &marks[piece.expert];
            if left.fetch_sub(1, Ordering::AcqRel) == 1 {
                *lock(time) = start.elapsed();
                arrived(piece.expert);
            }
            Ok(())
        }))?;
        Ok(ends.iter().map(|(_, time)| *lock(time)).collect())
    }

    /// Starts to read an expert that nobody has asked for into a room of
    /// `STAGE_BYTES`, and returns at once. `ended` gets the result. `owner` keeps
    /// the memory until the last piece has ended. Without threads of its own the
    /// store reads no guess and returns none.
    ///
    /// # Safety
    /// `room` starts on a page of the memory of `owner` and has the bytes. Nothing
    /// else uses it before `ended`.
    pub unsafe fn guess(&self, key: u32, room: *mut u8, owner: Box<dyn Send + Sync>, ended: Ended) -> Option<Guessed> {
        if self.readers.threads.is_empty() {
            return None;
        }
        // SAFETY: the caller's promise.
        let pieces = unsafe { self.pieces(&[key], room, self.piece.min(GUESS_PIECE)) };
        let source = self.source.clone();
        let batch = Arc::new(Batch::new(pieces.len(), Box::new(move |index| {
            let _alive = &owner;
            // SAFETY: the pieces do not overlap, and `owner` has the memory.
            unsafe { source.read(&pieces[index]) }
        }), Some(ended)));
        self.readers.shared.guess(batch.clone());
        Some(Guessed(batch))
    }

    /// Makes the rest of a guess a needed read.
    pub fn need(&self, guess: &Guessed) {
        self.readers.shared.need(&guess.0);
    }

    /// Reads no other piece of a guess, unless it became a needed read. It ends
    /// with an error if a piece is left out.
    pub fn stop(&self, guess: &Guessed) {
        self.readers.shared.stop(&guess.0);
    }

    /// For needed reads that do not go through these threads.
    pub fn gate(&self) -> Gate {
        Gate(self.readers.shared.clone())
    }

    /// The reads that bring each expert into its own room, of `most` bytes each.
    ///
    /// # Safety
    /// `room` has the bytes of all the rooms.
    unsafe fn pieces(&self, keys: &[u32], room: *mut u8, most: usize) -> Vec<Piece> {
        assert_eq!(room as usize % PAGE, 0, "a room starts on a page");
        let mut pieces = Vec::new();
        for (index, &key) in keys.iter().enumerate() {
            for (matrix, first) in STARTS.into_iter().enumerate() {
                let part = self.source.tensors[key as usize / EXPERTS as usize][matrix].part;
                let offset = self.source.offset(key, matrix);
                let inside = (offset % PAGE as u64) as usize;
                // The span ends here, and its last page may pass the end of the file.
                let end = inside + SIZES[matrix];
                for at in (0..end).step_by(most) {
                    pieces.push(Piece {
                        expert: index,
                        part,
                        offset: offset - inside as u64 + at as u64,
                        // SAFETY: the caller has the room, and the pieces lie inside it.
                        to: Target(unsafe { room.add(index * STAGE_BYTES + first + at) }),
                        length: most.min(end.next_multiple_of(PAGE) - at),
                        needed: most.min(end - at),
                    });
                }
            }
        }
        pieces
    }
}

impl Source {
    /// Where a matrix of an expert starts in the file.
    fn offset(&self, key: u32, matrix: usize) -> u64 {
        let (block, expert) = (key as usize / EXPERTS as usize, u64::from(key) % EXPERTS);
        self.tensors[block][matrix].offset + expert * SIZES[matrix] as u64
    }

    /// # Safety
    /// The memory of the piece is there, and nothing else uses it.
    unsafe fn read(&self, piece: &Piece) -> io::Result<()> {
        // SAFETY: the caller's promise.
        let output = unsafe { std::slice::from_raw_parts_mut(piece.to.0, piece.length) };
        self.files.read_pages(piece.part, piece.offset, output, piece.needed)
    }
}

/// A guess that is being read, or has been.
#[derive(Clone)]
pub struct Guessed(Arc<Batch>);

/// Keeps the threads from new pieces of guesses.
#[derive(Clone)]
pub struct Gate(Arc<Shared>);

/// Until this drops, no thread starts a piece of a guess.
pub struct Closed(Arc<Shared>);

impl Gate {
    pub fn close(&self) -> Closed {
        lock(&self.0.queue).open += 1;
        Closed(self.0.clone())
    }
}

impl Drop for Closed {
    fn drop(&mut self) {
        self.0.end_needed();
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
    /// Of a guess, until it has ended.
    result: Mutex<Option<Ended>>,
}

impl Batch {
    fn new(count: usize, task: Task, result: Option<Ended>) -> Self {
        Self {
            count, next: AtomicUsize::new(0), task, ended: Mutex::new((0, None)), all_ended: Condvar::new(), result: Mutex::new(result),
        }
    }

    fn has_more(&self) -> bool {
        self.next.load(Ordering::Relaxed) < self.count
    }

    /// Runs tasks until none is left to take. Whether this ended the last one.
    fn work(&self) -> bool {
        let mut done = 0;
        let mut error = None;
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= self.count {
                break;
            }
            if let Err(failure) = self.run(index) {
                error.get_or_insert(failure);
            }
            done += 1;
        }
        self.end(done, error)
    }

    fn run(&self, index: usize) -> io::Result<()> {
        // A task that panics has ended too, or `run` would wait for it for ever.
        catch_unwind(AssertUnwindSafe(|| (self.task)(index)))
            .unwrap_or_else(|_| Err(io::Error::other("A task of the expert readers panicked")))
    }

    /// Counts tasks that have ended. Whether the last one is among them.
    fn end(&self, done: usize, error: Option<io::Error>) -> bool {
        if done == 0 {
            return false;
        }
        let mut ended = lock(&self.ended);
        ended.0 += done;
        if ended.1.is_none() {
            ended.1 = error;
        }
        let last = ended.0 == self.count;
        if last {
            self.all_ended.notify_all();
        }
        last
    }
}

#[derive(Default)]
struct Queue {
    /// Needed reads with tasks left.
    batches: VecDeque<Arc<Batch>>,
    /// Guesses that have not ended.
    guesses: VecDeque<Arc<Batch>>,
    /// Guesses that became needed and have not ended.
    needed: Vec<Arc<Batch>>,
    /// Needed reads that have not ended, and closed gates.
    open: usize,
    /// Threads that read a piece of a guess.
    guessing: usize,
    stopping: bool,
}

/// What a thread does next.
enum Job {
    Needed(Arc<Batch>),
    /// One task of a guess, already taken.
    Guess(Arc<Batch>, usize),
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
        let mut readers = Self { shared: Arc::default(), threads: Vec::new() };
        for _ in 0..threads {
            let shared = readers.shared.clone();
            let work = move || while let Some(job) = shared.next() { shared.work(&job) };
            readers.threads.push(std::thread::Builder::new().name("lwie-expert-reader".into()).spawn(work)?);
        }
        Ok(readers)
    }

    /// Runs `task` for every index below `count`, here and on the threads, and
    /// returns once all have ended, with the first error.
    fn run(&self, count: usize, task: Task) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let batch = Arc::new(Batch::new(count, task, None));
        let helpers = self.threads.len().min(count - 1);
        {
            let mut queue = lock(&self.shared.queue);
            queue.open += 1;
            if helpers > 0 {
                queue.batches.push_back(batch.clone());
                (0..helpers).for_each(|_| self.shared.wake.notify_one());
            }
        }
        batch.work();
        let mut ended = lock(&batch.ended);
        while ended.0 < count {
            ended = batch.all_ended.wait(ended).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        // Nothing of the task stays behind.
        lock(&self.shared.queue).batches.retain(|other| !Arc::ptr_eq(other, &batch));
        self.shared.end_needed();
        ended.1.take().map_or(Ok(()), Err)
    }
}

impl Shared {
    /// The oldest needed read with tasks left. Without an open one, a task of the
    /// oldest guess. None when the readers stop.
    fn next(&self) -> Option<Job> {
        let mut queue = lock(&self.queue);
        loop {
            queue.batches.retain(|batch| batch.has_more());
            if let Some(batch) = queue.batches.front() {
                return Some(Job::Needed(batch.clone()));
            }
            if queue.stopping {
                return None;
            }
            if queue.open == 0 && queue.guessing < GUESSING {
                // Only the holder of the queue takes tasks of a guess.
                if let Some(batch) = queue.guesses.iter().find(|batch| batch.has_more()).cloned() {
                    queue.guessing += 1;
                    let index = batch.next.fetch_add(1, Ordering::Relaxed);
                    return Some(Job::Guess(batch, index));
                }
            }
            queue = self.wake.wait(queue).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn work(&self, job: &Job) {
        let (batch, last) = match job {
            Job::Needed(batch) => (batch, batch.work()),
            Job::Guess(batch, index) => {
                let result = batch.run(*index);
                lock(&self.queue).guessing -= 1;
                (batch, batch.end(1, result.err()))
            }
        };
        if last {
            self.end_guess(batch);
        }
    }

    fn guess(&self, batch: Arc<Batch>) {
        lock(&self.queue).guesses.push_back(batch);
        (0..GUESSING).for_each(|_| self.wake.notify_one());
    }

    fn need(&self, batch: &Arc<Batch>) {
        let mut queue = lock(&self.queue);
        let Some(at) = queue.guesses.iter().position(|other| Arc::ptr_eq(other, batch)) else { return };
        let batch = queue.guesses.remove(at).expect("it was found");
        queue.needed.push(batch.clone());
        queue.batches.push_back(batch);
        queue.open += 1;
        self.wake.notify_all();
    }

    fn stop(&self, batch: &Arc<Batch>) {
        let left = {
            let mut queue = lock(&self.queue);
            let Some(at) = queue.guesses.iter().position(|other| Arc::ptr_eq(other, batch)) else { return };
            queue.guesses.remove(at);
            batch.count - batch.next.swap(batch.count, Ordering::Relaxed).min(batch.count)
        };
        if batch.end(left, Some(io::Error::other("The guess was given up"))) {
            self.end_guess(batch);
        }
    }

    /// Gives the result of a batch whose last task has ended, if it is a guess.
    fn end_guess(&self, batch: &Arc<Batch>) {
        let Some(result) = lock(&batch.result).take() else { return };
        let own = |other: &Arc<Batch>| Arc::ptr_eq(other, batch);
        let needed = {
            let mut queue = lock(&self.queue);
            queue.guesses.retain(|other| !own(other));
            let at = queue.needed.iter().position(own);
            at.map(|at| queue.needed.swap_remove(at)).is_some()
        };
        result(lock(&batch.ended).1.take().map_or(Ok(()), Err));
        if needed {
            self.end_needed();
        }
    }

    /// A needed read has ended or a gate has opened.
    fn end_needed(&self) {
        let mut queue = lock(&self.queue);
        queue.open -= 1;
        if queue.open == 0 && !queue.guesses.is_empty() {
            self.wake.notify_all();
        }
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        let guesses = {
            let mut queue = lock(&self.shared.queue);
            queue.stopping = true;
            queue.guesses.clone()
        };
        // Whoever waits for one of them gets an answer.
        guesses.iter().for_each(|batch| self.shared.stop(batch));
        self.shared.wake.notify_all();
        for thread in self.threads.drain(..) {
            // A task never unwinds into its thread.
            let _ = thread.join();
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{channel, Receiver, Sender};

    /// A guess whose pieces tell that they began and then wait for a word each.
    struct Slow {
        batch: Arc<Batch>,
        began: Receiver<usize>,
        go_on: Sender<()>,
        result: Receiver<io::Result<()>>,
    }

    impl Slow {
        fn start(readers: &Readers, pieces: usize) -> Self {
            let ((tell, began), (go_on, wait), (end, result)) = (channel(), channel::<()>(), channel());
            let wait = Mutex::new(wait);
            let batch = Arc::new(Batch::new(pieces, Box::new(move |index| {
                tell.send(index).unwrap();
                lock(&wait).recv().map_err(io::Error::other)
            }), Some(Box::new(move |result| end.send(result).unwrap()))));
            readers.shared.guess(batch.clone());
            Self { batch, began, go_on, result }
        }

        fn begins(&self, pieces: usize) {
            (0..pieces).for_each(|_| assert!(self.began.recv().unwrap() < self.batch.count));
        }

        fn let_end(&self, pieces: usize) {
            (0..pieces).for_each(|_| self.go_on.send(()).unwrap());
        }

        fn begins_nothing(&self) -> bool {
            self.began.recv_timeout(Duration::from_millis(50)).is_err()
        }
    }

    #[test]
    fn a_needed_read_waits_for_no_guess_and_holds_back_their_next_pieces() {
        // No thread is left for the needed read but the one that asks.
        for threads in [1, GUESSING, 8] {
            let readers = Readers::new(threads).unwrap();
            let guess = Slow::start(&readers, 12);
            let running = threads.min(GUESSING);
            guess.begins(running);
            assert!(guess.begins_nothing(), "at most {GUESSING} threads read guesses");
            let ran = Arc::new(AtomicUsize::new(0));
            let (count, (tell, held)) = (ran.clone(), channel());
            let (go_on, wait) = channel::<()>();
            let wait = Mutex::new(wait);
            std::thread::scope(|scope| {
                scope.spawn(|| readers.run(9, Box::new(move |index| {
                    if index == 8 {
                        tell.send(()).unwrap();
                        lock(&wait).recv().unwrap();
                    }
                    count.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })).unwrap());
                // The last piece of the needed read has begun, and every guess still waits.
                held.recv().unwrap();
                guess.let_end(running);
                assert!(guess.begins_nothing(), "a needed read is open");
                go_on.send(()).unwrap();
            });
            assert_eq!(ran.load(Ordering::Relaxed), 9);
            guess.let_end(12 - running);
            guess.result.recv().unwrap().unwrap();
            assert_eq!(guess.began.try_iter().count(), 12 - running);
        }
    }

    #[test]
    fn a_guess_that_becomes_needed_goes_first_and_uses_every_thread() {
        let readers = Readers::new(8).unwrap();
        let (first, second) = (Slow::start(&readers, 8), Slow::start(&readers, 9));
        first.begins(GUESSING);
        readers.shared.need(&second.batch);
        second.begins(8 - GUESSING);
        first.let_end(GUESSING);
        second.begins(GUESSING);
        assert!(first.begins_nothing());
        second.let_end(9);
        second.result.recv().unwrap().unwrap();
        // The other guess goes on once no needed read is open.
        first.let_end(4);
        first.result.recv().unwrap().unwrap();
        readers.shared.need(&first.batch);
        assert_eq!(lock(&readers.shared.queue).open, 0);
    }

    #[test]
    fn a_closed_gate_holds_guesses_back() {
        let readers = Readers::new(2).unwrap();
        let gate = Gate(readers.shared.clone());
        let (closed, again) = (gate.close(), gate.close());
        let guess = Slow::start(&readers, 2);
        drop(closed);
        assert!(guess.begins_nothing());
        drop(again);
        guess.let_end(2);
        guess.result.recv().unwrap().unwrap();
    }

    #[test]
    fn a_guess_that_stops_ends_with_its_running_pieces() {
        let readers = Readers::new(2).unwrap();
        let guess = Slow::start(&readers, 6);
        guess.begins(2);
        readers.shared.stop(&guess.batch);
        assert!(guess.result.try_recv().is_err(), "two pieces still write");
        guess.let_end(2);
        assert!(guess.result.recv().unwrap().is_err());
        assert!(guess.begins_nothing());
        // Nor does one stay behind that nobody has begun.
        let closed = Gate(readers.shared.clone()).close();
        let guess = Slow::start(&readers, 3);
        drop(readers);
        assert!(guess.result.recv().unwrap().is_err());
        drop(closed);
    }

    #[test]
    fn a_task_that_panics_is_an_error_and_the_readers_go_on() {
        let readers = Readers::new(3).unwrap();
        let ran = Arc::new(AtomicUsize::new(0));
        let count = ran.clone();
        let error = readers.run(64, Box::new(move |index| {
            count.fetch_add(1, Ordering::Relaxed);
            assert!(index % 7 != 3, "this message belongs to the test");
            Ok(())
        })).unwrap_err();
        assert!(error.to_string().contains("panicked"));
        assert_eq!(ran.load(Ordering::Relaxed), 64);
        // A thread can still be about to drop the batch whose last task it ended.
        let start = Instant::now();
        while Arc::strong_count(&ran) > 1 {
            assert!(start.elapsed() < Duration::from_secs(10), "no batch stays in the queue");
            std::thread::yield_now();
        }
        readers.run(64, Box::new(|_| Ok(()))).unwrap();
    }
}
