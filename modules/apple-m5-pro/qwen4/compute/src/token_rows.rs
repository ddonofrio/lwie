//! Matrices with a row for each token, read from their file when a pass needs them.
//!
//! A pass reads one row of 1,408 bytes of the embedding for each of its tokens, and the
//! whole matrix takes 350 MB. So the rows used last stay in memory, and the others come from the
//! SSD. These reads go through the system's file cache, whose pages do not count as
//! memory of the process and leave when another program needs them.

use crate::gguf::{Directory, Tensor};
use crate::qwen4::{VOCABULARY, WIDTH};
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A row of the embedding: 2,048 values in Q5_K.
pub const ROW: usize = WIDTH as usize / 256 * 176;
/// The rows of the embedding.
pub type Embeddings = Rows<ROW>;
/// Rows of the embedding that stay in memory.
pub const HELD: usize = 8192;
/// What `Embeddings` takes.
pub const BYTES: u64 = Embeddings::bytes(HELD, VOCABULARY as usize) as u64;

/// Reads that run at once.
const READERS: usize = 16;
/// A read that takes longer came from the SSD. The caller reads alone until then, because
/// rows in the system's file cache take less time than a thread needs to start.
const SLOW: Duration = Duration::from_micros(30);
/// So many slow reads since the last `warm` tell that the file cache has lost the matrix.
const LOST: usize = 16;
/// The shortest time between two reads of the whole matrix. They stay a small part of what
/// the SSD can do, even when other programs take the cache again and again.
const PAUSE: Duration = Duration::from_secs(5);
/// Rows in the same span of the file, a page of the system, come one after another
/// in one thread, because the first read brings the others.
const PAGE: u64 = 16_384;
/// The mark of a token without a place.
const ABSENT: u16 = u16::MAX;

/// A matrix in a file with a row of `ROW` bytes for each token. At the start it holds the
/// rows of the lowest IDs, which the tokenizer gives to the most frequent tokens.
#[derive(Debug)]
pub struct Rows<const ROW: usize> {
    file: Arc<File>,
    /// Where the matrix starts in the file.
    start: u64,
    held: Vec<u8>,
    /// The token of each place.
    tokens: Vec<u32>,
    /// The place of each token, or `ABSENT`.
    places: Vec<u16>,
    /// Whether a place was used since the hand passed it.
    used: Vec<bool>,
    hand: usize,
    /// Rows read from the file since the start.
    read: usize,
    /// Slow reads since the matrix was last read whole.
    slow: AtomicUsize,
    again: Option<Again>,
}

/// Reads the matrix in a thread of its own.
#[derive(Debug)]
struct Again {
    start: Instant,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Again {
    /// Waits for one part at most, because the library can be unloaded after this.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Reads `bytes` from `start` on and keeps nothing, until `stop`.
fn read_whole(file: &File, start: u64, bytes: u64, stop: &AtomicBool) -> io::Result<()> {
    let mut part = vec![0; 1 << 20];
    for from in (0..bytes).step_by(part.len()) {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        let count = part.len().min((bytes - from) as usize);
        file.read_exact_at(&mut part[..count], start + from)?;
    }
    Ok(())
}

impl Embeddings {
    pub fn open(directory: &Directory, matrix: &Tensor) -> io::Result<Self> {
        let path = &directory.parts[matrix.part].path;
        File::open(path)
            .and_then(|file| Self::of(file, matrix.offset, matrix.bytes as usize / ROW, HELD))
            .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
    }
}

impl<const ROW: usize> Rows<ROW> {
    /// The memory for `held` rows of a matrix of `rows`.
    pub const fn bytes(held: usize, rows: usize) -> usize {
        held * (ROW + size_of::<u32>() + 1) + rows * size_of::<u16>()
    }

    /// A matrix of `rows` rows from byte `start` of the file on, of which `held` stay in memory.
    pub fn of(file: File, start: u64, rows: usize, held: usize) -> io::Result<Self> {
        let count = rows.min(held);
        assert!(count > 0 && count < usize::from(ABSENT));
        let mut held = vec![0; count * ROW];
        file.read_exact_at(&mut held, start)?;
        let mut places = vec![ABSENT; rows];
        for (place, own) in (0..count as u16).zip(&mut places) {
            *own = place;
        }
        Ok(Self {
            file: Arc::new(file),
            start,
            held,
            tokens: (0..count as u32).collect(),
            places,
            used: vec![false; count],
            hand: 0,
            read: 0,
            slow: AtomicUsize::new(0),
            again: None,
        })
    }

    /// Writes the row of each token, one after another, and returns when all are there.
    pub fn copy(&mut self, tokens: &[u32], output: &mut [u8]) -> io::Result<()> {
        assert_eq!(
            output.len(),
            tokens.len() * ROW,
            "The output holds a row for each token"
        );
        let output = output.as_chunks_mut::<ROW>().0;
        let mut absent = Vec::new();
        for (index, &token) in tokens.iter().enumerate() {
            let place = *self.places.get(token as usize).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Token {token} is not in the vocabulary"),
                )
            })?;
            if place == ABSENT {
                absent.push((token, index));
            } else {
                self.used[usize::from(place)] = true;
                output[index].copy_from_slice(&self.held[usize::from(place) * ROW..][..ROW]);
            }
        }
        absent.sort_unstable();
        let same: Vec<_> = absent.chunk_by(|a, b| a.0 == b.0).collect();
        let found = self.read(&same.iter().map(|uses| uses[0].0).collect::<Vec<_>>())?;
        self.read += found.len();
        for (uses, row) in same.iter().zip(&found) {
            for &(_, index) in *uses {
                output[index] = *row;
            }
            self.keep(uses[0].0, row);
        }
        self.warm_again();
        Ok(())
    }

    /// Reads the whole matrix once and keeps nothing, so that the next reads find the pages in
    /// the system's file cache. These leave when another program needs their memory.
    pub fn warm(&self) -> io::Result<()> {
        read_whole(
            &self.file,
            self.start,
            self.whole(),
            &AtomicBool::new(false),
        )
    }

    fn whole(&self) -> u64 {
        (self.places.len() * ROW) as u64
    }

    /// Does the work of `warm` beside the next passes once the file cache has lost the matrix.
    /// An error is left to the read of a row that meets it.
    fn warm_again(&mut self) {
        if *self.slow.get_mut() < LOST
            || self
                .again
                .as_ref()
                .is_some_and(|last| last.start.elapsed() < PAUSE)
        {
            return;
        }
        // The last read ended long ago, or it stops here.
        self.again = None;
        *self.slow.get_mut() = 0;
        let (file, start, bytes, stop) = (
            Arc::clone(&self.file),
            self.start,
            self.whole(),
            Arc::new(AtomicBool::new(false)),
        );
        let ends = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("lwie-warm".into())
            .spawn(move || {
                let _ = read_whole(&file, start, bytes, &ends);
            });
        self.again = Some(Again {
            start: Instant::now(),
            stop,
            thread: thread.ok(),
        });
    }

    /// Rows read from the file since the start.
    pub fn read_count(&self) -> usize {
        self.read
    }

    /// The rows of ascending tokens.
    fn read(&self, tokens: &[u32]) -> io::Result<Vec<[u8; ROW]>> {
        let at = |token: u32| self.start + u64::from(token) * ROW as u64;
        let mut rows = vec![[0; ROW]; tokens.len()];
        let mut rest = rows.as_mut_slice();
        let mut runs = Vec::new();
        for run in tokens.chunk_by(|&a, &b| at(a) / PAGE == at(b) / PAGE) {
            let (own, others) = rest.split_at_mut(run.len());
            rest = others;
            runs.push(std::sync::Mutex::new((run, own)));
        }
        let next = AtomicUsize::new(0);
        let work = |alone: bool| {
            while let Some(run) = runs.get(next.fetch_add(1, Ordering::Relaxed)) {
                let start = Instant::now();
                let mut run = run.lock().expect("one thread takes each run");
                let (tokens, rows) = &mut *run;
                for (&token, row) in tokens.iter().zip(rows.iter_mut()) {
                    self.file.read_exact_at(row, at(token))?;
                }
                if alone && start.elapsed() > SLOW {
                    self.slow.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
            io::Result::Ok(())
        };
        work(true)?;
        let left = runs.len().saturating_sub(next.load(Ordering::Relaxed));
        std::thread::scope(|scope| {
            let helpers: Vec<_> = (1..left.min(READERS))
                .map(|_| scope.spawn(|| work(false)))
                .collect();
            let own = work(false);
            helpers.into_iter().fold(own, |all, helper| {
                all.and(helper.join().expect("a reader does not panic"))
            })
        })?;
        drop(runs);
        Ok(rows)
    }

    /// Takes the place of a row that was not used for a round of the hand.
    fn keep(&mut self, token: u32, row: &[u8; ROW]) {
        while std::mem::take(&mut self.used[self.hand]) {
            self.hand = (self.hand + 1) % self.used.len();
        }
        let place = self.hand;
        self.hand = (self.hand + 1) % self.used.len();
        self.places[self.tokens[place] as usize] = ABSENT;
        self.places[token as usize] = place as u16;
        self.tokens[place] = token;
        self.held[place * ROW..][..ROW].copy_from_slice(row);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_matrix_is_read_again_after_a_pause() {
        let path = std::env::temp_dir().join(format!("lwie-lost-rows-{}", std::process::id()));
        std::fs::write(&path, vec![3; 100 * 16]).unwrap();
        let file = File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut rows = Rows::<16>::of(file, 0, 100, 10).unwrap();
        let mut row = [0; 16];
        *rows.slow.get_mut() = LOST - 1;
        rows.copy(&[1], &mut row).unwrap();
        assert!(rows.again.is_none());
        *rows.slow.get_mut() = LOST;
        rows.copy(&[1], &mut row).unwrap();
        let first = rows.again.as_ref().unwrap().start;
        assert_eq!(*rows.slow.get_mut(), 0);
        // Slow again at once, so it waits.
        *rows.slow.get_mut() = LOST;
        rows.copy(&[1], &mut row).unwrap();
        assert_eq!(rows.again.as_ref().unwrap().start, first);
        rows.again.as_mut().unwrap().start = first.checked_sub(PAUSE).unwrap();
        rows.copy(&[1], &mut row).unwrap();
        assert!(rows.again.as_ref().unwrap().start > first);
        assert_eq!(row, [3; 16]);
    }
}
