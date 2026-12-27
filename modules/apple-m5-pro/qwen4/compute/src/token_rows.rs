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
use std::sync::atomic::{AtomicUsize, Ordering};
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
/// Rows in the same span of the file, a page of the system, come one after another
/// in one thread, because the first read brings the others.
const PAGE: u64 = 16_384;
/// The mark of a token without a place.
const ABSENT: u16 = u16::MAX;

/// A matrix in a file with a row of `ROW` bytes for each token. At the start it holds the
/// rows of the lowest IDs, which the tokenizer gives to the most frequent tokens.
#[derive(Debug)]
pub struct Rows<const ROW: usize> {
    file: File,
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
    spent: Duration,
    calls: usize,
    slow: AtomicUsize,
}

impl Embeddings {
    pub fn open(directory: &Directory, matrix: &Tensor) -> io::Result<Self> {
        let path = &directory.parts[matrix.part].path;
        File::open(path).and_then(|file| Self::of(file, matrix.offset, matrix.bytes as usize / ROW, HELD))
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
        Ok(Self { file, start, held, tokens: (0..count as u32).collect(), places, used: vec![false; count], hand: 0, read: 0, spent: Duration::ZERO, calls: 0, slow: AtomicUsize::new(0) })
    }

    /// Writes the row of each token, one after another, and returns when all are there.
    pub fn copy(&mut self, tokens: &[u32], output: &mut [u8]) -> io::Result<()> {
        let start = Instant::now();
        let done = self.copy_all(tokens, output);
        self.spent += start.elapsed();
        self.calls += 1;
        if self.calls.is_multiple_of(500) {
            eprintln!("rows {ROW}: calls {} read {} slow {} ms {:.3}", self.calls, self.read, self.slow.load(Ordering::Relaxed), self.spent.as_secs_f64() * 1e3);
        }
        done
    }

    fn copy_all(&mut self, tokens: &[u32], output: &mut [u8]) -> io::Result<()> {
        assert_eq!(output.len(), tokens.len() * ROW, "The output holds a row for each token");
        let output = output.as_chunks_mut::<ROW>().0;
        let mut absent = Vec::new();
        for (index, &token) in tokens.iter().enumerate() {
            let place = *self.places.get(token as usize)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("Token {token} is not in the vocabulary")))?;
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
        Ok(())
    }

    /// Reads the whole matrix once and keeps nothing, so that the next reads find the pages in
    /// the system's file cache. These leave when another program needs their memory.
    pub fn warm(&self) -> io::Result<()> {
        let bytes = (self.places.len() * ROW) as u64;
        let mut part = vec![0; 1 << 20];
        for from in (0..bytes).step_by(part.len()) {
            let count = part.len().min((bytes - from) as usize);
            self.file.read_exact_at(&mut part[..count], self.start + from)?;
        }
        Ok(())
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
            let helpers: Vec<_> = (1..left.min(READERS)).map(|_| scope.spawn(|| work(false))).collect();
            let own = work(false);
            helpers.into_iter().fold(own, |all, helper| all.and(helper.join().expect("a reader does not panic")))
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
