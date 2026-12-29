//! Scores a guess after the one before it, on the host.
//!
//! The draft has two tables with a row for every token, 254 MB together. A run asks
//! for the rows of its candidates alone, about 130 tokens, so the tables can stay in
//! their file. The host reads those rows after the run and does the work of the last
//! kernel, `lwie_draft_follow`.

use super::pack::widen;
use super::{Folder, CANDIDATES, LEVELS, RANK};
use crate::qwen4::VOCABULARY;
use crate::token_rows::Rows;
use std::io;

/// Bytes of a token's row in one table, in BF16.
const ROW: usize = RANK * 2;
/// Rows of each table that stay in memory.
const HELD: usize = 16_384;
/// What `Links` takes.
pub const BYTES: usize = 2 * Rows::<ROW>::bytes(HELD, VOCABULARY as usize);

/// The tables by the token before and by the one after.
#[derive(Debug)]
pub struct Links {
    before: Rows<ROW>,
    after: Rows<ROW>,
}

fn values(rows: &[u8]) -> Vec<f32> {
    rows.as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| widen(u16::from_le_bytes(bytes)))
        .collect()
}

fn product(a: &[f32; RANK], b: &[f32; RANK]) -> f32 {
    let mut sums = [0.0_f32; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    sums.iter().sum()
}

impl Links {
    pub fn open(folder: &Folder) -> io::Result<Self> {
        let table = |name: &str| {
            let (file, start) = folder.place(&format!("candidate_selector.{name}"))?;
            Rows::of(file, start, VOCABULARY as usize, HELD)
        };
        Ok(Self {
            before: table("predecessor_codebook")?,
            after: table("successor_codebook")?,
        })
    }

    /// Brings both tables into the system's file cache.
    pub fn warm(&self) -> io::Result<()> {
        self.before.warm()?;
        self.after.warm()
    }

    /// `Guesses::table` of a run after `anchor`. `keys` holds `RANK` values for each level,
    /// already times the factor of the norm.
    pub fn table(
        &mut self,
        anchor: u32,
        ids: &[[u32; CANDIDATES]; LEVELS],
        scores: &[[f32; CANDIDATES]; LEVELS],
        keys: &[[f32; RANK]; LEVELS],
    ) -> io::Result<Vec<f32>> {
        let first: Vec<u32> = std::iter::once(anchor)
            .chain(ids[..LEVELS - 1].iter().flatten().copied())
            .collect();
        let mut stored = vec![0; first.len() * ROW];
        self.before.copy(&first, &mut stored)?;
        let mut before = values(&stored);
        let mut stored = vec![0; LEVELS * CANDIDATES * ROW];
        self.after.copy(ids.as_flattened(), &mut stored)?;
        let after = values(&stored);
        let (before, after) = (
            before.as_chunks_mut::<RANK>().0,
            after.as_chunks::<RANK>().0,
        );

        let mut table = vec![0.0; LEVELS * CANDIDATES * CANDIDATES];
        for (index, left) in before.iter_mut().enumerate() {
            let (level, place) = if index == 0 {
                (0, 0)
            } else {
                ((index - 1) / CANDIDATES + 1, (index - 1) % CANDIDATES)
            };
            left.iter_mut()
                .zip(&keys[level])
                .for_each(|(value, key)| *value *= key);
            let row = &mut table[(level * CANDIDATES + place) * CANDIDATES..][..CANDIDATES];
            for ((score, own), right) in row
                .iter_mut()
                .zip(&scores[level])
                .zip(&after[level * CANDIDATES..])
            {
                *score = own + product(left, right);
            }
        }
        Ok(table)
    }

    /// The rows of one token before and of others after it.
    pub fn rows(&mut self, token: u32, after: &[u32]) -> io::Result<(Vec<f32>, Vec<f32>)> {
        let (mut own, mut others) = (vec![0; ROW], vec![0; after.len() * ROW]);
        self.before.copy(&[token], &mut own)?;
        self.after.copy(after, &mut others)?;
        Ok((values(&own), values(&others)))
    }
}
