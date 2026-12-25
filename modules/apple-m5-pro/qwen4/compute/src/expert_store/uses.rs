//! What earlier replies used, so that a new process fills its store with the
//! experts that a reply will likely ask for.
//!
//! An expert ranks by the chance that a reply uses it at all, not by how often.
//! One use brings it into the store, and the later ones cost nothing.

use crate::routing::store::{Load, Use};
use crate::routing::KEYS;
use std::io;
use std::path::Path;

/// The chance counts for this many tokens of a reply. A shorter reply weighs less.
const REACH: f64 = 256.0;
/// Past this weight the earlier replies count half, so that the file follows
/// what a person does now.
const MOST_WEIGHT: f32 = 64.0;
const MARK: &[u8; 8] = b"LWIEUSE1";
const BYTES: usize = MARK.len() + (1 + KEYS) * size_of::<f32>() + size_of::<u64>();

/// The uses of one reply, by key.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplyUses {
    counts: Vec<u32>,
    tokens: usize,
}

impl Default for ReplyUses {
    fn default() -> Self {
        Self { counts: vec![0; KEYS], tokens: 0 }
    }
}

impl ReplyUses {
    /// Loads come block after block, so the first block counts the tokens.
    pub fn add(&mut self, load: &Load, uses: &[Use]) {
        if load.block == 0 {
            self.tokens += load.rows;
        }
        uses.iter().for_each(|one| self.counts[one.key as usize] += one.rows);
    }

    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

/// The replies so far, each weighing at most one.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedUses {
    weight: f32,
    /// For each key, the sum of its chances over the replies.
    chances: Vec<f32>,
}

impl Default for SavedUses {
    fn default() -> Self {
        Self { weight: 0.0, chances: vec![0.0; KEYS] }
    }
}

impl SavedUses {
    pub fn add(&mut self, reply: &ReplyUses) {
        if reply.tokens == 0 {
            return;
        }
        let tokens = reply.tokens as f64;
        let weight = (tokens / REACH).min(1.0);
        for (sum, &count) in self.chances.iter_mut().zip(&reply.counts) {
            let chance = 1.0 - (-f64::from(count) / tokens * REACH).exp();
            *sum += (weight * chance) as f32;
        }
        self.weight += weight as f32;
        if self.weight > MOST_WEIGHT {
            self.weight /= 2.0;
            self.chances.iter_mut().for_each(|sum| *sum /= 2.0);
        }
    }

    /// Every expert that a reply has used, the likeliest first and the lower one among equals.
    pub fn best(&self) -> Vec<u32> {
        let mut best: Vec<_> = (0..KEYS as u32).filter(|&key| self.chances[key as usize] > 0.0).collect();
        best.sort_by(|&a, &b| self.chances[b as usize].total_cmp(&self.chances[a as usize]).then(a.cmp(&b)));
        best
    }

    /// An error of the kind `InvalidData` names a file that these uses did not write.
    pub fn read(path: &Path) -> io::Result<Self> {
        let bytes = std::fs::read(path)?;
        let damaged = || io::Error::new(io::ErrorKind::InvalidData, format!("{} does not hold the uses of experts", path.display()));
        if bytes.len() != BYTES || !bytes.starts_with(MARK) {
            return Err(damaged());
        }
        let (content, sum) = bytes.split_at(BYTES - size_of::<u64>());
        if sum != checksum(content).to_le_bytes() {
            return Err(damaged());
        }
        let mut values = content[MARK.len()..].as_chunks::<4>().0.iter().map(|value| f32::from_le_bytes(*value));
        let weight = values.next().ok_or_else(damaged)?;
        Ok(Self { weight, chances: values.collect() })
    }

    /// Replaces the file in one step, so a reader never finds half of it.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        let mut bytes = MARK.to_vec();
        bytes.extend(std::iter::once(&self.weight).chain(&self.chances).flat_map(|value| value.to_le_bytes()));
        bytes.extend(checksum(&bytes).to_le_bytes());
        let mut name = path.file_name().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "The uses need the name of a file"))?.to_os_string();
        name.push(format!(".{}", std::process::id()));
        let new = path.with_file_name(name);
        std::fs::write(&new, bytes).and_then(|()| std::fs::rename(&new, path)).inspect_err(|_| {
            let _ = std::fs::remove_file(&new);
        })
    }
}

/// FNV-1a.
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |sum, &byte| (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3))
}
