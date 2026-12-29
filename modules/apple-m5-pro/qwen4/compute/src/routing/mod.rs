//! Reads the routes that the scalar reference records and measures how they
//! concentrate. [`store`] replays them against a limited number of slots.
//!
//! An expert's key is `block * EXPERTS + expert`.

pub mod store;

use std::fs;
use std::io::{self, Error, ErrorKind};
use std::path::Path;

pub const BLOCKS: usize = 40;
pub const EXPERTS: usize = 256;
/// Experts that a token uses in each block.
pub const USED: usize = 8;
pub const KEYS: usize = BLOCKS * EXPERTS;
/// Experts recorded for each prediction, best first.
pub const PREDICTED: usize = 16;

/// What each block's input says about the next block: for each token and each
/// block but the last, the best experts of the next router and their scores.
pub struct Predictions {
    pub experts: Vec<u16>,
    pub scores: Vec<f32>,
}

/// One recorded sequence. Its first `prompt` tokens were read, the rest generated.
pub struct Session {
    pub name: String,
    pub prompt: usize,
    pub tokens: Vec<u32>,
    /// For each token and block, the experts used, best first.
    pub experts: Vec<u16>,
    pub predictions: Option<Predictions>,
}

impl Session {
    pub fn chosen(&self, token: usize, block: usize) -> &[u16] {
        let start = (token * BLOCKS + block) * USED;
        &self.experts[start..start + USED]
    }

    /// The experts and scores that `block`'s input predicts for `block + 1`.
    pub fn predicted(&self, token: usize, block: usize) -> Option<(&[u16], &[f32])> {
        let start = (token * (BLOCKS - 1) + block) * PREDICTED;
        let range = start..start + PREDICTED;
        self.predictions
            .as_ref()
            .map(|all| (&all.experts[range.clone()], &all.scores[range]))
    }

    pub fn generated(&self) -> std::ops::Range<usize> {
        self.prompt..self.tokens.len()
    }
}

fn invalid(message: String) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

/// The rows of one record file, `row` values of `N` bytes for each token.
fn values<const N: usize, T>(
    path: &Path,
    tokens: usize,
    row: usize,
    read: fn([u8; N]) -> T,
) -> io::Result<Vec<T>> {
    let bytes = fs::read(path)
        .map_err(|error| Error::new(error.kind(), format!("{}: {error}", path.display())))?;
    let expected = tokens * row * N;
    if bytes.len() != expected {
        return Err(invalid(format!(
            "{}: {} bytes instead of {expected}",
            path.display(),
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<N>()
        .0
        .iter()
        .map(|value| read(*value))
        .collect())
}

/// Each row must name different experts of a block.
fn check(path: &Path, experts: &[u16], row: usize) -> io::Result<()> {
    for (index, row) in experts.chunks_exact(row).enumerate() {
        let mut seen = [false; EXPERTS];
        for &expert in row {
            if usize::from(expert) >= EXPERTS
                || std::mem::replace(&mut seen[usize::from(expert)], true)
            {
                return Err(invalid(format!(
                    "{}: row {index} repeats or exceeds an expert: {row:?}",
                    path.display()
                )));
            }
        }
    }
    Ok(())
}

/// Reads every sequence of a record folder. All of them count as generated
/// until the caller sets `prompt`.
pub fn read(folder: &Path) -> io::Result<Vec<Session>> {
    let path = folder.join("sequences.txt");
    let text = fs::read_to_string(&path)
        .map_err(|error| Error::new(error.kind(), format!("{}: {error}", path.display())))?;
    let sequences = text
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| invalid(format!("{}: {error}", path.display())))?;
    let tokens = sequences.iter().map(Vec::len).sum();

    let path = folder.join("experts.u16");
    let experts = values(&path, tokens, BLOCKS * USED, u16::from_le_bytes)?;
    check(&path, &experts, USED)?;
    let path = folder.join("next-experts.u16");
    let predictions = if path.exists() {
        let experts = values(&path, tokens, (BLOCKS - 1) * PREDICTED, u16::from_le_bytes)?;
        check(&path, &experts, PREDICTED)?;
        let path = folder.join("next-scores.f32");
        let scores = values(&path, tokens, (BLOCKS - 1) * PREDICTED, f32::from_le_bytes)?;
        if scores
            .as_chunks::<PREDICTED>()
            .0
            .iter()
            .any(|row| !row.is_sorted_by(|a, b| a >= b))
        {
            return Err(invalid(format!(
                "{}: a row is not sorted from the best",
                path.display()
            )));
        }
        Some(Predictions { experts, scores })
    } else {
        None
    };

    let name = folder
        .file_name()
        .unwrap_or(folder.as_os_str())
        .to_string_lossy();
    let mut start = 0;
    Ok(sequences
        .into_iter()
        .enumerate()
        .map(|(index, tokens)| {
            let rows = start..start + tokens.len();
            start = rows.end;
            let part = |row: usize| rows.start * row..rows.end * row;
            let ahead = (BLOCKS - 1) * PREDICTED;
            Session {
                name: format!("{name}/{index}"),
                prompt: 0,
                tokens,
                experts: experts[part(BLOCKS * USED)].to_vec(),
                predictions: predictions.as_ref().map(|all| Predictions {
                    experts: all.experts[part(ahead)].to_vec(),
                    scores: all.scores[part(ahead)].to_vec(),
                }),
            }
        })
        .collect())
}

/// How many times the given tokens use each expert, by key.
pub fn uses(session: &Session, tokens: std::ops::Range<usize>) -> Vec<u64> {
    let mut counts = vec![0; KEYS];
    for token in tokens {
        for block in 0..BLOCKS {
            for &expert in session.chosen(token, block) {
                counts[block * EXPERTS + usize::from(expert)] += 1;
            }
        }
    }
    counts
}

/// The used entries of `counts`, the most used first and the lower one among equals.
pub fn ranked(counts: &[u64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..counts.len()).filter(|&at| counts[at] > 0).collect();
    order.sort_by_key(|&at| (std::cmp::Reverse(counts[at]), at));
    order
}

/// The fewest entries that hold `per_mille` thousandths of all uses.
pub fn covering(counts: &[u64], per_mille: u64) -> Vec<usize> {
    let total: u64 = counts.iter().sum();
    let mut order = ranked(counts);
    let mut held = 0;
    let enough = order.iter().position(|&at| {
        held += counts[at];
        held * 1000 >= total * per_mille
    });
    order.truncate(enough.map_or(0, |last| last + 1));
    order
}

/// The share of the uses in `counts` that fall on `set`.
pub fn covered(counts: &[u64], set: &[usize]) -> f64 {
    set.iter().map(|&at| counts[at]).sum::<u64>() as f64 / counts.iter().sum::<u64>() as f64
}

/// The share of generated uses whose expert the same block used in one of the
/// `window` tokens before.
pub fn repeated(sessions: &[Session], window: usize) -> f64 {
    let (mut found, mut all) = (0u64, 0u64);
    for session in sessions {
        for block in 0..BLOCKS {
            let mut last = [usize::MAX; EXPERTS];
            for token in 0..session.tokens.len() {
                for &expert in session.chosen(token, block) {
                    let before = std::mem::replace(&mut last[usize::from(expert)], token);
                    if session.generated().contains(&token) {
                        all += 1;
                        found += u64::from(before != usize::MAX && token - before <= window);
                    }
                }
            }
        }
    }
    found as f64 / all as f64
}

/// The share of generated uses, in blocks 1 to 39, that the best `depth`
/// predicted experts name. `None` if a session has no predictions.
pub fn recalled(sessions: &[Session], depth: usize) -> Option<f64> {
    let (mut found, mut all) = (0, 0);
    for session in sessions {
        for token in session.generated() {
            for block in 1..BLOCKS {
                let (predicted, _) = session.predicted(token, block - 1)?;
                let chosen = session.chosen(token, block);
                found += chosen
                    .iter()
                    .filter(|expert| predicted[..depth].contains(expert))
                    .count();
                all += chosen.len();
            }
        }
    }
    Some(found as f64 / all as f64)
}

/// The mean number of different experts that a block uses for some rows, each
/// one a token of a session. `None` without rows.
pub fn distinct(
    groups: impl IntoIterator<Item = Vec<(usize, usize)>>,
    sessions: &[&Session],
) -> Option<f64> {
    let (mut found, mut blocks) = (0, 0);
    for rows in groups {
        for block in 0..BLOCKS {
            let mut seen = [false; EXPERTS];
            for &(session, token) in &rows {
                for &expert in sessions[session].chosen(token, block) {
                    found += usize::from(!std::mem::replace(&mut seen[usize::from(expert)], true));
                }
            }
            blocks += 1;
        }
    }
    (blocks > 0).then_some(found as f64 / blocks as f64)
}
