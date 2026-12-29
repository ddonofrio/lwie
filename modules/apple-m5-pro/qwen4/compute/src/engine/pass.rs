//! The rows of a pass and the text before them, as every piece of the engine
//! takes them. This part runs on every machine.

use crate::attention::Rows;
use crate::memory::CONTEXT;
use crate::ngram::store::Window;
use crate::output::penalties::{Entry, History};
use std::io;

/// The tokens that a pass reads. Each one follows the text of the session or an
/// earlier row of the pass, so the rows form trees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tree {
    pub tokens: Vec<u32>,
    pub parents: Vec<Option<usize>>,
    /// The positions, and the path of each row.
    pub attended: Rows,
    /// What the n-gram table reads for each row.
    pub windows: Vec<Window>,
}

impl Tree {
    /// For each row, the entries of a history that the tokens of its path change.
    pub fn along(&self, history: &History) -> Vec<Vec<Entry>> {
        (0..self.tokens.len())
            .map(|row| {
                history.along(
                    self.attended
                        .path(row)
                        .iter()
                        .map(|&before| (self.attended.position(before), self.tokens[before])),
                )
            })
            .collect()
    }

    /// `committed` tokens come before the rows, and `last` is the window after them.
    pub fn new(
        committed: u32,
        last: Window,
        tokens: &[u32],
        parents: &[Option<usize>],
    ) -> io::Result<Self> {
        if tokens.len() != parents.len() || !(1..=crate::attention::ROWS).contains(&tokens.len()) {
            return Err(invalid(format!(
                "A pass has 1 to {} rows with a parent or none each",
                crate::attention::ROWS
            )));
        }
        if let Some(row) =
            (0..parents.len()).find(|&row| parents[row].is_some_and(|parent| parent >= row))
        {
            return Err(invalid(format!(
                "Row {row} does not come after the row that it follows"
            )));
        }
        // Each row takes a place after the text, also one that follows no other row.
        if u64::from(committed) + tokens.len() as u64 > CONTEXT {
            return Err(unsupported(format!(
                "A text and the rows of a pass have room for {CONTEXT} tokens"
            )));
        }
        let attended = Rows::new(committed, parents);
        let mut windows: Vec<Window> = Vec::with_capacity(tokens.len());
        for (&token, parent) in tokens.iter().zip(parents) {
            windows.push(parent.map_or(last, |parent| windows[parent]).then(token));
        }
        Ok(Self {
            tokens: tokens.to_vec(),
            parents: parents.to_vec(),
            attended,
            windows,
        })
    }

    pub fn rows(&self) -> usize {
        self.tokens.len()
    }

    /// The last of the kept rows, or none if no row is kept. They have to be a row
    /// with all the rows that it follows, in the order of the text.
    pub fn end(&self, kept: &[usize]) -> io::Result<Option<usize>> {
        let Some(&last) = kept.last() else {
            return Ok(None);
        };
        if last >= self.rows() || self.attended.path(last) != kept {
            return Err(invalid(format!(
                "The rows {kept:?} are not a path from the text on"
            )));
        }
        Ok(Some(last))
    }
}

pub(super) fn unsupported(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message)
}

#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
pub(super) fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
