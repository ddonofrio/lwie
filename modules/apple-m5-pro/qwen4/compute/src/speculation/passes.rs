//! Notes the passes of a reply, so that another text can go through the same ones.

use super::{Engine, Guesses, Share};
use std::io;

/// A pass that the loop chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pass {
    /// For each row the one it follows, or -1 for the first.
    pub parents: Vec<i8>,
    /// The rows whose tokens joined the text.
    pub kept: Vec<u8>,
    /// Experts that were not in memory.
    pub missing: u64,
}

impl Pass {
    /// The form that `plain_step score --passes` reads.
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({ "parents": self.parents, "kept": self.kept, "missing": self.missing })
    }
}

/// An engine of the loop that notes its passes when it is asked to.
#[derive(Debug)]
pub struct Recorded<E> {
    pub engine: E,
    /// None does not note them.
    pub passes: Option<Vec<Pass>>,
}

impl<E> Recorded<E> {
    pub fn new(engine: E, note: bool) -> Self {
        Self { engine, passes: note.then(Vec::new) }
    }

    fn last(&mut self) -> Option<&mut Pass> {
        self.passes.as_mut()?.last_mut()
    }

    fn keep(&mut self, kept: &[usize]) {
        if let Some(pass) = self.last() {
            pass.kept = kept.iter().map(|&row| row as u8).collect();
        }
    }
}

impl<E: Engine> Engine for Recorded<E> {
    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        self.engine.draft(text, kept)
    }

    fn prepare(&mut self, size: usize) -> io::Result<()> {
        self.engine.prepare(size)
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        self.engine.guesses()
    }

    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()> {
        if let Some(passes) = &mut self.passes {
            let parents = parents.iter().map(|parent| parent.map_or(-1, |row| row as i8)).collect();
            passes.push(Pass { parents, kept: Vec::new(), missing: 0 });
        }
        self.engine.verify(tokens, parents)
    }

    fn finish(&mut self) -> io::Result<u64> {
        let missing = self.engine.finish()?;
        if let Some(pass) = self.last() {
            pass.missing = missing;
        }
        Ok(missing)
    }

    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        self.engine.odds(row)
    }

    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        self.engine.settle(kept)
    }
}
