//! Notes the passes of a reply, so that another text can go through the same ones.

use super::{Engine, Guesses, Share};
use std::{io, time::Instant};

/// A pass that the loop chose.
#[derive(Debug, Clone, PartialEq)]
pub struct Pass {
    /// For each row the one it follows, or -1 for the first.
    pub parents: Vec<i8>,
    /// The rows whose tokens joined the text.
    pub kept: Vec<u8>,
    /// Experts that were not in memory.
    pub missing: u64,
    /// The rows that the pass was encoded for.
    pub size: usize,
    /// The whole cycle, from the start of its draft to the start of the next one.
    pub milliseconds: f64,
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
    /// Every pass runs all the rows of its size.
    pub fills: bool,
    size: usize,
    began: Instant,
}

impl<E> Recorded<E> {
    pub fn new(engine: E, note: bool) -> Self {
        Self { engine, passes: note.then(Vec::new), fills: false, size: 0, began: Instant::now() }
    }

    fn last(&mut self) -> Option<&mut Pass> {
        self.passes.as_mut()?.last_mut()
    }

    /// Ends a cycle.
    fn keep(&mut self, kept: &[usize]) {
        if self.passes.is_none() {
            return;
        }
        let now = Instant::now();
        let milliseconds = (now - self.began).as_secs_f64() * 1e3;
        self.began = now;
        if let Some(pass) = self.last() {
            pass.kept = kept.iter().map(|&row| row as u8).collect();
            pass.milliseconds = milliseconds;
        }
    }
}

impl<E: Engine> Engine for Recorded<E> {
    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        self.engine.draft(text, kept)
    }

    fn prepare(&mut self, size: usize) -> io::Result<()> {
        self.size = size;
        self.engine.prepare(size)
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        self.engine.guesses()
    }

    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()> {
        if let Some(passes) = &mut self.passes {
            let mut parents: Vec<_> = parents.iter().map(|parent| parent.map_or(-1, |row| row as i8)).collect();
            if self.fills {
                // A replay has the arithmetic of the pass only with the same number of rows.
                parents.resize(parents.len().max(self.size), 0);
            }
            passes.push(Pass { parents, kept: Vec::new(), missing: 0, size: self.size, milliseconds: 0.0 });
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

    fn whole(&self) -> bool {
        self.engine.whole()
    }

    fn abandon(&mut self) -> io::Result<()> {
        self.engine.abandon()
    }
}
