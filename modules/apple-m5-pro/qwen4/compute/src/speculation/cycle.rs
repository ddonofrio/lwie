//! The order of a cycle on the device and the host.

use super::{Copies, Costs, Counts, Draws, Lattice, Shape, Share, Speculation, CANDIDATES, LEVELS};
use std::io;
use std::time::Instant;

/// The candidates of a run, which `Lattice` explains.
#[derive(Debug, Clone)]
pub struct Guesses {
    pub ids: [[u32; CANDIDATES]; LEVELS],
    pub scores: Vec<f32>,
}

/// The draft and the target's pass, as a cycle uses them.
///
/// The calls of a cycle come in the order below. A `kept` list is the path of the
/// last pass whose rows belong to the text, from row 0. It is empty in the first
/// cycle, whose rows the prompt has already committed.
pub trait Engine {
    /// What the reply still needs of the prompt. The caller has the first token by then,
    /// and no cycle counts the time.
    fn begin(&mut self) -> io::Result<()>;
    /// Commits the kept rows and starts the draft after the last token of `text`,
    /// in one command. Returns without waiting for it.
    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()>;
    /// Encodes a pass of `size` rows while the draft runs. Its rows come later.
    fn prepare(&mut self, size: usize) -> io::Result<()>;
    /// Waits for the draft.
    fn guesses(&mut self) -> io::Result<Guesses>;
    /// Starts the pass that `prepare` encoded. It may leave rows empty.
    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()>;
    /// Waits for the pass and gives the experts it missed.
    fn finish(&mut self) -> io::Result<u64>;
    /// The odds of the token after a row of the finished pass, as the request
    /// samples it.
    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>>;
    /// Commits the kept rows and starts nothing, at the end of a reply.
    fn settle(&mut self, kept: &[usize]) -> io::Result<()>;
}

/// What a reply asks of the loop.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    pub shape: Shape,
    pub costs: Costs,
    /// Chooses the same rows in every run of a seed.
    pub repeatable: bool,
    /// Tokens after the first one, which the prompt's last row gave.
    pub tokens: usize,
    pub stops: Vec<u32>,
}

/// A reply in progress. The device works on the next cycle while the caller has
/// the tokens of the last one.
#[derive(Debug)]
pub struct Generation<E, D> {
    engine: E,
    choices: Speculation<D>,
    /// The prompt and the reply.
    text: Vec<u32>,
    left: usize,
    stops: Vec<u32>,
    /// When the running cycle began. None once the reply has ended.
    began: Option<Instant>,
    /// The kept rows of the last cycle, which `end` commits.
    last: Vec<usize>,
    /// When the caller got control. Its time is not the cycle's, or a slow reader
    /// would make every row look expensive.
    given: Instant,
}

impl<E: Engine, D: Draws> Generation<E, D> {
    /// `text` ends with the first token of the reply, which no pass has read.
    pub fn start(mut engine: E, text: Vec<u32>, reply: Reply, draws: D) -> io::Result<Self> {
        let Some(last) = text.last() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a reply needs a known token",
            ));
        };
        let ends = reply.tokens == 0 || reply.stops.contains(last);
        let mut choices = Speculation::new(reply.shape, reply.costs, reply.repeatable, draws);
        engine.begin()?;
        let began = Instant::now();
        if !ends {
            engine.draft(&text, &[])?;
            choices.read(&text);
            engine.prepare(choices.size())?;
        }
        Ok(Self {
            engine,
            choices,
            text,
            left: reply.tokens,
            stops: reply.stops,
            began: (!ends).then_some(began),
            last: Vec::new(),
            given: Instant::now(),
        })
    }

    /// As `Speculation::learned`, before the first tokens.
    pub fn learned(mut self, copies: Copies) -> Self {
        self.choices = self.choices.learned(copies);
        self
    }

    /// What the copied guesses showed so far, for the next reply of the same kind.
    pub fn copies(&self) -> &Copies {
        self.choices.copies()
    }

    /// The tokens of the next cycle, or none after the end. An error ends the
    /// reply, and the state of the engine is then unknown.
    pub fn next_tokens(&mut self) -> io::Result<Option<Vec<u32>>> {
        // A failure below leaves no cycle running.
        let Some(began) = self.began.take() else {
            return Ok(None);
        };
        // The draft can run in that time, so a slow caller hides a part of it.
        let held = self.given.elapsed();
        let guesses = self.engine.guesses()?;
        let lattice = Lattice {
            ids: &guesses.ids,
            scores: &guesses.scores,
        };
        let last = *self.text.last().expect("a reply has a known token");
        let tree = self.choices.grow(last, &lattice, self.left, &self.stops);
        self.engine.verify(&tree.tokens(), &tree.parents())?;
        let missing = self.engine.finish()?;
        let kept = self.choices.accept(&tree, |row| self.engine.odds(row))?;
        self.text.extend(&kept.tokens);
        self.left -= kept.tokens.len();
        let ends = self.left == 0
            || kept
                .tokens
                .last()
                .is_some_and(|token| self.stops.contains(token));
        let now = Instant::now();
        if ends {
            self.last.clone_from(&kept.rows);
        } else {
            self.engine.draft(&self.text, &kept.rows)?;
        }
        self.choices.finish(
            &tree,
            &kept,
            missing,
            (now - began).saturating_sub(held).as_secs_f64() * 1e3,
        );
        if !ends {
            self.choices.read(&self.text);
            self.engine.prepare(self.choices.size())?;
            self.began = Some(now);
        }
        self.given = Instant::now();
        Ok(Some(kept.tokens))
    }

    pub fn counts(&self) -> &Counts {
        self.choices.counts()
    }

    /// Ends the reply, also before its end. A draft that runs has already
    /// committed the kept rows, so only its guesses are lost.
    pub fn end(self) -> io::Result<(E, Vec<u32>, Counts)> {
        self.end_at(|text| text.len())
    }

    /// As `end`, but for a caller that knows how much of the text the next prompt
    /// repeats. A state cannot go back, and the rows of the last cycle are not in it yet,
    /// so those past the first `lasts` tokens stay out. If an earlier cycle has read such
    /// a token, or the caller left before the end, all of them count.
    pub fn end_at(
        mut self,
        lasts: impl FnOnce(&[u32]) -> usize,
    ) -> io::Result<(E, Vec<u32>, Counts)> {
        if self.began.take().is_some() {
            self.engine.guesses()?;
        }
        if !self.last.is_empty() {
            // No pass has read the last token.
            let before = self.text.len() - 1 - self.last.len();
            if let Some(rows) = lasts(&self.text).checked_sub(before) {
                self.last.truncate(rows);
            }
            self.engine.settle(&self.last)?;
        }
        Ok((self.engine, self.text, self.choices.counts))
    }
}
