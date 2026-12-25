//! The cycle whose commands the device has before their turn.
//!
//! While the draft runs, the pass after it is encoded and committed. Once the pass
//! runs, the next draft is. Each stands at its gate until the host has the results
//! of the one before, which a bell brings while the device goes on. A gate that
//! gave up has changed nothing, so its command runs again. Every way out of the
//! loop opens the gates that are left.

use super::{Guesser, Joined, Later};
use crate::attention::KEPT_WORDS;
use crate::draft::LEVELS;
use crate::engine::{self, Beside, Encoded, Stepped, Waiting};
use crate::handoff::{Bell, Gate, Kernels, Usual};
use crate::metal::{Device, Running, View};
use crate::output::Candidate;
use crate::speculation::{Guesses, SIZES};
use std::io;
use std::rc::Rc;
use std::time::Instant;

/// A committed draft with the commit of the rows before it.
struct Run {
    running: Running,
    ring: u32,
    /// The most rows that it can take.
    rows: usize,
    /// What its gate was opened with, and when.
    words: Vec<u32>,
    opened: Instant,
}

/// What opens the gate of a run.
enum Words<'a> {
    /// The host, once it knows the text after the one here.
    Wait,
    /// The words of a run that was lost, before the device comes to it.
    Again(Vec<u32>),
    /// The commit of the kept rows, and the text with those rows, also before.
    Of([u32; KEPT_WORDS], &'a [u32], &'a [usize]),
}

/// What every run of the draft uses.
struct Drafts {
    kernels: Rc<Kernels>,
    gate: Gate,
    bell: Bell,
    later: Later,
    kept: View,
    /// The text of the running cycle.
    text: Vec<u32>,
}

pub(super) struct Handoff {
    drafts: Drafts,
    passes: engine::Ahead,
    /// The draft that runs, and the one that waits for the pass.
    draft: Option<Run>,
    next: Option<Run>,
    encoded: Option<Encoded>,
    pass: Option<Waiting>,
    /// When the host last heard the end of a pass or a draft.
    heard: Option<Instant>,
    usual: Usual,
}

impl Drafts {
    fn closed(&self, kept: [u32; KEPT_WORDS]) -> Vec<u32> {
        [&kept[..], &self.later.nothing].concat()
    }

    /// Commits a run behind its gate, for up to `rows` rows.
    fn commit(
        &mut self, device: &Device, beside: &Beside<'_>, guesser: &mut impl Guesser, rows: usize,
        words: Words<'_>,
    ) -> io::Result<Run> {
        let mut command = device.command()?;
        let closed = self.closed(beside.no_kept_words());
        let request = self.later.request.as_ref().unwrap_or(&self.kept);
        self.gate.encode(&mut command, &self.kernels, &closed, [(&self.kept, KEPT_WORDS), (request, self.later.nothing.len())]);
        command.barrier();
        beside.keep_later(&mut command, &self.kept);
        guesser.encode_later(&mut command, &self.text, beside.captures(), rows)?;
        command.barrier();
        let ring = self.bell.encode(&mut command, &self.kernels, &self.later.results)?;
        let words = match words {
            Words::Wait => None,
            Words::Again(words) => Some(words),
            Words::Of(kept, text, rows) => {
                let request = guesser.request(text, rows)?
                    .ok_or_else(|| io::Error::other("the draft does not take the text that it was made for"))?;
                Some([&kept[..], &request].concat())
            }
        };
        if let Some(words) = &words {
            self.gate.open(words);
        }
        Ok(Run { running: command.commit(), ring, rows, words: words.unwrap_or(closed), opened: Instant::now() })
    }

    fn open(&self, run: &mut Run, words: Vec<u32>) {
        self.gate.open(&words);
        (run.words, run.opened) = (words, Instant::now());
    }

    /// Opens a gate for a run that nobody needs.
    fn release(&self, run: &mut Run, beside: &Beside<'_>) {
        self.open(run, self.closed(beside.no_kept_words()));
    }
}

impl Handoff {
    pub(super) fn new(device: &Device, engine: &engine::Engine, guesser: &impl Guesser) -> io::Result<Self> {
        let passes = engine.ahead()?;
        let later = guesser.later()?
            .ok_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "This guesser needs its text before the command"))?;
        let results = later.results.iter().map(View::length).sum::<usize>() / 4;
        Ok(Self {
            drafts: Drafts {
                kernels: passes.kernels.clone(),
                gate: Gate::new(device, KEPT_WORDS + later.nothing.len())?,
                bell: Bell::new(device, results)?,
                kept: device.buffer(KEPT_WORDS * 4)?.whole(),
                text: Vec::new(),
                later,
            },
            passes, draft: None, next: None, encoded: None, pass: None, heard: None, usual: Usual::default(),
        })
    }
}

/// `Joined` calls these only with a handoff.
const THERE: &str = "the handoff is there";

impl<G: Guesser> Joined<'_, G> {
    /// Looks of the gates before they give up: of the draft, of the pass and of its
    /// n-gram rows. For tests.
    pub fn set_patience(&mut self, [draft, pass, rows]: [u32; 3]) {
        let handoff = self.handoff.as_mut().expect(THERE);
        handoff.drafts.gate.polls = draft;
        handoff.passes.set_patience(pass, rows);
    }

    /// Opens every gate after an error, so that the device does not wait.
    fn or_stop<T>(&mut self, result: io::Result<T>) -> io::Result<T> {
        if result.is_err() {
            // The first error says more.
            let _ = self.stop_ahead();
        }
        result
    }

    pub(super) fn draft_ahead(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        let started = self.start_draft(text, kept);
        self.or_stop(started)
    }

    fn start_draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        let keep = self.kept_words(kept)?;
        let committed = self.commit_draft(text, kept, keep);
        if committed.is_err() {
            // The host counts the kept rows, and no command may have brought them.
            self.engine.give_up(self.session);
        }
        committed
    }

    fn commit_draft(&mut self, text: &[u32], kept: &[usize], keep: [u32; KEPT_WORDS]) -> io::Result<()> {
        self.follows(text)?;
        self.guesser.follow(text, &self.best);
        let Handoff { drafts, passes, draft, next, heard, .. } = self.handoff.as_mut().expect(THERE);
        let beside = self.engine.beside(self.session);
        let request = match next {
            Some(_) => self.guesser.request(text, kept)?,
            None => None,
        };
        let run = match (next.take(), request) {
            (Some(mut run), Some(request)) => {
                drafts.open(&mut run, [&keep[..], &request].concat());
                run
            }
            (waiting, _) => {
                if let Some(mut run) = waiting {
                    // It was made for another text.
                    self.spent.misfits += 1;
                    drafts.release(&mut run, &beside);
                    drafts.gate.passed(&run.running);
                    passes.leave(run.running);
                }
                drafts.text.clear();
                drafts.text.extend(text);
                drafts.commit(&self.device, &beside, &mut self.guesser, kept.len(), Words::Of(keep, text, kept))?
            }
        };
        if let Some(heard) = heard.take() {
            self.spent.handoffs[0] += (run.opened - heard).as_secs_f64();
        }
        *draft = Some(run);
        drafts.text.clear();
        drafts.text.extend(text);
        Ok(())
    }

    /// The words that commit the rows of the last pass, if one waits for that.
    fn kept_words(&mut self, kept: &[usize]) -> io::Result<[u32; KEPT_WORDS]> {
        if std::mem::take(&mut self.open) {
            // SAFETY: the caller opens the gate of a command with them, or runs it again.
            return unsafe { self.engine.keep_words(self.session, kept) };
        }
        Ok(self.engine.beside(self.session).no_kept_words())
    }

    pub(super) fn prepare_ahead(&mut self, size: usize) -> io::Result<()> {
        let passes = &mut self.handoff.as_mut().expect(THERE).passes;
        // SAFETY: the pass before has given its results.
        let made = unsafe { self.engine.encode_ahead(self.session, passes, size) };
        let made = self.or_stop(made)?;
        self.handoff.as_mut().expect(THERE).encoded = made;
        Ok(())
    }

    /// Runs a draft again whose gate gave up. The rows that it keeps are still
    /// there, because no pass is committed before the gate has answered.
    fn passed(&mut self, run: Run) -> io::Result<Run> {
        let Handoff { drafts, .. } = self.handoff.as_mut().expect(THERE);
        if drafts.gate.passed(&run.running) {
            return Ok(run);
        }
        self.spent.lost += 1;
        let Run { running, rows, words, .. } = run;
        running.wait()?;
        drafts.commit(&self.device, &self.engine.beside(self.session), &mut self.guesser, rows, Words::Again(words))
    }

    pub(super) fn guesses_ahead(&mut self) -> io::Result<Guesses> {
        let found = self.hear_draft();
        self.or_stop(found)
    }

    fn hear_draft(&mut self) -> io::Result<Guesses> {
        let run = self.handoff.as_mut().expect(THERE).draft.take().ok_or_else(|| io::Error::other("no draft runs"))?;
        let run = self.passed(run)?;
        let Handoff { drafts, passes, encoded, pass, heard, usual, .. } = self.handoff.as_mut().expect(THERE);
        *pass = encoded.take().map(Encoded::commit);
        let Run { running, ring, opened, .. } = run;
        if !drafts.bell.hear(ring, &running, usual.due(opened)) {
            running.wait()?;
            return Err(io::Error::other("The draft ended without its results"));
        }
        if drafts.gate.answered() != Some(true) {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "The device does not see that a gate is open"));
        }
        let now = Instant::now();
        (self.spent.overslept, self.spent.latest) = (drafts.bell.overslept.get(), drafts.bell.latest.get().as_secs_f64());
        usual.learn(now - opened);
        *heard = Some(now);
        self.spent.draft += (now - opened).as_secs_f64();
        passes.leave(running);
        let words = drafts.later.results.iter().map(View::length).sum::<usize>() / 4;
        self.guesser.read_results(&drafts.bell.results(0, words.max(1))?)
    }

    /// Runs the pass that waits. None if there is none.
    pub(super) fn finish_ahead(&mut self) -> io::Result<Option<Stepped<Vec<Vec<Candidate>>>>> {
        if self.handoff.is_none() {
            return Ok(None);
        }
        let finished = self.hear_pass();
        self.or_stop(finished)
    }

    fn hear_pass(&mut self) -> io::Result<Option<Stepped<Vec<Vec<Candidate>>>>> {
        let start = Instant::now();
        let Handoff { drafts, passes, next, pass, heard, .. } = self.handoff.as_mut().expect(THERE);
        let Some(waiting) = pass.take() else {
            // The engine waits for its own commands only.
            passes.collect()?;
            self.spent.device += passes.taken();
            *heard = None;
            return Ok(None);
        };
        let (tokens, parents) = &self.rows;
        let rows = waiting.rows();
        let (device, guesser) = (&self.device, &mut self.guesser);
        // SAFETY: the draft has passed its gate, and with it the commit of the rows before.
        let mut stepped = unsafe {
            self.engine.verify_ahead(self.session, passes, waiting, tokens, parents, |beside| {
                // No path of a tree has more rows.
                *next = Some(drafts.commit(device, &beside, guesser, rows.min(LEVELS + 1), Words::Wait)?);
                Ok(())
            })?
        };
        let before = heard.take();
        let lost = stepped.is_none();
        if lost {
            // The number of rows picks the kernels, and those round in their own ways.
            // The same pass again gives the bits that the lost one would have given.
            self.spent.lost += 1;
            if let Some(mut run) = next.take() {
                drafts.release(&mut run, &self.engine.beside(self.session));
                drafts.gate.passed(&run.running);
                passes.leave(run.running);
            }
            stepped = Some(self.engine.verify_again(self.session, passes, rows, tokens, parents)?);
        }
        if let Some(index) = SIZES.iter().position(|&size| size == rows) {
            self.spent.filled[index] += (rows - tokens.len()) as u64;
        }
        self.spent.device += passes.taken();
        if !lost {
            *heard = Some(Instant::now());
            if let (Some(stepped), Some(before)) = (&stepped, before) {
                self.spent.handoffs[1] += (start - before + stepped.encode).as_secs_f64();
            }
        }
        Ok(stepped)
    }

    /// Commits the kept rows with the draft that waits. False if none does.
    pub(super) fn settle_ahead(&mut self, kept: &[usize]) -> io::Result<bool> {
        let Some(mut run) = self.handoff.as_mut().and_then(|handoff| handoff.next.take()) else { return Ok(false) };
        let words = self.kept_words(kept);
        let Handoff { drafts, .. } = self.handoff.as_mut().expect(THERE);
        // The draft runs for nothing, but it adds no rows to its window.
        match &words {
            Ok(words) => drafts.open(&mut run, drafts.closed(*words)),
            Err(_) => drafts.release(&mut run, &self.engine.beside(self.session)),
        }
        let run = self.passed(run).inspect_err(|_| self.engine.give_up(self.session))?;
        self.handoff.as_mut().expect(THERE).passes.leave(run.running);
        words.map(|_| true)
    }

    /// Waits for the end of the commands that have given their results.
    pub(super) fn collect(&mut self) -> io::Result<()> {
        self.handoff.as_mut().map_or(Ok(()), |handoff| handoff.passes.collect())
    }

    /// Gives the draft the last kept rows of a reply, once no earlier run is left.
    pub(super) fn read_kept(&mut self, kept: &[usize]) -> io::Result<()> {
        self.handoff.as_mut().expect(THERE).passes.collect()?;
        if kept.is_empty() {
            return Ok(());
        }
        let mut command = self.device.command()?;
        self.guesser.read(&mut command, self.session.tokens() as usize, self.session.captures(), kept)?;
        command.commit().wait().map(drop)
    }

    /// Lets every command go that the device has, and waits for them. The rows that
    /// the loop kept stay kept.
    pub(super) fn stop_ahead(&mut self) -> io::Result<()> {
        let Some(handoff) = self.handoff.as_mut() else { return Ok(()) };
        handoff.encoded = None;
        let (draft, pass, next) = (handoff.draft.take(), handoff.pass.take(), handoff.next.take());
        let kept = match draft {
            Some(run) => self.passed(run).map(Some),
            None => Ok(None),
        };
        let Handoff { drafts, passes, .. } = self.handoff.as_mut().expect(THERE);
        // SAFETY: a pass is committed only behind a draft that has passed its gate.
        let dropped = pass.map_or(Ok(()), |pass| unsafe { self.engine.drop_ahead(self.session, passes, pass) });
        if let Some(mut run) = next {
            drafts.release(&mut run, &self.engine.beside(self.session));
            passes.leave(run.running);
        }
        let kept = kept.map(|run| run.into_iter().for_each(|run| passes.leave(run.running)));
        let ended = passes.collect();
        self.spent.device += passes.taken();
        kept.and(dropped).and(ended)
    }
}

/// The session may serve again after this, so no command that uses it runs on.
impl<G: Guesser> Drop for Joined<'_, G> {
    fn drop(&mut self) {
        // Nobody is left who could take an error.
        let _ = self.stop_ahead();
    }
}
