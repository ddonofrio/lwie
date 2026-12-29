//! The cycle on the device: the engine's passes and the DFlash2 draft.

use super::{Cycle, Doing, Engine, Guesses, Lattice, Recorder, Share, CANDIDATES, LEVELS};
use crate::dense_product::MOST_ROWS;
use crate::draft::{Draft, Request, Vocabulary, MOST_ROWS as MOST_JOINED};
use crate::engine::{self, Copy, Session};
use crate::metal::{now, Command, Device, Running, Times, View};
use crate::output::sampler::Settings;
use crate::output::Candidate;
use crate::prompt::Options;
use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};

/// What gives the guesses of a cycle.
pub trait Guesser {
    /// Takes the text before a run, and the target's best tokens after each row of
    /// the pass before it. Those may come soon, also after a refused guess.
    fn follow(&mut self, _text: &[u32], _best: &[Vec<Candidate>]) {}
    /// Adds a run to `command`, after the last token of `text`. `captures` has the
    /// target's rows of the tokens before it that no run has read, at the places
    /// `rows` and in the order of the text. Without a barrier, the run starts
    /// beside what the command already has.
    fn encode(
        &mut self,
        command: &mut Command,
        text: &[u32],
        captures: &View,
        rows: &[usize],
    ) -> io::Result<()>;
    /// Adds the rows of the last of `known` tokens, and guesses nothing.
    fn read(
        &mut self,
        command: &mut Command,
        known: usize,
        captures: &View,
        rows: &[usize],
    ) -> io::Result<()>;
    /// As `read` for any number of rows, in commands of its own that have ended when it
    /// returns.
    fn read_window(
        &mut self,
        device: &Device,
        known: usize,
        captures: &View,
        rows: &[usize],
    ) -> io::Result<()> {
        let mut read = known - rows.len();
        rows.chunks(MOST_JOINED).try_for_each(|part| {
            read += part.len();
            let mut command = device.command()?;
            self.read(&mut command, read, captures, part)?;
            command.commit().wait().map(drop)
        })
    }
    /// The guesses of the last run, whose command has ended.
    fn guesses(&mut self) -> io::Result<Guesses>;
    /// The positions whose rows it still has.
    fn held(&self) -> Range<usize> {
        0..usize::MAX
    }
    /// The text goes back to its first `tokens` tokens. None are left of another text.
    fn keep(&mut self, _tokens: usize) {}
}

/// No draft: every cycle is a plain step.
#[derive(Debug, Clone, Copy, Default)]
pub struct Nothing;

impl Guesser for Nothing {
    fn encode(&mut self, _: &mut Command, _: &[u32], _: &View, _: &[usize]) -> io::Result<()> {
        Ok(())
    }

    fn read(&mut self, _: &mut Command, _: usize, _: &View, _: &[usize]) -> io::Result<()> {
        Ok(())
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        Ok(Guesses {
            ids: [[0; CANDIDATES]; LEVELS],
            scores: vec![f32::NEG_INFINITY; Lattice::SCORES],
        })
    }
}

/// A draft as one request uses it.
#[derive(Debug)]
pub struct DFlash<'a> {
    draft: &'a mut Draft,
    /// Whether the runs guess from the list.
    listed: bool,
    /// Tokens of the text that the list has, once it has started on this request.
    followed: Option<usize>,
}

impl<'a> DFlash<'a> {
    /// The form that wins at the temperature of a request (`../../../draft.md`).
    pub fn new(draft: &'a mut Draft, temperature: f64) -> Self {
        if temperature > 0.0 {
            Self::with_list(draft)
        } else {
            Self::with_ranges(draft)
        }
    }

    /// Guesses from the most frequent tokens and those that the request suggests.
    pub fn with_list(draft: &'a mut Draft) -> Self {
        Self {
            draft,
            listed: true,
            followed: None,
        }
    }

    /// Guesses from the ranges of Splash.
    pub fn with_ranges(draft: &'a mut Draft) -> Self {
        Self {
            draft,
            listed: false,
            followed: None,
        }
    }

    fn prepare(&mut self, token: u32, known: usize, rows: &[usize]) -> io::Result<()> {
        let rows: Vec<_> = rows.iter().map(|&row| row as u32).collect();
        // The loop computes the odds itself, from the scores.
        let request = Request {
            token,
            known,
            rows: &rows,
            temperature: 0.0,
            cut: 1.0,
        };
        // SAFETY: `Device` waits for each command of the draft before the next.
        unsafe { self.draft.prepare(&request) }
    }
}

impl Guesser for DFlash<'_> {
    fn follow(&mut self, text: &[u32], best: &[Vec<Candidate>]) {
        if !self.listed {
            return;
        }
        let list = self.draft.list();
        list.go_on(text, self.followed);
        self.followed = Some(text.len());
        list.offer(best.iter().flatten().map(|candidate| candidate.id));
    }

    fn encode(
        &mut self,
        command: &mut Command,
        text: &[u32],
        captures: &View,
        rows: &[usize],
    ) -> io::Result<()> {
        let Some((&token, before)) = text.split_last() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the draft needs a known token",
            ));
        };
        self.prepare(token, before.len(), rows)?;
        let span = if self.listed {
            self.draft.list().span()
        } else {
            Vocabulary::of(text).into()
        };
        if span.tiles > 0 {
            // SAFETY: as in `prepare`.
            unsafe { self.draft.prepare_list() };
        }
        self.draft.encode(command, captures, rows.len(), span);
        Ok(())
    }

    fn read(
        &mut self,
        command: &mut Command,
        known: usize,
        captures: &View,
        rows: &[usize],
    ) -> io::Result<()> {
        // Such a run reads no token.
        self.prepare(0, known, rows)?;
        self.draft.encode_window(command, captures, rows.len());
        Ok(())
    }

    fn read_window(
        &mut self,
        device: &Device,
        known: usize,
        captures: &View,
        rows: &[usize],
    ) -> io::Result<()> {
        let rows: Vec<_> = rows.iter().map(|&row| row as u32).collect();
        // SAFETY: `Joined` waits for each run, and this call for its own commands.
        unsafe { self.draft.read_window(device, captures, known, &rows) }
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        // SAFETY: the caller has waited for the run.
        let found = unsafe { self.draft.guesses()? };
        Ok(Guesses {
            ids: found.ids,
            scores: found.table,
        })
    }

    fn held(&self) -> Range<usize> {
        self.draft.held()
    }

    fn keep(&mut self, tokens: usize) {
        self.draft.keep(tokens);
    }
}

/// Seconds that the parts of a reply took.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Spent {
    /// Commands that commit the kept rows and run the draft, on the device.
    pub draft: f64,
    /// Reads of the prompt's last rows by the draft, after the first token.
    pub window: f64,
    /// Passes, from the call to the result.
    pub passes: f64,
    /// The host's part before the last command of a pass was committed.
    pub encode: f64,
    /// Reads of the n-gram rows, which run beside the encoding.
    pub fetch: f64,
    /// Commands of the passes on the device. The rest of `passes` is time
    /// without work for it.
    pub device: f64,
    /// Passes that ran twice because an expert came too late.
    pub repeated: u64,
}

/// The engine with a session and a draft, for one reply.
pub struct Joined<'a, G> {
    device: Device,
    engine: &'a mut engine::Engine,
    session: &'a mut Session,
    guesser: G,
    sampler: Settings,
    running: Option<Running>,
    /// A pass waits for its kept rows.
    open: bool,
    rows: (Vec<u32>, Vec<Option<usize>>),
    best: Vec<Vec<Candidate>>,
    spent: Spent,
    record: Option<Recorder>,
    unread: Option<Unread>,
}

impl<'a, G: Guesser> Joined<'a, G> {
    /// The guesser has read the rows of every token of the session that it needs, or
    /// `after` names them.
    pub fn new(
        device: &Device,
        engine: &'a mut engine::Engine,
        session: &'a mut Session,
        guesser: G,
        sampler: Settings,
    ) -> io::Result<Self> {
        sampler.validate()?;
        Ok(Self {
            device: device.clone(),
            engine,
            session,
            guesser,
            sampler,
            running: None,
            open: false,
            rows: Default::default(),
            best: Vec::new(),
            spent: Spent::default(),
            record: None,
            unread: None,
        })
    }

    /// The guesser still has to read these rows. `Engine::begin` does it.
    pub fn after(mut self, unread: Unread) -> Self {
        self.unread = Some(unread);
        self
    }

    pub fn spent(&self) -> Spent {
        self.spent
    }

    /// Notes when the device and the host work, from the next cycle on. It adds
    /// about a dozen clock readings to a cycle, and one for each edge of a wait.
    pub fn record(&mut self) {
        self.record = Some(Recorder::default());
    }

    /// The cycles since `record` that have ended.
    pub fn cycles(self) -> Vec<Cycle> {
        self.record.map_or(Vec::new(), Recorder::cycles)
    }

    fn mark(&mut self, doing: Doing) {
        if let Some(record) = &mut self.record {
            record.mark(doing, now());
        }
    }

    /// Commits the kept rows, beside what `more` adds, in one command.
    fn keep(
        &mut self,
        kept: &[usize],
        more: impl FnOnce(&mut Self, &mut Command) -> io::Result<()>,
    ) -> io::Result<Running> {
        let mut command = self.device.command()?;
        if std::mem::take(&mut self.open) {
            // SAFETY: the command is committed below, also after an error of `more`,
            // and commands run in the order of their commits.
            unsafe { self.engine.keep(&mut command, self.session, kept)? };
        }
        let added = more(self, &mut command);
        let running = command.commit();
        added.map(|()| running)
    }
}

/// What reading a prompt gave.
#[derive(Debug)]
pub struct Begun {
    /// The best tokens to follow.
    pub best: Vec<Candidate>,
    /// What the draft still has to read.
    pub unread: Unread,
    /// The prompt pass, and the steps after it.
    pub pass: Duration,
    pub steps: Duration,
}

/// The captured rows of a prompt that the draft has not read yet. The first token
/// does not need them, so it can go out before. The next pass writes over the last of
/// them, so `Joined::after` takes them, or `read` has to come before that pass.
#[derive(Debug, Default)]
pub struct Unread {
    /// The rows of the pass, the places that it has, and the positions to read.
    window: Option<(View, usize, Range<usize>)>,
    /// The places of the steps' rows in `Session::captures`, and the tokens up to them.
    last: Option<(Vec<usize>, usize)>,
}

impl Unread {
    /// Gives the rows to the guesser in the order of the text, and the memory back.
    pub fn read(
        self,
        device: &Device,
        engine: &mut engine::Engine,
        session: &Session,
        guesser: &mut impl Guesser,
    ) -> io::Result<()> {
        let Self { window, last } = self;
        if let Some((window, held, positions)) = window {
            let (known, rows) = (
                positions.end,
                positions
                    .map(|position| position % held)
                    .collect::<Vec<_>>(),
            );
            guesser.read_window(device, known, &window, &rows)?;
            drop(window);
            engine.lend(0);
        }
        last.map_or(Ok(()), |(rows, known)| {
            guesser.read_window(device, known, session.captures(), &rows)
        })
    }
}

/// Reads a prompt, for the draft too, and gives the best tokens to follow it. With
/// `options` it goes through the prompt pass, or all but the last token of it if
/// `Engine::answers` says no. A text of one token takes a step. The pass needs the
/// matrix units, and fills `copies`, as `Engine::prompt_with_copies` does.
/// Without `options` every token is a plain step, which is slow, and gives
/// the bits that the checks of an engine with `Settings::registers` need.
pub fn read_prompt(
    device: &Device,
    engine: &mut engine::Engine,
    session: &mut Session,
    guesser: &mut impl Guesser,
    prompt: &[u32],
    options: Option<&Options>,
    copies: &[Copy],
) -> io::Result<Vec<Candidate>> {
    let Begun { best, unread, .. } =
        start_prompt(device, engine, session, guesser, prompt, options, copies)?;
    unread.read(device, engine, session, guesser)?;
    Ok(best)
}

/// As `read_prompt`, but the draft does not read the last rows yet, which
/// `Begun::unread` holds.
pub fn start_prompt(
    device: &Device,
    engine: &mut engine::Engine,
    session: &mut Session,
    guesser: &mut impl Guesser,
    prompt: &[u32],
    options: Option<&Options>,
    copies: &[Copy],
) -> io::Result<Begun> {
    guesser.keep(session.tokens() as usize);
    // A request that failed can have left its rows unread.
    engine.lend(0);
    let begun = Instant::now();
    let (mut steps, mut unread) = (prompt, Unread::default());
    let mut best = Vec::new();
    // A prompt that goes on from a copy has the bits of the whole one, so there a single
    // token takes the pass too.
    let rest = options
        .filter(|_| prompt.len() + session.tokens() as usize > 1)
        .zip(prompt.split_last());
    if let Some((options, (last, before))) =
        rest.filter(|(options, (_, before))| !before.is_empty() || engine.answers(options))
    {
        let first = session.tokens() as usize;
        let (window, left): (_, &[u32]) = if engine.answers(options) {
            let read = engine.prompt_with_answer(session, prompt, options, copies)?;
            best = read.best;
            (read.window, &[])
        } else {
            (
                engine
                    .prompt_with_copies(session, before, options, copies)?
                    .window,
                std::slice::from_ref(last),
            )
        };
        let end = session.tokens() as usize;
        let held = options.window.min(end);
        if let Some(window) = window {
            engine.lend(window.length());
            unread.window = Some((window, held, first.max(end - held)..end));
        }
        steps = left;
    }
    let pass = begun.elapsed();
    // Fewer tokens than the places for captured rows.
    for part in steps.chunks(MOST_ROWS / 2) {
        if unread.last.is_some() {
            // These steps write over the rows of those before.
            std::mem::take(&mut unread).read(device, engine, session, guesser)?;
        }
        let mut rows = Vec::with_capacity(part.len());
        for &token in part {
            rows.push(Session::place(session.tokens()));
            best = engine.step(session, token)?.best;
        }
        unread.last = Some((rows, session.tokens() as usize));
    }
    Ok(Begun {
        best,
        unread,
        pass,
        steps: begun.elapsed() - pass,
    })
}

impl<G: Guesser> Engine for Joined<'_, G> {
    fn begin(&mut self) -> io::Result<()> {
        let Some(unread) = self.unread.take() else {
            return Ok(());
        };
        let start = Instant::now();
        unread.read(&self.device, self.engine, self.session, &mut self.guesser)?;
        self.spent.window = start.elapsed().as_secs_f64();
        Ok(())
    }

    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        if let Some(record) = &mut self.record {
            let at = now();
            record.end(kept, at);
            record.start(at);
        }
        self.guesser.follow(text, &self.best);
        let running = self.keep(kept, |own, command| {
            let read = own.session.tokens() as usize;
            if read + 1 != text.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "the session has read {read} tokens of a text of {}",
                        text.len()
                    ),
                ));
            }
            own.guesser
                .encode(command, text, own.session.captures(), kept)
        })?;
        self.running = Some(running);
        self.mark(Doing::Commit);
        Ok(())
    }

    /// The engine encodes a pass when it starts.
    fn prepare(&mut self, _: usize) -> io::Result<()> {
        self.mark(Doing::Learn);
        Ok(())
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        self.mark(Doing::Caller);
        if let Some(running) = self.running.take() {
            let times = running.wait()?;
            self.spent.draft += seconds(&[times]);
            if let Some(cycle) = self.record.as_mut().and_then(Recorder::running) {
                cycle.draft.push((times.start, times.end));
            }
        }
        self.mark(Doing::AwaitDraft);
        self.guesser.guesses()
    }

    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()> {
        self.rows = (tokens.to_vec(), parents.to_vec());
        self.mark(Doing::Tree);
        Ok(())
    }

    fn finish(&mut self) -> io::Result<u64> {
        self.engine.form.clocked = self.record.is_some();
        let stepped = self
            .engine
            .verify(self.session, &self.rows.0, &self.rows.1)?;
        self.open = true;
        let spent = &mut self.spent;
        spent.passes += stepped.total.as_secs_f64();
        spent.encode += stepped.encode.as_secs_f64();
        spent.fetch += stepped.fetch.as_secs_f64();
        spent.device += seconds(&stepped.times);
        spent.repeated += u64::from(stepped.repeated);
        if let (Some(record), Some(clock)) = (&mut self.record, &stepped.clock) {
            if stepped.repeated {
                record.mark(Doing::Lost, clock.began);
            }
            record.mark(Doing::Encode, clock.encoded);
            record.mark(Doing::Fetch, clock.ready);
            record.mark(Doing::AwaitPass, now());
            if let Some(cycle) = record.running() {
                (cycle.tokens, cycle.parents) = self.rows.clone();
                (cycle.missing, cycle.waits) = (stepped.reads, stepped.waits);
                cycle.lost = stepped.repeated;
                cycle.pass = stepped
                    .times
                    .iter()
                    .map(|times| (times.start, times.end))
                    .collect();
                cycle.served.clone_from(&clock.served);
                cycle.fetch = stepped.fetch.as_secs_f64();
            }
        }
        self.best = stepped.best;
        Ok(stepped.reads as u64)
    }

    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        let depth = std::iter::successors(Some(row), |&row| self.rows.1[row]).count();
        let position = self.session.tokens() + depth as u32;
        Ok(self
            .engine
            .odds(&self.sampler, row, position, &self.best[row])?
            .into_iter()
            .map(|share| (share.id, share.odds))
            .collect())
    }

    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        if let Some(record) = &mut self.record {
            record.end(kept, now());
        }
        // The next prompt of the text needs the last rows too.
        self.keep(kept, |own, command| match kept {
            [] => Ok(()),
            _ => own.guesser.read(
                command,
                own.session.tokens() as usize,
                own.session.captures(),
                kept,
            ),
        })?
        .wait()
        .map(drop)
    }
}

/// The time in which at least one of the commands ran.
fn seconds(times: &[Times]) -> f64 {
    let mut spans: Vec<_> = times.iter().map(|times| (times.start, times.end)).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut sum, mut end) = (0.0, f64::NEG_INFINITY);
    for (start, own) in spans {
        sum += (own - start.max(end)).max(0.0);
        end = end.max(own);
    }
    sum
}
