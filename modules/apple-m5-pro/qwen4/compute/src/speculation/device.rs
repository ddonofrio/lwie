//! The cycle on the device: the engine's passes and the DFlash2 draft.

mod ahead;

use super::{Cycle, Doing, Engine, Guesses, Lattice, Recorder, Share, CANDIDATES, LEVELS, SIZES};
use crate::dense_product::MOST_ROWS;
use crate::draft::{self, Draft, Request, Vocabulary};
use crate::draft::list::Span;
use crate::engine::{self, Copy, Session};
use crate::metal::{now, Command, Device, Running, Times, View};
use ahead::Handoff;
use crate::output::sampler::Settings;
use crate::output::Candidate;
use crate::prompt::Options;
use std::io;
use std::ops::Range;

/// What gives the guesses of a cycle.
pub trait Guesser {
    /// Takes the text before a run, and the target's best tokens after each row of
    /// the pass before it. Those may come soon, also after a refused guess.
    fn follow(&mut self, _text: &[u32], _best: &[Vec<Candidate>]) {}
    /// Adds a run to `command`, after the last token of `text`. `captures` has the
    /// target's rows of the tokens before it that no run has read, at the places
    /// `rows` and in the order of the text. Without a barrier, the run starts
    /// beside what the command already has.
    fn encode(&mut self, command: &mut Command, text: &[u32], captures: &View, rows: &[usize]) -> io::Result<()>;
    /// Adds the rows of the last of `known` tokens, and guesses nothing.
    fn read(&mut self, command: &mut Command, known: usize, captures: &View, rows: &[usize]) -> io::Result<()>;
    /// The guesses of the last run, whose command has ended.
    fn guesses(&mut self) -> io::Result<Guesses>;
    /// The positions whose rows it still has.
    fn held(&self) -> Range<usize> {
        0..usize::MAX
    }
    /// The text goes back to its first `tokens` tokens. None are left of another text.
    fn keep(&mut self, _tokens: usize) {}

    /// For a run whose command is committed before its text is known. None if the
    /// guesser has no such run. The other calls below are then never made.
    fn later(&self) -> io::Result<Option<Later>> {
        Ok(None)
    }
    /// Adds such a run. `text` is the one of the cycle before, and the run gets at
    /// most `rows` rows of `captures`.
    fn encode_later(&mut self, _command: &mut Command, _text: &[u32], _captures: &View, _rows: usize) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "This guesser needs its text before the command"))
    }
    /// The words for `Later::request`, as `encode` takes the text and the rows. The
    /// run may be committed, but waits. None if `encode_later` chose something that
    /// does not fit this text.
    fn request(&mut self, _text: &[u32], _rows: &[usize]) -> io::Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// The guesses from the bytes that the run left in `Later::results`, one view
    /// after the other.
    fn read_results(&mut self, _results: &View) -> io::Result<Guesses> {
        self.guesses()
    }
}

/// The memory of a run that is encoded before its text is known.
#[derive(Debug, Clone, Default)]
pub struct Later {
    /// Where the kernels read the request.
    pub request: Option<View>,
    /// The words of a request that changes nothing which a later run reads.
    pub nothing: Vec<u32>,
    /// What the host reads after the run.
    pub results: Vec<View>,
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
        Ok(Guesses { ids: [[0; CANDIDATES]; LEVELS], scores: vec![f32::NEG_INFINITY; Lattice::SCORES] })
    }

    fn later(&self) -> io::Result<Option<Later>> {
        Ok(Some(Later::default()))
    }

    fn encode_later(&mut self, _: &mut Command, _: &[u32], _: &View, _: usize) -> io::Result<()> {
        Ok(())
    }

    fn request(&mut self, _: &[u32], _: &[usize]) -> io::Result<Option<Vec<u32>>> {
        Ok(Some(Vec::new()))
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
    /// What the last run that `encode_later` added reads of the head.
    span: Span,
}

impl<'a> DFlash<'a> {
    /// The form that wins at the temperature of a request (`../../../draft.md`).
    pub fn new(draft: &'a mut Draft, temperature: f64) -> Self {
        if temperature > 0.0 { Self::with_list(draft) } else { Self::with_ranges(draft) }
    }

    /// Guesses from the ranges of Splash.
    pub fn with_ranges(draft: &'a mut Draft) -> Self {
        Self { draft, listed: false, followed: None, span: Vocabulary::Whole.into() }
    }

    /// Guesses from the most frequent tokens and those that the request suggests.
    pub fn with_list(draft: &'a mut Draft) -> Self {
        Self { listed: true, ..Self::with_ranges(draft) }
    }

    /// What a run after `text` reads of the head.
    fn span(&mut self, text: &[u32]) -> Span {
        if self.listed { self.draft.list().span() } else { Vocabulary::of(text).into() }
    }

    fn prepare(&mut self, token: u32, known: usize, rows: &[usize]) -> io::Result<()> {
        let rows: Vec<_> = rows.iter().map(|&row| row as u32).collect();
        // SAFETY: `Joined` waits for each run of the draft before the next.
        unsafe { self.draft.prepare(&Self::request(token, known, &rows)) }
    }

    /// The loop computes the odds itself, from the scores.
    fn request(token: u32, known: usize, rows: &[u32]) -> Request<'_> {
        Request { token, known, rows, temperature: 0.0, cut: 1.0 }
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

    fn encode(&mut self, command: &mut Command, text: &[u32], captures: &View, rows: &[usize]) -> io::Result<()> {
        let Some((&token, before)) = text.split_last() else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the draft needs a known token"));
        };
        self.prepare(token, before.len(), rows)?;
        let span = self.span(text);
        if span.tiles > 0 {
            // SAFETY: as in `prepare`.
            unsafe { self.draft.prepare_list() };
        }
        self.draft.encode(command, captures, rows.len(), span);
        Ok(())
    }

    fn read(&mut self, command: &mut Command, known: usize, captures: &View, rows: &[usize]) -> io::Result<()> {
        // Such a run reads no token.
        self.prepare(0, known, rows)?;
        self.draft.encode_window(command, captures, rows.len());
        Ok(())
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        // SAFETY: the caller has waited for the run.
        let found = unsafe { self.draft.guesses() };
        Ok(Guesses { ids: found.ids, scores: found.table })
    }

    fn held(&self) -> Range<usize> {
        self.draft.held()
    }

    fn keep(&mut self, tokens: usize) {
        self.draft.keep(tokens);
    }

    fn later(&self) -> io::Result<Option<Later>> {
        let results = self.draft.results()?.into();
        Ok(Some(Later { request: Some(self.draft.request().clone()), nothing: self.draft.nothing().into(), results }))
    }

    fn encode_later(&mut self, command: &mut Command, text: &[u32], captures: &View, rows: usize) -> io::Result<()> {
        self.span = self.span(text);
        self.draft.encode(command, captures, rows, self.span);
        Ok(())
    }

    fn request(&mut self, text: &[u32], rows: &[usize]) -> io::Result<Option<Vec<u32>>> {
        let Some((&token, before)) = text.split_last() else {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the draft needs a known token"));
        };
        let fits = if self.listed { self.draft.list().fits(self.span) } else { self.span == Vocabulary::of(text).into() };
        if !fits {
            return Ok(None);
        }
        if self.span.tiles > 0 {
            // SAFETY: as below.
            unsafe { self.draft.prepare_list() };
        }
        let rows: Vec<_> = rows.iter().map(|&row| row as u32).collect();
        // SAFETY: `Joined` has the results of the run before, and the next one waits.
        unsafe { self.draft.prepare_later(&Self::request(token, before.len(), &rows)) }.map(|words| Some(words.into()))
    }

    fn read_results(&mut self, results: &View) -> io::Result<Guesses> {
        let mut ids = [[0; CANDIDATES]; LEVELS];
        // SAFETY: the caller has waited for the results.
        unsafe {
            for (level, ids) in ids.iter_mut().enumerate() {
                ids.copy_from_slice(&results.read(level * CANDIDATES, CANDIDATES));
            }
            Ok(Guesses { ids, scores: results.read(LEVELS * CANDIDATES, Lattice::SCORES) })
        }
    }
}

/// Seconds that the parts of a reply took.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Spent {
    /// Commands that commit the kept rows and run the draft, on the device.
    pub draft: f64,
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
    /// With `Joined::ahead`, from the host's hearing of a pass to its start of the
    /// draft, and from that of the draft to its start of the pass. The device has
    /// no work in that time and in the few microseconds in which each side sees
    /// the other. `draft` and `device` then hold the waits too.
    pub handoffs: [f64; 2],
    /// Commands whose gate the host opened too late, and drafts that did not fit.
    pub lost: u64,
    pub misfits: u64,
    /// Rows that repeated the first one, because the tree had fewer than the pass,
    /// for each of `SIZES`.
    pub filled: [u64; SIZES.len()],
    /// Drafts that had ended when the host woke to listen for them, and the most
    /// seconds by which it woke late.
    pub overslept: u64,
    pub latest: f64,
}

/// The engine with a session and a draft, for one reply.
pub struct Joined<'a, G: Guesser> {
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
    whole: bool,
    /// The commands of the next steps, which the device has before their turn.
    handoff: Option<Handoff>,
}

impl<'a, G: Guesser> Joined<'a, G> {
    /// The guesser has read the rows of every token of the session that it needs.
    pub fn new(
        device: &Device, engine: &'a mut engine::Engine, session: &'a mut Session, guesser: G, sampler: Settings,
    ) -> io::Result<Self> {
        sampler.validate()?;
        Ok(Self {
            device: device.clone(), engine, session, guesser, sampler, running: None, open: false,
            rows: Default::default(), best: Vec::new(), spent: Spent::default(), record: None,
            whole: false, handoff: None,
        })
    }

    /// Commits the draft and the pass before the one before them ends. Each waits at
    /// a gate, so no cycle has a command's end or start between its steps. An error
    /// of the kind `Unsupported` tells that this machine, these settings or this
    /// guesser do not allow it. Every pass then runs all its rows, as with `whole`.
    pub fn ahead(mut self) -> io::Result<Self> {
        self.record = None;
        self.handoff = Some(Handoff::new(&self.device, self.engine, &self.guesser)?);
        self.whole = true;
        Ok(self)
    }

    /// Chooses the rows as if every pass ran all the rows of its size. That is a
    /// control for `ahead`, whose trees it repeats.
    pub fn whole(mut self) -> Self {
        self.whole = true;
        self
    }

    pub fn spent(&self) -> Spent {
        self.spent
    }

    /// The engine and the session, which hold the rows of a finished pass until the
    /// next one starts. With `ahead` the bell rings before the command of the pass has
    /// ended, and until then the host may see old bytes of all but the results. So this
    /// waits for its end.
    pub fn parts(&mut self) -> io::Result<(&engine::Engine, &Session)> {
        self.collect()?;
        Ok((self.engine, self.session))
    }

    /// The session has read every token of `text` but the last.
    fn follows(&self, text: &[u32]) -> io::Result<()> {
        let read = self.session.tokens() as usize;
        if read + 1 == text.len() {
            return Ok(());
        }
        Err(io::Error::new(io::ErrorKind::InvalidInput, format!("the session has read {read} tokens of a text of {}", text.len())))
    }

    /// Notes when the device and the host work, from the next cycle on. It adds
    /// about a dozen clock readings to a cycle, and one for each edge of a wait. It
    /// notes nothing with `ahead`, whose commands start before their work.
    pub fn record(&mut self) {
        self.record = self.handoff.is_none().then(Recorder::default);
    }

    /// The cycles since `record` that have ended.
    pub fn cycles(mut self) -> Vec<Cycle> {
        self.record.take().map_or(Vec::new(), Recorder::cycles)
    }

    fn mark(&mut self, doing: Doing) {
        if let Some(record) = &mut self.record {
            record.mark(doing, now());
        }
    }

    /// Commits the kept rows, beside what `more` adds, in one command.
    fn keep(
        &mut self, kept: &[usize], more: impl FnOnce(&mut Self, &mut Command) -> io::Result<()>,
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

/// Reads a prompt, for the draft too, and gives the best tokens to follow it. With
/// `options` all but the last token go through the prompt pass, which needs the
/// matrix units, and it fills `copies`, as `Engine::prompt_with_copies` does.
/// Without them every token is a plain step, which is slow, and gives
/// the bits that the checks of an engine with `Settings::registers` need.
pub fn read_prompt(
    device: &Device, engine: &mut engine::Engine, session: &mut Session, guesser: &mut impl Guesser, prompt: &[u32],
    options: Option<&Options>, copies: &[Copy],
) -> io::Result<Vec<Candidate>> {
    guesser.keep(session.tokens() as usize);
    let mut read = |rows: &[usize], known: usize, captures: &View| {
        let mut command = device.command()?;
        guesser.read(&mut command, known, captures, rows)?;
        command.commit().wait().map(drop)
    };
    let mut steps = prompt;
    if let (Some(options), Some((last, before @ [_, ..]))) = (options, prompt.split_last()) {
        let first = session.tokens() as usize;
        let window = engine.prompt_with_copies(session, before, options, copies)?.window;
        let end = session.tokens() as usize;
        let held = options.window.min(end);
        if let Some(window) = window {
            let positions: Vec<_> = (first.max(end - held)..end).collect();
            for part in positions.chunks(draft::MOST_ROWS) {
                let rows: Vec<_> = part.iter().map(|position| position % held).collect();
                read(&rows, part[part.len() - 1] + 1, &window)?;
            }
        }
        steps = std::slice::from_ref(last);
    }
    let mut best = Vec::new();
    // Fewer tokens than the places for captured rows.
    for part in steps.chunks(MOST_ROWS / 2) {
        let mut rows = Vec::with_capacity(part.len());
        for &token in part {
            rows.push(Session::place(session.tokens()));
            best = engine.step(session, token)?.best;
        }
        read(&rows, session.tokens() as usize, session.captures())?;
    }
    Ok(best)
}

impl<G: Guesser> Engine for Joined<'_, G> {
    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        if self.handoff.is_some() {
            return self.draft_ahead(text, kept);
        }
        if let Some(record) = &mut self.record {
            let at = now();
            record.end(kept, at);
            record.start(at);
        }
        self.guesser.follow(text, &self.best);
        let running = self.keep(kept, |own, command| {
            own.follows(text)?;
            own.guesser.encode(command, text, own.session.captures(), kept)
        })?;
        self.running = Some(running);
        self.mark(Doing::Commit);
        Ok(())
    }

    /// Without `ahead`, the engine encodes a pass when it starts.
    fn prepare(&mut self, size: usize) -> io::Result<()> {
        self.mark(Doing::Learn);
        if self.handoff.is_some() { self.prepare_ahead(size) } else { Ok(()) }
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        if self.handoff.is_some() {
            return self.guesses_ahead();
        }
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
        let stepped = match self.finish_ahead()? {
            Some(stepped) => stepped,
            None => self.engine.verify(self.session, &self.rows.0, &self.rows.1)?,
        };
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
                cycle.pass = stepped.times.iter().map(|times| (times.start, times.end)).collect();
                cycle.served.clone_from(&clock.served);
                cycle.fetch = stepped.fetch.as_secs_f64();
            }
        }
        self.best = stepped.best;
        Ok(stepped.reads as u64)
    }

    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        Ok(self.sampler.odds(&self.best[row])?.into_iter().map(|share| (share.id, share.odds)).collect())
    }

    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        if self.settle_ahead(kept)? {
            // The waiting draft has added no row, and the next prompt of the text needs them.
            return self.read_kept(kept);
        }
        if let Some(record) = &mut self.record {
            record.end(kept, now());
        }
        // The next prompt of the text needs the last rows too.
        self.keep(kept, |own, command| match kept {
            [] => Ok(()),
            _ => own.guesser.read(command, own.session.tokens() as usize, own.session.captures(), kept),
        })?.wait().map(drop)
    }

    fn whole(&self) -> bool {
        self.whole
    }

    fn abandon(&mut self) -> io::Result<()> {
        if self.handoff.is_some() { self.stop_ahead() } else { self.guesses().map(|_| ()) }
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
