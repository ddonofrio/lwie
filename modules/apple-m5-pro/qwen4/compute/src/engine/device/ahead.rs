//! A pass that the device has before its tokens are known.
//!
//! The first dispatch waits at a gate for the tree, and another one before the
//! n-gram block for the packed rows. So the pass starts when the host opens the
//! gate, and its results reach the host through a bell. The number of rows is fixed
//! as the pass is encoded. Rows that the tree leaves empty repeat its first one,
//! which asks for no other expert.

use super::super::pass::{invalid, Tree};
use super::{Form, Encoder, Engine, Kernels, Plan, Session, Stepped, FLOAT};
use crate::attention::choice::chooses;
use crate::attention::{self, KEPT_WORDS, TABLE_WORDS};
use crate::dense_product::MOST_ROWS;
use crate::expert_step::{Chain, Committed, Finished, Mechanism, Pass};
use crate::expert_store::KeepAwake;
use crate::handoff::{self, Bell, Gate, POLLS};
use crate::metal::{Buffer, Command, Running, View};
use crate::ngram::store::TOKEN_BYTES;
use crate::output::{Candidate, Selection};
use crate::recurrent;
use std::io;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Bytes of each table, on lines of its own.
pub(super) const TABLE: usize = 256;
/// The tables of the attention blocks, and then the recurrent step.
const TABLES: usize = attention::BLOCKS + 1;
const _: () = assert!(TABLE_WORDS * FLOAT <= TABLE && size_of::<recurrent::Step>() <= TABLE);

/// What passes encoded ahead need beside the engine. It serves one pass at a time.
pub struct Ahead {
    pub kernels: Rc<handoff::Kernels>,
    /// Opens with the tree. The other gate opens with the n-gram rows.
    tree: Gate,
    rows: Gate,
    bell: Bell,
    tables: Buffer,
    /// Commands that have done their work and may not have ended.
    left: Vec<Running>,
    /// Seconds that ended commands ran, until `taken`.
    ran: f64,
}

/// The gate before the n-gram rows.
pub(super) struct RowsGate<'a> {
    kernels: &'a handoff::Kernels,
    gate: &'a mut Gate,
    /// Such a gate gives no words, but its kernel needs a place for them.
    place: View,
}

impl RowsGate<'_> {
    pub(super) fn encode(self, command: &mut Command) {
        self.gate.encode(command, self.kernels, &[], [(&self.place, 0), (&self.place, 0)]);
    }
}

/// A pass whose tokens are not known. The device does not have it before `commit`.
pub struct Encoded {
    chain: Chain,
    rows: usize,
    parts: u32,
    ring: u32,
}

/// The same, once the device has it. It gives up if it waits too long for its
/// tokens, so the caller has to come back with them or with `Engine::drop_ahead`.
pub struct Waiting {
    chain: Committed,
    rows: usize,
    /// Of the attention, fixed with the kernels.
    parts: u32,
    ring: u32,
}

impl Waiting {
    pub fn rows(&self) -> usize {
        self.rows
    }
}

impl Encoded {
    pub fn commit(self) -> Waiting {
        Waiting { chain: self.chain.commit(), rows: self.rows, parts: self.parts, ring: self.ring }
    }
}

/// What the caller can encode while a pass runs.
pub struct Beside<'a> {
    kernels: &'a Kernels,
    session: &'a Session,
}

impl Beside<'_> {
    /// Adds the commit of the running pass, whose kept rows come later. `later` has
    /// the words of `Engine::keep_words` when the command comes to it.
    pub fn keep_later(&self, command: &mut Command, later: &View) {
        self.kernels.exact.attention.keep_later(command, &self.session.cache, self.session.tokens, later);
    }

    /// The words that keep nothing.
    pub fn no_kept_words(&self) -> [u32; KEPT_WORDS] {
        attention::kept_words(&attention::Rows::chain(self.session.tokens, 1), None)
    }

    pub fn captures(&self) -> &View {
        &self.session.captures
    }
}

impl Ahead {
    fn words() -> usize {
        TABLES * TABLE / 4
    }

    /// The tables of a tree. The step says what the pass does with the state.
    fn tables(tree: &Tree, step: &recurrent::Step, parts: u32) -> Vec<u32> {
        let mut words = vec![0; Self::words() + MOST_ROWS];
        for (block, table) in words.chunks_mut(TABLE / 4).take(attention::BLOCKS).enumerate() {
            let own = attention::table(block, &tree.attended);
            table[..own.len()].copy_from_slice(&own);
            table[own.len()] = parts;
        }
        let step = step.bytes().as_chunks::<4>().0.iter().map(|&bytes| u32::from_ne_bytes(bytes));
        words[attention::BLOCKS * TABLE / 4..].iter_mut().zip(step).for_each(|(word, own)| *word = own);
        words[Self::words()..][..tree.tokens.len()].copy_from_slice(&tree.tokens);
        words
    }

    /// Looks of a gate before it gives up. For tests.
    pub fn set_patience(&mut self, tree: u32, rows: u32) {
        (self.tree.polls, self.rows.polls) = (tree, rows);
    }

    /// Keeps a command that has done its work until it has ended.
    pub fn leave(&mut self, running: Running) {
        self.left.push(running);
    }

    /// Waits for the commands that have done their work, a few microseconds.
    pub fn collect(&mut self) -> io::Result<()> {
        let times: Vec<_> = self.left.drain(..).map(Running::wait).collect();
        for times in times {
            let times = times?;
            self.ran += times.end - times.start;
        }
        Ok(())
    }

    /// The seconds that the ended commands ran, each once. The wait at a gate is a
    /// part of them.
    pub fn taken(&mut self) -> f64 {
        std::mem::take(&mut self.ran)
    }
}

impl Engine {
    /// What passes encoded ahead need. An error of the kind `Unsupported` tells that
    /// this machine or these settings do not run them.
    pub fn ahead(&self) -> io::Result<Ahead> {
        if self.experts.mechanism() != Mechanism::Spin || self.form.host_step || self.form.apart {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "Only a pass whose kernels wait for the host is encoded ahead"));
        }
        let device = &self.device;
        Ok(Ahead {
            kernels: handoff::Kernels::new(device)?.into(),
            tree: Gate::new(device, Ahead::words() + MOST_ROWS)?,
            rows: Gate::new(device, 0)?,
            bell: Bell::new(device, Selection::bytes(self.settings.keep, MOST_ROWS) / 4)?,
            tables: device.buffer(TABLES * TABLE)?,
            left: Vec::new(),
            ran: 0.0,
        })
    }

    /// Encodes the next pass of the session, for `rows` rows. None if the context
    /// has no room for that many in a chain. The caller may drop the result, which
    /// leaves no trace.
    ///
    /// # Safety
    /// Every earlier pass of the engine has given its results, and `ahead` is of
    /// this engine.
    pub unsafe fn encode_ahead(&mut self, session: &mut Session, ahead: &mut Ahead, rows: usize) -> io::Result<Option<Encoded>> {
        // A chain has the longest path of all trees, so there is room for any.
        let parents: Vec<_> = (0..rows).map(|row: usize| row.checked_sub(1)).collect();
        let tree = match self.tree(session, &vec![0; rows], &parents) {
            Err(error) if error.kind() == io::ErrorKind::Unsupported => return Ok(None),
            tree => tree?,
        };
        // The kernels that choose blocks take their tree with the command.
        if chooses(&tree.attended) {
            return Ok(None);
        }
        ahead.collect()?;
        self.make_room(session, u64::from(session.tokens) + rows as u64)?;
        let Self { form, settings, kernels, experts, store, device, .. } = self;
        session.cache.prepare(device, &tree.attended)?;
        // If the host comes too late, the pass runs with these words. They are right
        // for the text: the state gets the kept rows that waited, as with any tree,
        // and the rest stays in places that a later pass writes over.
        let step = session.tape.clone().pass_within(&tree.parents, rows);
        let parts = kernels.exact.attention.parts(&tree.attended);
        let closed = Ahead::tables(&tree, &step, parts);
        let arrived = AtomicBool::new(false);
        // SAFETY: the chain before has ended.
        let mut chain = unsafe { experts.begin(Pass { rows, session: 0, token: session.tokens as usize }, Mechanism::Spin)? };
        let Ahead { kernels: handoff, tree: gate, rows: second, bell, tables, .. } = ahead;
        let words = Ahead::words();
        gate.encode(chain.command(), handoff, &closed, [(&tables.whole(), words), (&kernels.work.tokens, MOST_ROWS)]);
        chain.command().barrier();
        let tables = tables.whole();
        let second = RowsGate { kernels: handoff, gate: second, place: tables.clone() };
        // The counts belong to one pass at a time.
        let form = Form { early: false, blocks: 0, early_route: false, ..*form };
        let plan = Plan { form, settings, session, step: &step, attended: &tree.attended, rows, keeps: false, arrived: &arrived, later: Some(&tables) };
        let mut encoder = Encoder { chain: &mut chain, device, parts: Vec::new(), apart: false, replay: None };
        kernels.encode_with(&mut encoder, experts, store, &plan, Some(second))?;
        chain.command().barrier();
        let best = kernels.work.best.part(0, Selection::bytes(settings.keep, rows))?;
        let ring = bell.encode(chain.command(), handoff, &[best])?;
        Ok(Some(Encoded { chain, rows, parts, ring }))
    }

    /// The tree of a pass of `count` rows. Those that `tokens` leaves empty repeat
    /// the first one.
    fn filled(&self, session: &Session, count: usize, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<Tree> {
        let asked = tokens.len();
        if asked == 0 || asked > count || parents.len() != asked {
            return Err(invalid(format!("{asked} rows do not fit in a pass that was encoded for {count}")));
        }
        let (mut tokens, mut parents) = (tokens.to_vec(), parents.to_vec());
        tokens.resize(count, tokens[0]);
        parents.resize(count, None);
        self.tree(session, &tokens, &parents)
    }

    /// Gives a waiting pass its tokens, as `verify` takes them, and waits for its
    /// results. `beside` runs once the pass has started. None if the pass is lost,
    /// because the host or an expert came too late: then it has left no trace, and
    /// `verify` can run the same rows. No command of the pass runs after that.
    ///
    /// # Safety
    /// Every command that writes what the session holds is committed before the pass.
    pub unsafe fn verify_ahead(
        &mut self, session: &mut Session, ahead: &mut Ahead, pass: Waiting, tokens: &[u32], parents: &[Option<usize>],
        beside: impl FnOnce(Beside<'_>) -> io::Result<()>,
    ) -> io::Result<Option<Stepped<Vec<Vec<Candidate>>>>> {
        // SAFETY: the caller's promise.
        unsafe { self.run_ahead(session, ahead, pass, tokens, parents, true, beside) }
    }

    /// Without `wanted`, the pass gets no expert, so that it ends soon and the store
    /// stays as it is. It is then always lost.
    ///
    /// # Safety
    /// As for `verify_ahead`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_ahead(
        &mut self, session: &mut Session, ahead: &mut Ahead, pass: Waiting, tokens: &[u32], parents: &[Option<usize>],
        wanted: bool, beside: impl FnOnce(Beside<'_>) -> io::Result<()>,
    ) -> io::Result<Option<Stepped<Vec<Vec<Candidate>>>>> {
        let start = Instant::now();
        let asked = tokens.len();
        let tree = match self.filled(session, pass.rows, tokens, parents) {
            Ok(tree) => tree,
            Err(error) => {
                // The device waits also for a wrong call.
                // SAFETY: the caller's promise.
                unsafe { self.drop_ahead(session, ahead, pass)? };
                return Err(error);
            }
        };
        let Waiting { chain, rows: count, parts, ring } = pass;
        self.head_rounded = self.rounds_head(count);
        let _held = self.awake.as_ref().map(KeepAwake::hold);

        session.broken = true;
        let Self { settings, experts, store, rows, kernels, .. } = self;
        // SAFETY: the pass before has ended, and this one waits.
        unsafe { session.ngram.place(&tree.parents) };
        let step = session.tape.pass_within(&tree.parents, count);
        let packed = session.ngram.packed.part(0, count * TOKEN_BYTES)?;
        let (gate, second, bell) = (&ahead.tree, &ahead.rows, &ahead.bell);
        gate.open(&Ahead::tables(&tree, &step, parts));
        let encode = start.elapsed();
        let (fetched, beside, finished) = std::thread::scope(|scope| {
            let fetching = scope.spawn(|| {
                let start = Instant::now();
                // SAFETY: the kernels that read the rows wait for the second gate.
                let fetched = rows.fetch(&tree.windows, unsafe { packed.bytes_mut() });
                // Also after an error, or the pass would wait for nothing.
                second.open(&[]);
                fetched.map(|fetched| (start.elapsed(), fetched.read))
            });
            let beside = beside(Beside { kernels, session });
            // The kernels after a gate that gave up route rows that nobody asked for.
            let lost = || !wanted || gate.answered() == Some(false) || second.answered() == Some(false);
            // SAFETY: the chain is of this pass, and only it uses the store.
            let finished = unsafe { experts.finish_when(chain, store, lost, |running| bell.hear(ring, running, None)) };
            (fetching.join().expect("the fetch does not panic"), beside, finished)
        });
        let (Finished { reads, waits, stalled, .. }, left) = finished?;
        // The gates have answered, because the pass has gone on.
        let lost = !wanted || stalled || gate.answered() != Some(true) || second.answered() != Some(true);
        ahead.left.extend(left);
        let (fetch, groups) = fetched?;
        beside?;
        session.broken = false;
        if lost {
            ahead.collect()?;
            session.advance(&tree, &[]);
            return Ok(None);
        }
        let results = ahead.bell.results(0, Selection::bytes(settings.keep, count) / 4)?;
        // SAFETY: the bell has rung for these results.
        let best = (0..asked).map(|row| unsafe { Selection::read(&results, settings.keep, row) }).collect();
        session.open = Some(tree);
        Ok(Some(Stepped {
            best, total: start.elapsed(), encode, fetch, groups, times: Vec::new(), parts: Vec::new(), reads, waits, repeated: false, clock: None,
        }))
    }

    /// Runs a pass that was lost, again with `rows` rows, once the commands beside it
    /// have ended. It has the bits of the lost one. Its gates open right after the
    /// commit. If it is lost too, an ordinary pass of as many rows takes its place.
    pub(crate) fn verify_again(
        &mut self, session: &mut Session, ahead: &mut Ahead, rows: usize, tokens: &[u32], parents: &[Option<usize>],
    ) -> io::Result<Stepped<Vec<Vec<Candidate>>>> {
        let polls = (ahead.tree.polls, ahead.rows.polls);
        ahead.set_patience(POLLS, POLLS);
        // SAFETY: the lost pass has ended.
        let made = unsafe { self.encode_ahead(session, ahead, rows) };
        ahead.set_patience(polls.0, polls.1);
        if let Some(pass) = made? {
            // SAFETY: as above, and no other command uses the session.
            let stepped = unsafe { self.verify_ahead(session, ahead, pass.commit(), tokens, parents, |_| Ok(()))? };
            if let Some(stepped) = stepped {
                return Ok(stepped);
            }
        }
        let tree = self.filled(session, rows, tokens, parents)?;
        let mut stepped = self.verify(session, &tree.tokens, &tree.parents)?;
        stepped.best.truncate(tokens.len());
        Ok(stepped)
    }

    /// Refuses the session from now on. Its host's side has rows that the device may
    /// not have.
    pub(crate) fn give_up(&self, session: &mut Session) {
        session.broken = true;
    }

    /// Ends a waiting pass that nobody needs. It leaves no trace. It runs, but
    /// computes no more once it misses an expert.
    ///
    /// # Safety
    /// As for `verify_ahead`.
    pub unsafe fn drop_ahead(&mut self, session: &mut Session, ahead: &mut Ahead, pass: Waiting) -> io::Result<()> {
        // SAFETY: the caller's promise.
        unsafe { self.run_ahead(session, ahead, pass, &[0], &[None], false, |_| Ok(())) }.map(|_| ())
    }

    /// Adds tokens of the last pass to the text on the host's side, as `keep` does,
    /// and gives the words with which `Beside::keep_later` does the device's part.
    ///
    /// # Safety
    /// As for `keep`: the command with these words comes before the next pass.
    pub unsafe fn keep_words(&self, session: &mut Session, kept: &[usize]) -> io::Result<[u32; KEPT_WORDS]> {
        let tree = session.open.as_ref().ok_or_else(|| invalid("No pass waits for its kept rows".into()))?;
        let words = attention::kept_words(&tree.attended, tree.end(kept)?);
        let tree = session.open.take().expect("it was there");
        session.advance(&tree, kept);
        Ok(words)
    }

    /// As `Beside::keep_later`, outside a pass.
    pub fn beside<'a>(&'a self, session: &'a Session) -> Beside<'a> {
        Beside { kernels: &self.kernels, session }
    }

}
