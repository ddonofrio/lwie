//! Cells between the host and a running command, so that a command can be
//! committed before the host knows what it needs.
//!
//! The first dispatch of such a command is a [`Gate`]. It waits until the host has
//! written the rest and opens it. The last dispatch is a [`Bell`], which the host
//! hears while the device goes on. So neither side waits for the end of a command
//! or for the start of the next one. `../../speculation.md` shows the cycle.
//!
//! A gate waits a bounded time. One that nobody opened answers so, and gives the
//! kernels after it the words that its encoder chose for this case.

use crate::metal::{Buffer, Command, Device, Pipeline, Running, View};
use std::cell::Cell;
use std::io;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub const SOURCE: &str = include_str!("handoff.metal");

const THREADS: usize = 128;
/// How often a gate looks before it gives up, about a quarter of a second, as the
/// expert step does.
pub const POLLS: u32 = 1 << 20;
/// Bytes of a cell, on lines of its own.
const LINE: usize = 256;
/// The host sleeps until this long before the bell is due, and polls from then on.
const EARLY: Duration = Duration::from_micros(400);

#[derive(Debug)]
pub struct Kernels {
    gate: Pipeline,
    copy: Pipeline,
    ring: Pipeline,
}

impl Kernels {
    /// An error of the kind `Unsupported` says what this machine does not do.
    pub fn new(device: &Device) -> io::Result<Self> {
        let library = device.library(&format!("#pragma METAL internals : enable\n{SOURCE}"), &[])?;
        let kernels = Self {
            gate: library.pipeline("lwie_handoff_gate", THREADS)?,
            copy: library.pipeline("lwie_handoff_copy", THREADS)?,
            ring: library.pipeline("lwie_handoff_ring", 32)?,
        };
        probe(device, &kernels, &library.pipeline("lwie_handoff_probe", THREADS)?)?;
        Ok(kernels)
    }
}

/// The start of a command that waits for the host.
#[derive(Debug)]
pub struct Gate {
    memory: Buffer,
    /// Words of the mail, once for each case.
    room: usize,
    ticket: u32,
    pub polls: u32,
}

/// Where the words of a gate go. Kernels after the gate read them there.
pub type Targets<'a> = [(&'a View, usize); 2];

impl Gate {
    /// For targets of up to `room` words together.
    pub fn new(device: &Device, room: usize) -> io::Result<Self> {
        Ok(Self { memory: device.buffer(2 * LINE + 2 * room.max(1) * 4)?, room, ticket: 0, polls: POLLS })
    }

    fn cell(&self) -> View {
        self.memory.view(0, 4).expect("the memory starts with the cell")
    }

    fn answer(&self) -> View {
        self.memory.view(LINE, 4).expect("the answer follows the cell")
    }

    fn mail(&self) -> View {
        self.memory.view(2 * LINE, 2 * self.room.max(1) * 4).expect("the mail follows the answer")
    }

    /// Adds the wait. The caller puts a barrier after it. `closed` is what the
    /// targets get if nobody opens the gate in time. The gate waited for before
    /// has to have answered.
    pub fn encode(&mut self, command: &mut Command, kernels: &Kernels, closed: &[u32], targets: Targets<'_>) {
        let words = targets.map(|(view, words)| {
            assert!(words * 4 <= view.length(), "A target has no room for {words} words");
            words
        });
        assert!(words[0] + words[1] == closed.len() && closed.len() <= self.room, "A gate needs a word for each place");
        // Zero is what a new cell holds, and the answer has a bit beside the ticket.
        self.ticket = self.ticket % (u32::MAX >> 1) + 1;
        self.post(0, closed);
        command.dispatch(
            &kernels.gate, &[&self.cell(), &self.mail(), &self.answer(), targets[0].0, targets[1].0],
            &[self.ticket, self.polls, words[0] as u32, words[1] as u32], 1,
        );
    }

    fn post(&self, first: usize, words: &[u32]) {
        let mail = self.mail();
        for (place, &word) in mail.words()[first..][..words.len()].iter().zip(words) {
            place.store(word, Ordering::Relaxed);
        }
    }

    /// Lets the command go on with `words`, as many as `encode` had. Whatever else
    /// its kernels read has to be there.
    pub fn open(&self, words: &[u32]) {
        self.post(words.len(), words);
        self.cell().words()[0].store(self.ticket, Ordering::Release);
    }

    /// Whether the last wait ended because the gate was open, once it has ended.
    pub fn answered(&self) -> Option<bool> {
        let answer = self.answer().words()[0].load(Ordering::Acquire);
        (answer >> 1 == self.ticket).then_some(answer & 1 == 1)
    }

    /// Waits for `answered`. A command that failed has not passed.
    pub fn passed(&self, running: &Running) -> bool {
        poll(running, || self.answered()).unwrap_or(false)
    }
}

/// The end of a command's work, and its results for the host.
#[derive(Debug)]
pub struct Bell {
    memory: Buffer,
    ticket: u32,
    /// Times that it had rung when `hear` woke, and how late the latest waking was.
    pub overslept: Cell<u64>,
    pub latest: Cell<Duration>,
}

impl Bell {
    /// For results of up to `words` words.
    pub fn new(device: &Device, words: usize) -> io::Result<Self> {
        Ok(Self { memory: device.buffer(LINE + words.max(1) * 4)?, ticket: 0, overslept: Cell::default(), latest: Cell::default() })
    }

    fn cell(&self) -> View {
        self.memory.view(0, 4).expect("the memory starts with the cell")
    }

    /// Adds the copies of `sources` and the ring after a barrier, and gives the
    /// ticket of the ring. The results stay until the next command with this bell
    /// passes its gate.
    pub fn encode(&mut self, command: &mut Command, kernels: &Kernels, sources: &[View]) -> io::Result<u32> {
        let mut start = 0;
        for source in sources {
            let words = source.length() / 4;
            command.dispatch(&kernels.copy, &[source, &self.results(start, words)?], &[words as u32], words.div_ceil(THREADS));
            start += words;
        }
        command.barrier();
        self.ticket = self.ticket.wrapping_add(1).max(1);
        command.dispatch(&kernels.ring, &[&self.cell()], &[self.ticket], 1);
        Ok(self.ticket)
    }

    /// Results by their place among those of all sources.
    pub fn results(&self, first: usize, words: usize) -> io::Result<View> {
        self.memory.view(LINE + first * 4, words * 4)
    }

    pub fn rang(&self, ticket: u32) -> bool {
        self.cell().words()[0].load(Ordering::Acquire) == ticket
    }

    /// Waits for the ring. False if the command ended without it, which is an
    /// error of the device. The thread sleeps while the ring is not `due` soon.
    pub fn hear(&self, ticket: u32, running: &Running, due: Option<Instant>) -> bool {
        if let Some(left) = due.and_then(|due| due.checked_duration_since(Instant::now() + EARLY)) {
            let start = Instant::now();
            std::thread::sleep(left);
            self.latest.set(self.latest.get().max(start.elapsed().saturating_sub(left)));
            self.overslept.set(self.overslept.get() + u64::from(self.rang(ticket)));
        }
        poll(running, || self.rang(ticket).then_some(())).is_some()
    }
}

/// Looks until `read` finds something, or the command has ended without it.
pub fn poll<T>(running: &Running, mut read: impl FnMut() -> Option<T>) -> Option<T> {
    loop {
        for _ in 0..256 {
            if let Some(found) = read() {
                return Some(found);
            }
            std::hint::spin_loop();
        }
        if running.ended() {
            return read();
        }
    }
}

/// When something that repeats will be done, from how long it took before.
#[derive(Debug, Clone, Copy, Default)]
pub struct Usual(Option<f64>);

impl Usual {
    /// None until one has been seen.
    pub fn due(&self, start: Instant) -> Option<Instant> {
        self.0.map(|seconds| start + Duration::from_secs_f64(seconds))
    }

    /// Follows a shorter one at once, and a longer one slowly.
    pub fn learn(&mut self, took: Duration) {
        let took = took.as_secs_f64();
        self.0 = Some(self.0.map_or(took, |before| took.min(before + 0.1 * (took - before))));
    }
}

/// Words that the check changes under a waiting command, 64 KiB.
const ROOM: usize = 1 << 14;

/// Three things that Metal does not promise: the host hears a bell while the
/// command goes on, a gate sees what the host does, and the kernels after the gate
/// find what the host wrote into memory that a command before had read.
fn probe(device: &Device, kernels: &Kernels, copy: &Pipeline) -> io::Result<()> {
    let fail = |message: &str| Err(io::Error::new(io::ErrorKind::Unsupported, message.to_owned()));
    let (room, found) = (device.buffer(ROOM * 4)?.whole(), device.buffer(ROOM * 4)?.whole());
    let (mut gate, mut called, mut done) = (Gate::new(device, 1)?, Bell::new(device, 1)?, Bell::new(device, 1)?);
    let words = |round: u32| (0..ROOM as u32).map(|at| at.rotate_left(16) ^ round).collect::<Vec<_>>();
    let groups = ROOM / THREADS;

    // SAFETY: no command uses the new memory yet.
    unsafe { room.write(0, &words(1)) };
    let mut command = device.command()?;
    command.dispatch::<u32>(copy, &[&room, &found], &[], groups);
    command.commit().wait()?;

    let mut command = device.command()?;
    let ticket = called.encode(&mut command, kernels, &[])?;
    command.barrier();
    let taken = device.buffer(4)?.whole();
    gate.encode(&mut command, kernels, &[7], [(&taken, 1), (&taken, 0)]);
    command.barrier();
    command.dispatch::<u32>(copy, &[&room, &found], &[], groups);
    command.barrier();
    let last = done.encode(&mut command, kernels, &[])?;
    let running = command.commit();
    let mut heard = called.hear(ticket, &running, None) && !running.ended();
    // SAFETY: the kernels that read the room wait for the gate.
    unsafe { room.write(0, &words(2)) };
    gate.open(&[9]);
    heard &= done.hear(last, &running, None);
    let passed = gate.passed(&running);
    running.wait()?;
    if !heard {
        return fail("the host does not hear a command that still runs");
    }
    if !passed {
        return fail("a waiting command does not see what the host writes");
    }
    // SAFETY: the command has ended.
    let (taken, found) = unsafe { (taken.read::<u32>(0, 1), found.read::<u32>(0, ROOM)) };
    if taken != [9] || found != words(2) {
        return fail("the kernels after a wait find old bytes");
    }
    Ok(())
}
