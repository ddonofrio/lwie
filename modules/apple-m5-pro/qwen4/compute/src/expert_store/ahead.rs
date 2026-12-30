//! Rooms for experts that are read before a block asks for them.
//!
//! A guess never takes a slot. It waits in its room, in the order of the file,
//! until its block asks, and the block then uses it as an expert that has just
//! been read. So the account of the store and its table do not know of guesses,
//! and a wrong one costs its read and nothing else.

use super::files::{ExpertFiles, Guessed, STAGE_BYTES};
use crate::memory::EXPERT_BYTES;
use crate::qwen4::EXPERTS;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// Takes the room of an expert once its bytes are there, or none if its read
/// failed. It runs on the thread that ended the read, or on the one that asks.
/// It must not call the [`Ahead`] that it came from, and it holds back every other
/// call meanwhile. That is short, except where it converts an expert, and only
/// `Conversion::Host` does. A pass with it reads nothing ahead.
pub type Answer = Box<dyn FnOnce(Option<usize>) + Send>;

/// What the guesses did since the rooms were made.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct AheadCounters {
    /// Guesses whose read began.
    pub started: u64,
    /// Guesses without a free room.
    pub refused: u64,
    /// Guesses that a block used, and how many of them were still being read.
    pub used: u64,
    pub late: u64,
    /// Bytes of the guesses that were read to the end.
    pub bytes: u64,
}

impl std::ops::Sub for AheadCounters {
    type Output = Self;

    fn sub(self, before: Self) -> Self {
        Self {
            started: self.started - before.started,
            refused: self.refused - before.refused,
            used: self.used - before.used,
            late: self.late - before.late,
            bytes: self.bytes - before.bytes,
        }
    }
}

#[derive(Default)]
enum State {
    #[default]
    Free,
    /// With the block that waits for it, if it has been asked for.
    Reading(Option<Answer>),
    Ready,
    /// A block reads the room.
    Used,
}

#[derive(Default)]
struct Room {
    key: u32,
    state: State,
    /// Its block has passed without it, so another guess may take the room.
    passed: bool,
    /// Rises with the guesses.
    age: u64,
    read: Option<Guessed>,
}

#[derive(Default)]
struct Rooms {
    rooms: Vec<Room>,
    counters: AheadCounters,
}

impl Rooms {
    fn of(&mut self, key: u32) -> Option<&mut Room> {
        self.rooms.iter_mut().find(|room| room.key == key && !matches!(room.state, State::Free))
    }
}

/// The rooms, one after another. The caller has their memory.
pub struct Ahead {
    rooms: Arc<Mutex<Rooms>>,
    /// The read of a guess has ended.
    ended: Arc<Condvar>,
}

impl Ahead {
    pub fn new(rooms: usize) -> Self {
        let own = Rooms { rooms: (0..rooms).map(|_| Room::default()).collect(), counters: AheadCounters::default() };
        Self { rooms: Arc::new(Mutex::new(own)), ended: Arc::default() }
    }

    /// Has that many rooms from now on, all free. The counters go on.
    ///
    /// # Safety
    /// [`end`](Self::end) has been true since the last guess, and no kernel reads a room.
    pub unsafe fn resize(&mut self, rooms: usize) {
        lock(&self.rooms).rooms = (0..rooms).map(|_| Room::default()).collect();
    }

    /// Stops every read that no block has asked for, and tells whether none writes to a
    /// room any more. With `waits` it returns only then. No block waits for a guess.
    pub fn end(&self, files: &ExpertFiles, waits: bool) -> bool {
        let reads: Vec<_> = lock(&self.rooms).rooms.iter_mut().filter(|room| matches!(room.state, State::Reading(None)))
            .filter_map(|room| {
                room.passed = true;
                room.read.clone()
            }).collect();
        reads.iter().for_each(|read| files.stop(read));
        let mut all = lock(&self.rooms);
        loop {
            if !all.rooms.iter().any(|room| matches!(room.state, State::Reading(_))) {
                return true;
            }
            if !waits {
                return false;
            }
            all = self.ended.wait(all).unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    pub fn rooms(&self) -> usize {
        lock(&self.rooms).rooms.len()
    }

    pub fn counters(&self) -> AheadCounters {
        lock(&self.rooms).counters
    }

    /// Starts to read an expert, unless it is here or no room is free. `memory`
    /// is the start of the first room, and `owner` keeps it.
    ///
    /// # Safety
    /// `memory` starts on a page and has every room, and only these rooms use it.
    /// One thread makes the calls of `guess` and [`ask`](Self::ask). An `ask` in
    /// the middle of a `guess` would not find the read that it has to hurry.
    pub unsafe fn guess(&self, files: &ExpertFiles, key: u32, memory: *mut u8, owner: Box<dyn Send + Sync>) {
        let mut all = lock(&self.rooms);
        if let Some(room) = all.of(key) {
            room.passed = false;
            return;
        }
        let free = all.rooms.iter().position(|room| matches!(room.state, State::Free));
        let oldest = || {
            all.rooms.iter().enumerate().filter(|(_, room)| room.passed && matches!(room.state, State::Ready))
                .min_by_key(|(_, room)| room.age).map(|(index, _)| index)
        };
        let Some(index) = free.or_else(oldest) else {
            all.counters.refused += 1;
            return;
        };
        all.counters.started += 1;
        let age = all.counters.started;
        all.rooms[index] = Room { key, state: State::Reading(None), passed: false, age, read: None };
        drop(all);
        let (rooms, told) = (self.rooms.clone(), self.ended.clone());
        let ended = Box::new(move |result: std::io::Result<()>| {
            let mut all = lock(&rooms);
            let read = result.is_ok();
            all.counters.bytes += if read { EXPERT_BYTES } else { 0 };
            let room = &mut all.rooms[index];
            room.read = None;
            let asked = match std::mem::take(&mut room.state) {
                State::Reading(asked) => asked,
                _ => unreachable!("a room that is being read keeps its state"),
            };
            room.state = match (read, asked.is_some()) {
                (false, _) => State::Free,
                (true, false) => State::Ready,
                (true, true) => State::Used,
            };
            // Under the lock, so that nobody can take the answer back meanwhile.
            if let Some(answer) = asked {
                answer(read.then_some(index));
            }
            told.notify_all();
        });
        // SAFETY: the caller's promise. The state keeps others from the room.
        let read = unsafe { files.guess(key, memory.add(index * STAGE_BYTES), owner, ended) };
        let mut all = lock(&self.rooms);
        let room = &mut all.rooms[index];
        match read {
            None => room.state = State::Free,
            Some(read) if matches!(room.state, State::Reading(_)) => room.read = Some(read),
            Some(_) => {}
        }
    }

    /// Whether a room has the expert or will have it.
    pub fn has(&self, key: u32) -> bool {
        lock(&self.rooms).of(key).is_some()
    }

    /// Gives the room of an expert to `answer`, at once or when its read ends,
    /// which becomes a needed one. Returns the answer if no room has the expert.
    /// The room stays as it is until [`leave`](Self::leave).
    pub fn ask(&self, files: &ExpertFiles, key: u32, answer: Answer) -> Result<(), Answer> {
        let mut all = lock(&self.rooms);
        let Some(index) = all.rooms.iter().position(|room| room.key == key && !matches!(room.state, State::Free)) else {
            return Err(answer);
        };
        let room = &mut all.rooms[index];
        match room.state {
            State::Ready => {
                room.state = State::Used;
                answer(Some(index));
                all.counters.used += 1;
            }
            State::Reading(ref mut asked) => {
                assert!(asked.is_none(), "one block asks for an expert");
                *asked = Some(answer);
                let read = room.read.clone();
                all.counters.used += 1;
                all.counters.late += 1;
                drop(all);
                if let Some(read) = read {
                    files.need(&read);
                }
            }
            State::Free | State::Used => unreachable!("a block leaves its rooms before the next one asks"),
        }
        Ok(())
    }

    /// The block that asked for an expert does not read its room any more, also
    /// if the expert never came. No answer runs after this.
    pub fn leave(&self, key: u32) {
        if let Some(room) = lock(&self.rooms).of(key) {
            room.passed = true;
            match &mut room.state {
                State::Used => room.state = State::Free,
                State::Reading(asked) => *asked = None,
                State::Free | State::Ready => {}
            }
        }
    }

    /// A block has asked for its experts. The other guesses for it were wrong:
    /// those that are still being read stop, and the rooms of the others are free
    /// for later guesses. Until one takes it, a room can still serve its expert.
    pub fn pass(&self, files: &ExpertFiles, block: usize) {
        let reads: Vec<_> = lock(&self.rooms).rooms.iter_mut().filter(|room| room.key as usize / EXPERTS as usize == block)
            .filter_map(|room| match room.state {
                State::Reading(None) => {
                    room.passed = true;
                    room.read.clone()
                }
                State::Ready => {
                    room.passed = true;
                    None
                }
                _ => None,
            }).collect();
        reads.iter().for_each(|read| files.stop(read));
    }
}

fn lock(rooms: &Mutex<Rooms>) -> MutexGuard<'_, Rooms> {
    rooms.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
