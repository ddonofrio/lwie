//! The store in device memory.
//!
//! A pass changes the slots and the table only at a load that misses an expert,
//! and the device then waits for that load. So a kernel that reads the table for
//! a later block sees every earlier change.

use super::{Admission, Ahead, AheadCounters, Answer, Arrived, Counters, ExpertFiles, Gate, KeepAwake, Place, Placed, Reading, Release, Replacement, ReplyUses, Residency, ABSENT, CHUNK, PAGE, STAGE_BYTES};
use crate::memory::{EXPERT_BYTES, FEWEST_SLOTS};
use crate::metal::{Buffer, Command, Device, Pipeline, Running, View};
use crate::routing::store::{Load, Use};
use crate::routing::KEYS;
use std::cell::Cell;
use std::io;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Experts that [`Slots::serve`] reads at once. A load with more takes turns.
pub const STAGED: usize = 8;
/// Slots that `take_back_for_guesses` keeps, one chunk.
pub const GUESS_SLOTS: usize = CHUNK;
/// Rooms for guesses in those slots, after the `STAGED` ones of needed reads.
pub const GUESS_ROOMS: usize = CHUNK_BYTES / STAGE_BYTES - STAGED;
/// Experts of each of the two rooms of the first fill.
const FILL_STAGED: usize = 32;
const SLOT: usize = EXPERT_BYTES as usize;
const CHUNK_BYTES: usize = CHUNK * SLOT;
/// Gate and up each have this in a slot, and down comes after both.
const GATE_BYTES: usize = 557_056;

/// The functions that a kernel needs to find an expert.
pub const SLOTS_SOURCE: &str = include_str!("slots.metal");
const CONVERT_SOURCE: &str = include_str!("../expert_pass.metal");
const CONVERT_THREADS: usize = 128;
/// Groups that convert one matrix of one expert, 32 rows each.
const GATE_GROUPS: usize = 16;
const DOWN_GROUPS: usize = 64;

/// Turns experts from the order of the file into `tiles` with the kernels of
/// the expert pass. They address a store and a source by expert number. Here
/// both are views of one expert, whose number is zero.
struct Convert {
    gate_up: Pipeline,
    down: Pipeline,
    zero: Buffer,
}

impl Convert {
    fn new(device: &Device) -> io::Result<Self> {
        let library = device.library(CONVERT_SOURCE, &[])?;
        Ok(Self {
            gate_up: library.pipeline("lwie_expert_convert_gate_up", CONVERT_THREADS)?,
            down: library.pipeline("lwie_expert_convert_down", CONVERT_THREADS)?,
            zero: device.buffer_of(&[0_u32])?,
        })
    }

    /// `place` says where the three matrices start in `room`.
    fn encode(&self, command: &mut Command, room: &View, place: Place, slot: &View) -> io::Result<()> {
        let zero = self.zero.whole();
        let from = |view: &View, start: usize| view.part(start, view.length() - start);
        // The first 16 groups of an expert convert its gate. Up has the same
        // shape, so they convert it too, from its own start.
        for (matrix, start) in [(0, 0), (1, GATE_BYTES)] {
            let views = [&from(slot, start)?, &zero, &from(room, place[matrix])?, &zero];
            command.dispatch::<u32>(&self.gate_up, &views, &[], GATE_GROUPS);
        }
        // This kernel looks for down after gate and up.
        let views = [slot, &zero, &from(room, place[2] - 2 * GATE_BYTES)?, &zero];
        command.dispatch::<u32>(&self.down, &views, &[], DOWN_GROUPS);
        Ok(())
    }
}

/// The time that a load took. What `total` has beside the other two is the
/// choice of slots, the table, and the way to the device and back.
#[derive(Debug, Default, Clone)]
pub struct Served {
    pub total: Duration,
    /// Until the last byte of each turn was in memory.
    pub read: Duration,
    /// On the device.
    pub convert: Duration,
    /// For each expert read, from the start of its turn to its last byte.
    pub each: Vec<Duration>,
}

#[derive(Debug, Clone, Copy)]
pub struct Filled {
    pub experts: usize,
    pub total: Duration,
    /// On the device, beside the reads of the next experts.
    pub convert: Duration,
}

/// The routed experts in device memory, in the `tiles` layout.
pub struct Slots {
    residency: Residency,
    chunks: Vec<View>,
    /// The first chunks, in one buffer, which `lend` can give away.
    front: Option<View>,
    /// The device address of each chunk that the largest store has, zero for one
    /// that is not there.
    addresses: Buffer,
    /// For each key, its slot or `ABSENT`.
    table: Buffer,
    /// `STAGED` rooms of needed reads, and then those of `ahead`, if there are any.
    staging: View,
    /// The staging memory without rooms for guesses.
    own_staging: Buffer,
    ahead: Ahead,
    /// The slots of the store whose memory `staging` is, or none.
    guess_slots: Range<usize>,
    convert: Convert,
    /// Experts that `encode_staged` got and `publish` has not named yet.
    unpublished: Cell<usize>,
    files: Arc<ExpertFiles>,
    device: Device,
}

/// Memory for a larger store.
pub struct Growth {
    device: Device,
    old: usize,
    slots: usize,
    lengths: Vec<usize>,
    /// With their device addresses.
    chunks: Vec<(u64, Buffer)>,
}

impl Growth {
    /// The slots that the store has with it.
    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn allocate(mut self) -> io::Result<Self> {
        for &length in &self.lengths {
            let chunk = self.device.buffer(length)?;
            self.chunks.push((chunk.whole().address()?, chunk));
        }
        Ok(self)
    }
}

impl Slots {
    /// An empty store of `slots` slots. `policy` holds nothing and has as many.
    pub fn new(device: &Device, files: ExpertFiles, slots: usize, policy: Box<dyn Replacement>) -> io::Result<Self> {
        Self::with_front(device, files, slots, policy, 0)
    }

    /// As `new`, with the first `front` chunks in one buffer. `lend` gives these away, and
    /// the store never gets smaller than they are.
    pub fn with_front(device: &Device, files: ExpertFiles, slots: usize, policy: Box<dyn Replacement>, front: usize) -> io::Result<Self> {
        if !(FEWEST_SLOTS as usize..=KEYS).contains(&slots) {
            return Err(invalid(format!("An expert store takes {FEWEST_SLOTS} to {KEYS} slots, not {slots}")));
        }
        if front * CHUNK > slots {
            return Err(invalid(format!("{front} chunks in one buffer are more than {slots} slots")));
        }
        let first = if front == 0 { None } else { Some(device.buffer(front * CHUNK_BYTES)?.whole()) };
        let mut chunks = (0..front).map(|chunk| first.as_ref().expect("there is one").part(chunk * CHUNK_BYTES, CHUNK_BYTES))
            .collect::<io::Result<Vec<_>>>()?;
        for start in (front * CHUNK..slots).step_by(CHUNK) {
            chunks.push(device.buffer(CHUNK.min(slots - start) * SLOT)?.whole());
        }
        let mut addresses = [0_u64; KEYS / CHUNK];
        for (address, chunk) in addresses.iter_mut().zip(&chunks) {
            *address = chunk.address()?;
        }
        let own_staging = device.buffer(STAGED * STAGE_BYTES)?;
        Ok(Self {
            residency: Residency::new(slots, policy),
            addresses: device.buffer_of(&addresses)?,
            table: device.buffer_of(&vec![ABSENT; KEYS])?,
            staging: own_staging.whole(),
            own_staging,
            ahead: Ahead::new(0),
            guess_slots: 0..0,
            convert: Convert::new(device)?,
            unpublished: Cell::new(0),
            files: Arc::new(files),
            front: first,
            chunks, device: device.clone(),
        })
    }

    /// The slot number of each expert as u32, 40 rows of 256. `ABSENT` marks one
    /// that is not in the store.
    pub fn table(&self) -> View {
        self.table.whole()
    }

    /// The device address of each chunk as u64. [`SLOTS_SOURCE`] reads it. The
    /// buffer stays the same when the store changes its size.
    pub fn chunks(&self) -> View {
        self.addresses.whole()
    }

    pub fn slots(&self) -> usize {
        self.residency.slots()
    }

    pub fn counters(&self) -> Counters {
        self.residency.counters()
    }

    /// See [`ExpertFiles::keep_awake`].
    pub fn keep_awake(&self, every: Duration) -> io::Result<KeepAwake> {
        self.files.keep_awake(every)
    }

    /// See [`Residency::take_uses`].
    pub fn take_uses(&mut self) -> ReplyUses {
        self.residency.take_uses()
    }

    /// The reader of the experts, for one that keeps them outside the store.
    pub(crate) fn files(&self) -> Arc<ExpertFiles> {
        self.files.clone()
    }

    pub fn set_reading(&mut self, reading: Reading) -> io::Result<()> {
        Arc::get_mut(&mut self.files).expect("a prompt gives the reader back when it ends").set_reading(reading)
    }

    /// The slot of an expert, if it is in the store.
    pub fn slot_of(&self, key: u32) -> Option<u32> {
        self.residency.slot(key)
    }

    /// The bytes of an expert, if it is in the store.
    pub fn expert(&self, key: u32) -> Option<View> {
        self.residency.slot(key).map(|slot| self.slot(slot))
    }

    /// The bytes of a slot, whether an expert is in it or not.
    pub fn slot(&self, slot: u32) -> View {
        let slot = slot as usize;
        self.chunks[slot / CHUNK].part(slot % CHUNK * SLOT, SLOT).expect("the account names slots of the store")
    }

    /// Fills an empty store from the file, with the first experts of `best` as far
    /// as they go and then with as many of each block. [`SavedUses::best`] gives
    /// such a list. It takes 112 MB more until it returns.
    ///
    /// [`SavedUses::best`]: super::SavedUses::best
    pub fn fill(&mut self, best: &[u32]) -> io::Result<Filled> {
        let start = Instant::now();
        let placed = self.residency.fill(best);
        let rooms = [0; 2].map(|_| self.device.buffer(FILL_STAGED * STAGE_BYTES));
        let [first, second] = rooms;
        let rooms = [first?, second?];
        // While the device converts one room, the threads fill the other.
        let mut convert = Duration::ZERO;
        let mut converting: [Option<(Running, &[Placed])>; 2] = [None, None];
        for (turn, part) in placed.chunks(FILL_STAGED).enumerate() {
            let at = turn % 2;
            if let Some((running, earlier)) = converting[at].take() {
                convert += running.wait()?.length();
                // SAFETY: no command reads the table before the first fill ends.
                unsafe { self.name(earlier) };
            }
            // SAFETY: the command that read this room has ended.
            unsafe { self.read(part, &rooms[at].whole(), Box::new(|_| ()))? };
            let mut command = self.device.command()?;
            self.encode(&mut command, part, &rooms[at].whole())?;
            converting[at] = Some((command.commit(), part));
        }
        for (running, part) in converting.into_iter().flatten() {
            convert += running.wait()?.length();
            // SAFETY: as above.
            unsafe { self.name(part) };
        }
        Ok(Filled { experts: placed.len(), total: start.elapsed(), convert })
    }

    /// Brings every expert that a block uses into the store, and returns when
    /// the table names all of them. Loads come in the order of the pass, those
    /// that miss nothing too: replacement counts their uses. An error leaves the
    /// experts absent, and the next load that uses them reads them again.
    ///
    /// # Safety
    /// If the load misses an expert, no running command uses the experts that it
    /// does not name or reads the table, but one that waits for this call.
    pub unsafe fn serve(&mut self, load: &Load, uses: &[Use]) -> io::Result<Served> {
        let start = Instant::now();
        let mut served = Served::default();
        // SAFETY: the caller's promise.
        let change = unsafe { self.begin(load, uses) };
        for part in change.reads.chunks(STAGED) {
            // SAFETY: only this call uses the staging, and its commands end here.
            let each = unsafe { self.read_staged(part)? };
            served.read += each.iter().copied().max().unwrap_or_default();
            served.each.extend(each);
            let mut command = self.device.command()?;
            self.encode(&mut command, part, &self.staging)?;
            served.convert += command.commit().wait()?.length();
            // SAFETY: the caller's promise.
            unsafe { self.name(part) };
        }
        served.total = start.elapsed();
        Ok(served)
    }

    /// The first step of `serve`: gives slots to the missing experts and takes
    /// those that leave out of the table. The caller reads, converts and
    /// publishes at most `STAGED` of them at a time.
    ///
    /// # Safety
    /// As for `serve`.
    pub unsafe fn begin(&mut self, load: &Load, uses: &[Use]) -> Admission {
        let change = self.residency.admit(load, uses);
        // SAFETY: the caller's promise.
        unsafe { self.remove(&change.evicted) };
        change
    }

    /// As `begin`, but only experts for which `may_leave` holds leave. An expert that
    /// finds no slot is not in the result, and stays absent.
    ///
    /// # Safety
    /// No running command uses the experts that may leave or reads the table, but one
    /// that ends before the slots are written.
    pub(crate) unsafe fn begin_among(&mut self, load: &Load, uses: &[Use], may_leave: &dyn Fn(u32) -> bool) -> Admission {
        let change = self.residency.admit_among(load, uses, may_leave);
        // SAFETY: the caller's promise.
        unsafe { self.remove(&change.evicted) };
        change
    }

    /// Reads up to `STAGED` experts into the staging memory.
    ///
    /// # Safety
    /// No running command converts from the staging memory.
    pub unsafe fn read_staged(&mut self, experts: &[Placed]) -> io::Result<Vec<Duration>> {
        // SAFETY: the caller's promise.
        unsafe { self.read_staged_each(experts, Box::new(|_| ())) }
    }

    /// As `read_staged`, and calls `arrived` with the index of each expert as
    /// soon as all its bytes are there. A kernel can then convert it.
    ///
    /// # Safety
    /// As for `read_staged`, but a command may wait for `arrived` and then read
    /// the room of that expert.
    pub unsafe fn read_staged_each(&mut self, experts: &[Placed], arrived: Arrived) -> io::Result<Vec<Duration>> {
        // SAFETY: the caller's promise.
        let each = unsafe { self.read(experts, &self.staging, arrived)? };
        self.residency.count_reads(&each);
        Ok(each)
    }

    /// Stages every expert in `memory` until [`end_guesses`](Self::end_guesses): the
    /// first `STAGED` rooms are for needed reads, and all others for guesses.
    ///
    /// # Safety
    /// No command uses the staging memory, and none is being encoded. Until the end
    /// nothing else uses `memory`, which starts on a page.
    pub unsafe fn stage_in(&mut self, memory: View) {
        assert!(self.ahead.rooms() == 0 && memory.length() >= STAGED * STAGE_BYTES, "a store stages in one memory");
        // SAFETY: there are no rooms, so no guess is on its way.
        unsafe { self.ahead.resize(memory.length() / STAGE_BYTES - STAGED) };
        self.staging = memory;
    }

    /// Rooms for guesses. Without them `guess` does nothing.
    pub fn guess_rooms(&self) -> usize {
        self.ahead.rooms()
    }

    /// Drops the guesses, and gives their memory back with that of the needed reads.
    /// The slots that it had are free again. Whether it did: without `waits` it does
    /// nothing while a read of a guess still writes there.
    ///
    /// # Safety
    /// Every command that names the store has ended, and none is being encoded.
    pub unsafe fn end_guesses(&mut self, waits: bool) -> bool {
        if self.ahead.rooms() == 0 {
            return true;
        }
        if !self.ahead.end(&self.files, waits) {
            return false;
        }
        // SAFETY: every read has ended, and by the caller's promise every command.
        unsafe { self.ahead.resize(0) };
        self.staging = self.own_staging.whole();
        let slots = std::mem::take(&mut self.guess_slots);
        let lent = self.residency.lent();
        if !slots.is_empty() {
            // A window can still lie before them.
            self.residency.take_back(lent.start..slots.start);
        }
        true
    }

    /// Starts to read an expert that a block may ask for later, if a room is
    /// free. It changes neither the slots nor the table.
    pub fn guess(&self, key: u32) {
        if self.expert(key).is_some() || self.ahead.rooms() == 0 {
            return;
        }
        let owner = self.staging.clone();
        // SAFETY: the rooms of the guesses come after those of the needed reads.
        // Only `ahead` writes them, and a kernel reads one between `ask` and `leave`.
        unsafe { self.ahead.guess(&self.files, key, owner.contents().add(STAGED * STAGE_BYTES), Box::new(owner)) };
    }

    /// Gives `answer` the place of a guessed expert's room in the staging memory,
    /// in bytes, at once or when its read ends. Returns the answer if nobody has
    /// guessed the expert. [`Ahead`] has the rules of an answer.
    pub fn ask(&self, key: u32, answer: Answer) -> Result<(), Answer> {
        self.ahead.ask(&self.files, key, Box::new(move |room| answer(room.map(|room| (STAGED + room) * STAGE_BYTES))))
    }

    /// Whether `ask` has an answer for this expert.
    pub fn guessed(&self, key: u32) -> bool {
        self.ahead.has(key)
    }

    /// No kernel reads the rooms of these experts any more, if they had one.
    pub fn leave(&self, experts: &[Placed]) {
        experts.iter().for_each(|one| self.ahead.leave(one.key));
    }

    /// The block has asked for its experts, so the other guesses for it were wrong.
    pub fn pass(&self, block: usize) {
        self.ahead.pass(&self.files, block);
    }

    pub fn ahead(&self) -> AheadCounters {
        self.ahead.counters()
    }

    /// Holds the guesses back while something else reads what a pass needs.
    pub fn gate(&self) -> Gate {
        self.files.gate()
    }

    /// The staging memory: `STAGED` rooms of `STAGE_BYTES`, in the order of the
    /// experts that `read_staged` gets, and then the rooms of the guesses.
    pub fn staging(&self) -> View {
        self.staging.clone()
    }

    /// Where the three matrices of an expert start in its room.
    pub fn place(&self, key: u32) -> Place {
        self.files.place(key)
    }

    /// Converts what `read_staged` read into the slots. The three dispatches of
    /// each expert can run beside the others.
    pub fn encode_staged(&self, command: &mut Command, experts: &[Placed]) -> io::Result<()> {
        self.encode(command, experts, &self.staging)?;
        self.unpublished.set(self.unpublished.get() + experts.len());
        Ok(())
    }

    /// As `encode_staged`, for one expert that the caller has read with
    /// [`ExpertFiles::read`] into a room of its own. `room` has its `STAGE_BYTES`.
    /// So an expert that already ran from that room gets the slot that `begin`
    /// gave it, without another read. `publish` then names it.
    pub fn encode_from(&self, command: &mut Command, expert: Placed, room: &View) -> io::Result<()> {
        self.convert.encode(command, room, self.files.place(expert.key), &self.slot(expert.slot))?;
        self.unpublished.set(self.unpublished.get() + 1);
        Ok(())
    }

    /// Takes back `count` conversions that failed or were never encoded in a command
    /// that ran. The experts stay absent, and the next load that uses one reads it.
    pub(crate) fn give_up(&mut self, count: usize) {
        self.unpublished.set(self.unpublished.get().checked_sub(count).expect("`encode_from` got these experts"));
    }

    /// Names experts in the table.
    ///
    /// # Safety
    /// Their conversion has ended, or every command that finds them in the table
    /// runs after it. No other command reads the table.
    pub unsafe fn publish(&mut self, experts: &[Placed]) {
        self.unpublished.set(self.unpublished.get().checked_sub(experts.len()).expect("`encode_staged` got these experts"));
        // SAFETY: the caller's promise.
        unsafe { self.name(experts) };
    }

    /// As `publish`, for experts that a kernel of the caller converts instead of
    /// `encode_staged`.
    ///
    /// # Safety
    /// As for `publish`.
    pub unsafe fn name(&mut self, experts: &[Placed]) {
        self.residency.publish(experts);
        for one in experts {
            // SAFETY: the caller's promise.
            unsafe { self.table.whole().write(one.key as usize, &[one.slot]) };
        }
    }

    /// Takes experts that were not published out of the table, where a kernel
    /// can have named them. The next load that uses one reads it again.
    ///
    /// # Safety
    /// No command reads the table, but one that waits for the caller.
    pub unsafe fn withdraw(&mut self, experts: &[Placed]) {
        let keys: Vec<_> = experts.iter().map(|one| one.key).collect();
        debug_assert!(keys.iter().all(|&key| self.expert(key).is_none()));
        // SAFETY: the caller's promise.
        unsafe { self.remove(&keys) };
    }

    /// Gives the last chunk back to the system, and returns its bytes. The
    /// experts that replacement would take first leave, and the others of that
    /// chunk move to their slots. The memory goes back once no view that
    /// `expert` gave holds that chunk.
    ///
    /// # Safety
    /// Every command that names the store has ended, and none is being encoded.
    /// No view that `expert` gave is used again.
    /// Nothing that `begin` returned is used again either, because slots move.
    pub unsafe fn release_chunk(&mut self) -> io::Result<usize> {
        self.settled()?;
        let count = self.chunks.last().expect("a store has a chunk").length() / SLOT;
        let left = self.slots() - count;
        if left < self.front_slots().max(FEWEST_SLOTS as usize + self.lent()) {
            return Err(invalid(format!("The expert store cannot shrink to {left} slots")));
        }
        let change = self.residency.release(count);
        // SAFETY: the caller's promise.
        unsafe { self.follow(&change) };
        let last = self.chunks.pop().expect("a store has a chunk");
        // SAFETY: as above.
        unsafe { self.addresses.whole().write(self.chunks.len(), &[0_u64]) };
        Ok(last.length())
    }

    /// The most bytes that `lend` gives.
    pub fn front(&self) -> usize {
        self.front.as_ref().map_or(0, View::length)
    }

    fn front_slots(&self) -> usize {
        self.front() / SLOT
    }

    /// How many slots something else has.
    pub fn lent(&self) -> usize {
        self.residency.lent().len()
    }

    /// Gives away the first chunks, enough for `bytes` bytes, until `take_back`. The
    /// store goes on without their slots, as after `release_chunk`. No memory goes back to
    /// the system or comes from it, so both calls cost only the experts that move. The
    /// bytes have what the slots had.
    ///
    /// # Safety
    /// As for `release_chunk`.
    pub unsafe fn lend(&mut self, bytes: usize) -> io::Result<View> {
        self.settled()?;
        let count = bytes.div_ceil(CHUNK_BYTES);
        let front = self.front.clone().filter(|front| (1..=front.length() / CHUNK_BYTES).contains(&count));
        let front = front.ok_or_else(|| invalid(format!("The expert store cannot lend {bytes} bytes")))?;
        if self.lent() > 0 || self.slots() - count * CHUNK < FEWEST_SLOTS as usize {
            return Err(invalid(format!("The expert store of {} slots cannot lend {count} more chunks", self.slots())));
        }
        let change = self.residency.lend(count * CHUNK);
        // SAFETY: the caller's promise.
        unsafe { self.follow(&change) };
        front.part(0, count * CHUNK_BYTES)
    }

    /// Takes back what `lend` gave, but for the chunks of its first `kept` bytes and
    /// for the slots that the guesses have.
    ///
    /// # Safety
    /// Nothing uses the other bytes again.
    pub unsafe fn take_back(&mut self, kept: usize) {
        let kept = kept.div_ceil(CHUNK_BYTES) * CHUNK;
        let (lent, guesses) = (self.residency.lent(), self.guess_slots.clone());
        let keeps = match (guesses.is_empty(), kept) {
            (true, _) => 0..kept,
            (false, 0) => guesses,
            (false, _) => 0..guesses.end,
        };
        if keeps.len() < lent.len() {
            self.residency.take_back(keeps);
        }
    }

    /// As `take_back`, but the chunk after those bytes becomes the staging memory, with
    /// [`GUESS_ROOMS`] rooms for guesses, until [`end_guesses`](Self::end_guesses). After a
    /// prompt that memory is free, so no expert leaves for it. Whether there was such a
    /// chunk among those that `lend` gave.
    ///
    /// # Safety
    /// Nothing uses the other bytes again, and every command that names the store has
    /// ended, and none is being encoded.
    pub unsafe fn take_back_for_guesses(&mut self, kept: usize) -> bool {
        let first = kept.div_ceil(CHUNK_BYTES);
        let lent = self.residency.lent();
        let room = self.ahead.rooms() == 0 && lent.start == 0 && first * CHUNK + GUESS_SLOTS <= lent.end;
        if room {
            let front = self.front.as_ref().expect("the store lent it");
            let memory = front.part(first * CHUNK_BYTES, CHUNK_BYTES).expect("it is a part of what the store lent");
            self.guess_slots = first * CHUNK..first * CHUNK + GUESS_SLOTS;
            // SAFETY: the caller's promise, and the account keeps experts out of these slots.
            unsafe { self.stage_in(memory) };
        }
        // SAFETY: as above.
        unsafe { self.take_back(kept) };
        room
    }

    /// Moves the experts as the account says.
    ///
    /// # Safety
    /// As for `release_chunk`.
    unsafe fn follow(&self, change: &Release) {
        // SAFETY: the caller's promise.
        unsafe { self.remove(&change.evicted) };
        for one in &change.moves {
            let (from, to) = (self.slot(one.from), self.slot(one.to));
            // SAFETY: the slots differ, and nothing else uses the store.
            unsafe {
                to.bytes_mut().copy_from_slice(from.bytes_mut());
                self.table.whole().write(one.key as usize, &[one.to]);
            }
        }
    }

    /// Takes memory until the store has `slots` slots, and returns the bytes
    /// added. The new slots are empty, and the next experts that miss take them.
    /// A last chunk with fewer than 32 slots moves to a larger buffer, so both
    /// exist for a moment, 53 MB at most. The other chunks stay where they are.
    /// An error leaves the store as it was. Experts that `begin` admitted keep
    /// their slots, so their conversion can be encoded afterwards.
    ///
    /// # Safety
    /// Every command that names the store has ended, and none is being encoded.
    /// No view that `expert` gave is used again.
    pub unsafe fn grow(&mut self, slots: usize) -> io::Result<usize> {
        let growth = self.growth(slots)?.allocate()?;
        // SAFETY: the caller's promise.
        unsafe { self.attach(growth) }
    }

    /// What the store lacks to have `slots` slots. Another thread can allocate it while
    /// commands use the store.
    pub fn growth(&self, slots: usize) -> io::Result<Growth> {
        let old = self.slots();
        if !(old..=KEYS).contains(&slots) {
            return Err(invalid(format!("An expert store of {old} slots cannot grow to {slots}")));
        }
        // A slot's number gives its chunk, so the last chunk fills up first.
        let lengths = if slots == old { Vec::new() } else {
            (old / CHUNK * CHUNK..slots).step_by(CHUNK).map(|first| CHUNK.min(slots - first) * SLOT).collect()
        };
        Ok(Growth { device: self.device.clone(), old, slots, lengths, chunks: Vec::new() })
    }

    /// Takes the memory of a growth, and returns the bytes added. The store has to have
    /// the size that it had when `growth` planned it.
    ///
    /// # Safety
    /// As for `grow`.
    pub unsafe fn attach(&mut self, growth: Growth) -> io::Result<usize> {
        let Growth { old, slots, lengths, chunks, .. } = growth;
        if (old, lengths.len()) != (self.slots(), chunks.len()) {
            return Err(invalid(format!("The growth of an expert store of {old} slots does not fit one of {}", self.slots())));
        }
        if chunks.is_empty() {
            return Ok(0);
        }
        self.settled()?;
        let whole = old / CHUNK;
        if let Some(last) = self.chunks.get(whole) {
            let (from, to) = (last, chunks[0].1.view(0, last.length())?);
            // SAFETY: the buffers differ, and nothing else uses the store.
            unsafe { to.bytes_mut().copy_from_slice(from.bytes_mut()) };
        }
        self.chunks.truncate(whole);
        for (address, chunk) in chunks {
            // SAFETY: as above.
            unsafe { self.addresses.whole().write(self.chunks.len(), &[address]) };
            self.chunks.push(chunk.whole());
        }
        self.residency.grow(slots - old);
        Ok((slots - old) * SLOT)
    }

    /// Fails while a conversion can still be on its way to a chunk that the
    /// change of size replaces.
    fn settled(&self) -> io::Result<()> {
        match self.unpublished.get() {
            0 => Ok(()),
            count => Err(invalid(format!("The expert store cannot change its size before {count} converted experts are published"))),
        }
    }

    /// # Safety
    /// No command reads the table, but one that waits for the caller.
    unsafe fn remove(&self, keys: &[u32]) {
        for &key in keys {
            // SAFETY: the caller's promise.
            unsafe { self.table.whole().write(key as usize, &[ABSENT]) };
        }
    }

    /// # Safety
    /// No command and no other thread uses `room` during the call, except for
    /// the rooms of experts that have arrived.
    unsafe fn read(&self, experts: &[Placed], room: &View, arrived: Arrived) -> io::Result<Vec<Duration>> {
        assert!(experts.len() * STAGE_BYTES <= room.length(), "{} experts do not fit in the staging memory", experts.len());
        let keys: Vec<_> = experts.iter().map(|one| one.key).collect();
        // SAFETY: the caller's promise, and Metal starts a buffer on a page.
        unsafe {
            let start = room.contents();
            debug_assert_eq!(start as usize % PAGE, 0);
            self.files.read_each(&keys, start, arrived)
        }
    }

    fn encode(&self, command: &mut Command, experts: &[Placed], room: &View) -> io::Result<()> {
        for (index, one) in experts.iter().enumerate() {
            let staged = room.part(index * STAGE_BYTES, STAGE_BYTES)?;
            self.convert.encode(command, &staged, self.files.place(one.key), &self.slot(one.slot))?;
        }
        Ok(())
    }
}

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
