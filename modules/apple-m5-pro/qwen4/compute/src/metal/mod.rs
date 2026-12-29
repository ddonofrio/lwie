//! The device, its memory, compiled kernels and commands.
//!
//! Every buffer is shared with the host, and its device keeps it resident until
//! the last view of it drops. Host threads may allocate, write and commit at once.
//!
//! Commands of one device run in the order of their commits, and a command that
//! uses what an earlier one writes waits for it. So several commands can be
//! committed in a row, as a chain, before the host waits for the last.
//!
//! Metal decides that by whole buffers, not by views. Two commands that touch
//! different views of one buffer wait for each other when either writes, so
//! memory that two commands should use at the same time belongs in two buffers.

use crate::order::Order;
use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread::{self, Thread};
use std::time::Duration;
use std::{io, mem, ptr, slice};

/// The only device that this module supports.
pub const HARDWARE: &str = "Apple M5 Pro";

/// The most bytes that a dispatch passes as constants.
const MAX_CONSTANTS: usize = 4096;
/// The most views that a dispatch binds. Metal has 31 places, and constants take one.
const MAX_VIEWS: usize = 30;
/// Where a view of a `Pool` can start.
const POOL_PAGE: usize = 16_384;
const MESSAGE: usize = 4096;
/// Between two requests to keep the buffers resident. One holds for about two seconds.
pub const BEAT: Duration = Duration::from_millis(500);
/// How long the buffers stay resident after the last command, in seconds.
const KEPT: f64 = 600.0;

type Raw = *const c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Binding {
    buffer: Raw,
    offset: usize,
}

unsafe extern "C" {
    fn lwie_qwen4_device() -> Raw;
    fn lwie_qwen4_queue(device: Raw) -> Raw;
    fn lwie_qwen4_name(device: Raw, name: *mut c_char, capacity: usize);
    fn lwie_qwen4_allocated(device: Raw) -> u64;
    fn lwie_qwen4_largest_buffer(device: Raw) -> usize;
    fn lwie_qwen4_working_set(device: Raw) -> u64;
    fn lwie_qwen4_residency(device: Raw, queue: Raw) -> Raw;
    fn lwie_qwen4_attach(queue: Raw, set: Raw, attached: bool);
    fn lwie_qwen4_residency_add(set: Raw, buffer: Raw);
    fn lwie_qwen4_residency_request(set: Raw);
    fn lwie_qwen4_residency_remove(set: Raw, buffer: Raw);
    fn lwie_qwen4_buffer(device: Raw, length: usize) -> Raw;
    fn lwie_qwen4_contents(buffer: Raw) -> *mut u8;
    fn lwie_qwen4_address(buffer: Raw) -> u64;
    fn lwie_qwen4_library(
        device: Raw,
        source: *const u8,
        length: usize,
        names: *const *const u8,
        lengths: *const usize,
        values: *const i64,
        count: usize,
        safe: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> Raw;
    fn lwie_qwen4_compiled_library(
        device: Raw,
        path: *const u8,
        length: usize,
        error: *mut c_char,
        capacity: usize,
    ) -> Raw;
    fn lwie_qwen4_pipeline(
        device: Raw,
        library: Raw,
        name: *const u8,
        length: usize,
        threads: usize,
        error: *mut c_char,
        capacity: usize,
        values: *const u32,
        count: usize,
    ) -> Raw;
    fn lwie_qwen4_code_bytes(
        device: Raw,
        library: Raw,
        name: *const u8,
        length: usize,
        error: *mut c_char,
        capacity: usize,
        values: *const u32,
        count: usize,
    ) -> u64;
    fn lwie_qwen4_begin(queue: Raw, command: *mut Raw, encoder: *mut Raw) -> bool;
    fn lwie_qwen4_dispatch(
        encoder: Raw,
        pipeline: Raw,
        bindings: *const Binding,
        count: usize,
        constants: *const u8,
        length: usize,
        groups: Binding,
        threads: usize,
        lines: usize,
    );
    fn lwie_qwen4_use_all(encoder: Raw, buffers: *const Raw, count: usize);
    fn lwie_qwen4_barrier(encoder: Raw);
    fn lwie_qwen4_end(encoder: Raw);
    fn lwie_qwen4_commit(command: Raw);
    fn lwie_qwen4_ended(command: Raw) -> bool;
    fn lwie_qwen4_event(device: Raw) -> Raw;
    fn lwie_qwen4_event_value(event: Raw) -> u64;
    fn lwie_qwen4_signal(command: Raw, event: Raw, value: u64);
    fn lwie_qwen4_wait(
        command: Raw,
        start: *mut f64,
        end: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> bool;
    fn lwie_qwen4_scheduling(command: Raw, start: *mut f64, end: *mut f64);
    fn lwie_qwen4_now() -> f64;
    fn lwie_qwen4_footprint() -> u64;
    fn lwie_qwen4_energy() -> u64;
    fn lwie_qwen4_memory_use(values: *mut u64) -> bool;
    fn lwie_qwen4_release(object: Raw);
}

/// The time on the clock of `Times`, in seconds.
pub fn now() -> f64 {
    // SAFETY: the call reads a clock.
    unsafe { lwie_qwen4_now() }
}

/// Bytes that the process holds, as the system counts them for its memory limit.
pub fn footprint() -> io::Result<u64> {
    // SAFETY: the call reads the counters of this process.
    match unsafe { lwie_qwen4_footprint() } {
        0 => Err(io::Error::other(
            "The system does not report the footprint of the process",
        )),
        bytes => Ok(bytes),
    }
}

/// Joules that the system has counted for this process. The SSD's are not among them.
pub fn energy() -> io::Result<f64> {
    // SAFETY: the call reads the counters of this process.
    match unsafe { lwie_qwen4_energy() } {
        0 => Err(io::Error::other(
            "The system does not report the energy of the process",
        )),
        nanojoules => Ok(nanojoules as f64 * 1e-9),
    }
}

/// Where memory is at one moment, in bytes.
#[derive(Debug, Clone, Copy)]
pub struct MemoryUse {
    /// Of this process, compressed in memory or swapped out.
    pub compressed: u64,
    pub free: u64,
    /// Pages of files that the system keeps in memory.
    pub files: u64,
    /// What the compressor takes for all the processes.
    pub compressor: u64,
    /// Pages that can neither be compressed nor swapped out.
    pub wired: u64,
    /// Pages of processes that are not of files, and not in the compressor.
    pub anonymous: u64,
    /// Swapped out since the system started.
    pub swapped_out: u64,
}

pub fn memory_use() -> io::Result<MemoryUse> {
    let mut values = [0; 7];
    // SAFETY: the call writes seven values.
    if !unsafe { lwie_qwen4_memory_use(values.as_mut_ptr()) } {
        return Err(io::Error::other("The system does not report its memory"));
    }
    let [compressed, free, files, compressor, wired, anonymous, swapped_out] = values;
    Ok(MemoryUse {
        compressed,
        free,
        files,
        compressor,
        wired,
        anonymous,
        swapped_out,
    })
}

/// One owned reference to an Objective-C object.
#[derive(Debug)]
struct Object(Raw);

// SAFETY: devices, queues, buffers, libraries, pipelines and committed commands
// may be used and released from any thread. `Residency` guards the set, and an
// open `Command` stays on its thread.
unsafe impl Send for Object {}
// SAFETY: as above.
unsafe impl Sync for Object {}

impl Object {
    fn new(raw: Raw, failure: impl FnOnce() -> String) -> io::Result<Self> {
        if raw.is_null() {
            Err(io::Error::other(failure()))
        } else {
            Ok(Self(raw))
        }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: the bridge gave this reference to the one owner.
        unsafe { lwie_qwen4_release(self.0) }
    }
}

/// Space for the message of a failed call.
struct Message([c_char; MESSAGE]);

impl Message {
    fn new() -> Self {
        Self([0; MESSAGE])
    }

    fn text(&self) -> String {
        // SAFETY: the bridge ends every message inside the array.
        unsafe { CStr::from_ptr(self.0.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[derive(Debug)]
struct Opened {
    /// The set of all buffers, which keeps them resident. There is none before
    /// macOS 15 or on a virtual device.
    residency: Option<Mutex<Object>>,
    /// Whether the queue has the set. Otherwise every command names the buffers
    /// of `addressed`.
    attached: AtomicBool,
    keeper: Keeper,
    addressed: Mutex<AddressedBuffers>,
    /// The lengths of the live buffers.
    bytes: AtomicU64,
    queue: Object,
    device: Object,
}

/// What the thread that keeps the buffers resident knows.
#[derive(Debug)]
struct Keeper {
    /// Set once the thread runs. Without a residency set there is none.
    thread: OnceLock<Thread>,
    /// The bits of `now` at the last commit.
    used: AtomicU64,
    /// Whether the thread goes on with its requests, or sleeps until a commit.
    beats: AtomicBool,
    /// The milliseconds between two requests, or zero for none. Another number than
    /// that of `BEAT` is for measurements.
    beat: AtomicU64,
}

impl Keeper {
    /// Marks a commit, and wakes the thread if it had stopped.
    fn use_now(&self) {
        self.used.store(now().to_bits(), Ordering::SeqCst);
        if !self.beats.swap(true, Ordering::SeqCst) {
            if let Some(thread) = self.thread.get() {
                thread.unpark();
            }
        }
    }

    fn idle(&self) -> bool {
        self.beat.load(Ordering::Relaxed) == 0
            || now() - f64::from_bits(self.used.load(Ordering::SeqCst)) >= KEPT
    }
}

/// Asks again and again for the buffers to stay resident, while commands run and
/// for a time after them. Otherwise the first command after a pause waits until
/// all of them are resident again. Ends with the device.
fn keep_resident(opened: &Weak<Opened>) {
    while let Some(device) = opened.upgrade() {
        let idle = device.keeper.idle();
        if idle {
            device.keeper.beats.store(false, Ordering::SeqCst);
        } else {
            // SAFETY: the set is live, and the lock is held.
            device.with_residency(|set| unsafe { lwie_qwen4_residency_request(set) });
        }
        // A commit may have come before the thread told that it stops.
        let sleeps = idle && device.keeper.idle();
        let beat = Duration::from_millis(device.keeper.beat.load(Ordering::Relaxed));
        drop(device);
        if sleeps {
            thread::park()
        } else {
            thread::park_timeout(beat)
        }
    }
}

impl Drop for Opened {
    fn drop(&mut self) {
        if let Some(thread) = self.keeper.thread.get() {
            thread.unpark();
        }
    }
}

/// The live buffers whose addresses were given out. An allocation takes itself
/// off the list.
#[derive(Debug, Default)]
struct AddressedBuffers {
    buffers: Vec<Raw>,
    /// Rises with every buffer that joins, so that an open command can tell
    /// whether it has named them all.
    joined: u64,
}

// SAFETY: a buffer may be used from any thread.
unsafe impl Send for AddressedBuffers {}

/// The device with its one queue. Clones share both.
#[derive(Debug, Clone)]
pub struct Device(Arc<Opened>);

impl Device {
    pub fn open() -> io::Result<Self> {
        // SAFETY: each call returns an owned object or null, and takes live objects.
        unsafe {
            let device = Object::new(lwie_qwen4_device(), || {
                "This machine has no Metal device".into()
            })?;
            let queue = Object::new(lwie_qwen4_queue(device.0), || {
                "Metal gave no command queue".into()
            })?;
            let set = lwie_qwen4_residency(device.0, queue.0);
            let residency = (!set.is_null()).then(|| Mutex::new(Object(set)));
            let attached = AtomicBool::new(residency.is_some());
            let keeper = Keeper {
                thread: OnceLock::new(),
                used: AtomicU64::new(now().to_bits()),
                beats: AtomicBool::new(true),
                beat: AtomicU64::new(BEAT.as_millis() as u64),
            };
            let opened = Arc::new(Opened {
                residency,
                attached,
                keeper,
                addressed: Mutex::default(),
                bytes: AtomicU64::new(0),
                queue,
                device,
            });
            if opened.residency.is_some() {
                let weak = Arc::downgrade(&opened);
                let started = thread::Builder::new()
                    .name("lwie-residency".into())
                    .spawn(move || keep_resident(&weak))?;
                opened
                    .keeper
                    .thread
                    .set(started.thread().clone())
                    .expect("the device is new");
            }
            Ok(Self(opened))
        }
    }

    pub fn name(&self) -> String {
        let mut name = Message::new();
        // SAFETY: the array takes the name and its end.
        unsafe { lwie_qwen4_name(self.0.device.0, name.0.as_mut_ptr(), MESSAGE) };
        name.text()
    }

    /// Sets whether the queue holds the set of all buffers. If not, each command
    /// names the buffers that kernels reach by address. The set keeps the memory
    /// resident either way. No command may be open or run. Gives what holds now:
    /// without a set the queue cannot have one.
    pub fn attach(&self, attached: bool) -> bool {
        if self.0.residency.is_some()
            && self.0.attached.swap(attached, Ordering::Relaxed) != attached
        {
            // SAFETY: the queue and the set are live, and the lock is held.
            self.0
                .with_residency(|set| unsafe { lwie_qwen4_attach(self.0.queue.0, set, attached) });
        }
        self.0.attached.load(Ordering::Relaxed)
    }

    /// Sets how often the device asks for the buffers to stay resident through pauses,
    /// or never. For measurements.
    pub fn keep_through_pauses(&self, beat: Option<Duration>) {
        self.0.keeper.beat.store(
            beat.map_or(0, |beat| beat.as_millis() as u64),
            Ordering::Relaxed,
        );
        self.0.keeper.use_now();
    }

    /// The bytes that Metal advises to keep resident at most.
    pub fn working_set(&self) -> u64 {
        // SAFETY: the device is live.
        unsafe { lwie_qwen4_working_set(self.0.device.0) }
    }

    /// Bytes of the live buffers, without what Metal allocates for itself.
    pub fn buffers(&self) -> u64 {
        self.0.bytes.load(Ordering::Relaxed)
    }

    /// Bytes of the device's memory that this process has allocated.
    pub fn allocated(&self) -> u64 {
        // SAFETY: the device is live.
        unsafe { lwie_qwen4_allocated(self.0.device.0) }
    }

    /// A buffer of zeros.
    pub fn buffer(&self, length: usize) -> io::Result<Buffer> {
        // SAFETY: the device is live.
        let largest = unsafe { lwie_qwen4_largest_buffer(self.0.device.0) };
        let failure =
            || format!("Metal could not allocate {length} bytes. A buffer holds at most {largest}");
        if length == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "A buffer needs at least one byte",
            ));
        }
        // SAFETY: the device is live, and the new buffer owns its contents.
        let (object, contents) = unsafe {
            let object = Object::new(lwie_qwen4_buffer(self.0.device.0, length), failure)?;
            let contents = lwie_qwen4_contents(object.0);
            (object, contents)
        };
        if contents.is_null() {
            return Err(io::Error::other(failure()));
        }
        self.0.with_residency(|set| {
            // SAFETY: both objects are live, and the lock is held.
            unsafe { lwie_qwen4_residency_add(set, object.0) }
        });
        self.0.bytes.fetch_add(length as u64, Ordering::Relaxed);
        Ok(Buffer(Arc::new(Allocation {
            object,
            contents,
            length,
            device: self.0.clone(),
        })))
    }

    /// A buffer that holds `values`.
    pub fn buffer_of<T: Plain>(&self, values: &[T]) -> io::Result<Buffer> {
        let buffer = self.buffer(mem::size_of_val(values))?;
        // SAFETY: nothing else has the new buffer.
        unsafe { buffer.whole().write(0, values) };
        Ok(buffer)
    }

    /// Compiles Metal source with integer macros, in Metal's fast math: the
    /// compiler may reorder sums, so two kernels can round the same formula apart.
    pub fn library(&self, source: &str, macros: &[(&str, i64)]) -> io::Result<Library> {
        self.compile(source, macros, false)
    }

    /// `library` in safe math: operations keep the order of the source. A kernel
    /// that has to give the bits of another one needs this. Metal may still fuse
    /// a product with its sum, which `#pragma METAL fp contract(off)` prevents.
    pub fn safe_library(&self, source: &str, macros: &[(&str, i64)]) -> io::Result<Library> {
        self.compile(source, macros, true)
    }

    /// `library` for kernels that have to round the same formula alike. In fast math
    /// the chip of `HARDWARE` does so for the kernels that use this, as the tests of
    /// their bits show, but an Apple M1 does not, so other chips get safe math.
    pub fn library_alike(&self, source: &str, macros: &[(&str, i64)]) -> io::Result<Library> {
        if self.name() == HARDWARE {
            self.library(source, macros)
        } else {
            self.safe_library(&format!("#pragma METAL fp contract(off)\n{source}"), macros)
        }
    }

    /// A library that Metal's command line tools compiled.
    pub fn compiled_library(&self, path: &str) -> io::Result<Library> {
        let mut error = Message::new();
        // SAFETY: the device is live, and the path and the message outlive the call.
        let raw = unsafe {
            lwie_qwen4_compiled_library(
                self.0.device.0,
                path.as_ptr(),
                path.len(),
                error.0.as_mut_ptr(),
                MESSAGE,
            )
        };
        let object = Object::new(raw, || format!("Library {path}: {}", error.text()))?;
        Ok(Library {
            object,
            device: self.0.clone(),
        })
    }

    fn compile(&self, source: &str, macros: &[(&str, i64)], safe: bool) -> io::Result<Library> {
        let names: Vec<_> = macros.iter().map(|(name, _)| name.as_ptr()).collect();
        let lengths: Vec<_> = macros.iter().map(|(name, _)| name.len()).collect();
        let values: Vec<_> = macros.iter().map(|(_, value)| *value).collect();
        let mut error = Message::new();
        // SAFETY: the arrays have `macros.len()` items and outlive the call.
        let raw = unsafe {
            lwie_qwen4_library(
                self.0.device.0,
                source.as_ptr(),
                source.len(),
                names.as_ptr(),
                lengths.as_ptr(),
                values.as_ptr(),
                macros.len(),
                safe,
                error.0.as_mut_ptr(),
                MESSAGE,
            )
        };
        let object = Object::new(raw, || {
            format!("Metal source does not compile: {}", error.text())
        })?;
        Ok(Library {
            object,
            device: self.0.clone(),
        })
    }

    /// An event whose value is zero.
    pub fn event(&self) -> io::Result<Event> {
        // SAFETY: the device is live.
        Object::new(unsafe { lwie_qwen4_event(self.0.device.0) }, || {
            "Metal gave no event".into()
        })
        .map(Event)
    }

    pub fn command(&self) -> io::Result<Command> {
        let (mut command, mut encoder) = (ptr::null(), ptr::null());
        // SAFETY: the queue is live. On success both places hold owned objects.
        if !unsafe { lwie_qwen4_begin(self.0.queue.0, &mut command, &mut encoder) } {
            return Err(io::Error::other("Metal gave no command"));
        }
        Ok(Command {
            encoder: Encoder(Object(encoder)),
            command: Object(command),
            device: self.0.clone(),
            dispatches: 0,
            barriers: 0,
            stage: "",
            waits: true,
            held: None,
            named: 0,
            thread: PhantomData,
        })
    }
}

impl Opened {
    fn with_residency(&self, change: impl FnOnce(Raw)) {
        if let Some(set) = &self.residency {
            change(set.lock().unwrap_or_else(PoisonError::into_inner).0);
        }
    }

    fn addressed(&self) -> MutexGuard<'_, AddressedBuffers> {
        self.addressed
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

/// Values that have the same bytes in Rust and in a kernel.
///
/// # Safety
/// The type has no padding, and every pattern of its bytes is a value.
pub unsafe trait Plain: Copy + 'static {}

macro_rules! plain {
    ($($type:ty),*) => {
        // SAFETY: numbers have no padding and no invalid pattern.
        $(unsafe impl Plain for $type {})*
    };
}
plain!(u8, i8, u16, i16, u32, i32, u64, i64, f32);

#[derive(Debug)]
struct Allocation {
    object: Object,
    contents: *mut u8,
    length: usize,
    device: Arc<Opened>,
}

// SAFETY: `contents` belongs to `object`. Every access through it is unsafe and
// states who else may use the bytes.
unsafe impl Send for Allocation {}
// SAFETY: as above.
unsafe impl Sync for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.device
            .bytes
            .fetch_sub(self.length as u64, Ordering::Relaxed);
        self.device
            .addressed()
            .buffers
            .retain(|&buffer| buffer != self.object.0);
        self.device.with_residency(|set| {
            // SAFETY: both objects are live, and the lock is held. A running
            // command holds its own reference to the buffer.
            unsafe { lwie_qwen4_residency_remove(set, self.object.0) }
        });
    }
}

/// Memory that the host and the device share. Clones are the same memory, which
/// goes back to the system with the last clone or view.
#[derive(Debug, Clone)]
pub struct Buffer(Arc<Allocation>);

impl Buffer {
    pub fn length(&self) -> usize {
        self.0.length
    }

    pub fn whole(&self) -> View {
        View {
            buffer: self.clone(),
            offset: 0,
            length: self.0.length,
            order: None,
        }
    }

    pub fn view(&self, offset: usize, length: usize) -> io::Result<View> {
        self.whole().part(offset, length)
    }
}

/// A span of a buffer. A dispatch binds views.
#[derive(Debug, Clone)]
pub struct View {
    buffer: Buffer,
    offset: usize,
    length: usize,
    /// The `ByteOrder` of a stored matrix. Clones and parts share it.
    order: Option<Arc<AtomicU8>>,
}

/// Gives views of memory that exists already, one after another, and new buffers once it
/// is used up.
#[derive(Debug)]
pub struct Pool<'a> {
    device: &'a Device,
    left: RefCell<Option<View>>,
}

impl<'a> Pool<'a> {
    /// Every view is a new buffer.
    pub fn of(device: &'a Device) -> Self {
        Self {
            device,
            left: RefCell::new(None),
        }
    }

    /// Nothing else uses `memory`, which starts on a page, as long as one of the views lives.
    /// The views start on pages too, and have the bytes that were there.
    pub fn inside(device: &'a Device, memory: View) -> Self {
        Self {
            device,
            left: RefCell::new(Some(memory)),
        }
    }

    pub fn view(&self, bytes: usize) -> io::Result<View> {
        let mut left = self.left.borrow_mut();
        if let Some(memory) = left.take_if(|memory| (1..=memory.length()).contains(&bytes)) {
            let next = bytes.next_multiple_of(POOL_PAGE);
            *left = memory.part(next, memory.length().saturating_sub(next)).ok();
            return memory.part(0, bytes);
        }
        Ok(self.device.buffer(bytes)?.whole())
    }
}

/// The order of the bytes of a stored dense matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ByteOrder {
    File,
    /// That of `dense_product::arrange`.
    Tiles,
    /// That of `output::parts`.
    Parts,
}

impl View {
    /// Marks the bytes as a matrix in the order of the file, so that a kernel for
    /// another order can refuse it.
    pub fn in_file_order(self) -> Self {
        Self {
            order: Some(Arc::new(AtomicU8::new(ByteOrder::File as u8))),
            ..self
        }
    }

    /// The order that the matrix has. A view that never got a mark cannot tell.
    pub fn order(&self) -> Option<ByteOrder> {
        let mark = self.order.as_ref()?.load(Ordering::Relaxed);
        [ByteOrder::File, ByteOrder::Tiles, ByteOrder::Parts]
            .into_iter()
            .find(|&order| order as u8 == mark)
    }

    /// Records the order that the bytes have now.
    pub fn mark(&self, order: ByteOrder) {
        if let Some(mark) = &self.order {
            mark.store(order as u8, Ordering::Relaxed);
        }
    }

    pub fn length(&self) -> usize {
        self.length
    }

    /// Whether both are the same bytes of the same buffer.
    pub fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.buffer.0, &other.buffer.0)
            && (self.offset, self.length) == (other.offset, other.length)
    }

    /// A span inside this one.
    pub fn part(&self, offset: usize, length: usize) -> io::Result<Self> {
        if length == 0
            || offset
                .checked_add(length)
                .is_none_or(|end| end > self.length)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{length} bytes from byte {offset} are not in a view of {} bytes",
                    self.length
                ),
            ));
        }
        Ok(Self {
            buffer: self.buffer.clone(),
            offset: self.offset + offset,
            length,
            order: self.order.clone(),
        })
    }

    fn contents(&self) -> *mut u8 {
        // SAFETY: `part` keeps the offset inside the allocation.
        unsafe { self.buffer.0.contents.add(self.offset) }
    }

    /// Where kernels see the first byte. A kernel can read an address from a
    /// buffer in place of a bound view. The memory is resident while a view
    /// lives: the queue has the residency set, or the dispatches that are
    /// encoded after this call find the buffer named in their command.
    /// Metal does not see such a use: between commands that share the bytes, the
    /// caller waits or binds something else that the first one writes.
    pub fn address(&self) -> io::Result<u64> {
        // SAFETY: the buffer is live.
        match unsafe { lwie_qwen4_address(self.buffer.0.object.0) } {
            0 => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "The system gives no address for a buffer",
            )),
            start => {
                let Allocation { object, device, .. } = &*self.buffer.0;
                let mut addressed = device.addressed();
                if !addressed.buffers.contains(&object.0) {
                    addressed.buffers.push(object.0);
                    addressed.joined += 1;
                }
                Ok(start + self.offset as u64)
            }
        }
    }

    /// # Safety
    /// While the result lives, no command and no other reference uses these bytes.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn bytes_mut(&self) -> &mut [u8] {
        // SAFETY: the span is inside the allocation, and the caller has it alone.
        unsafe { slice::from_raw_parts_mut(self.contents(), self.length) }
    }

    /// Writes `values` from the place of value `first` on. Panics past the end.
    ///
    /// # Safety
    /// No command and no other thread uses the written bytes during the call.
    pub unsafe fn write<T: Plain>(&self, first: usize, values: &[T]) {
        let start = self.span::<T>(first, values.len());
        // SAFETY: `span` checked the range, and `Plain` allows a copy by bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr().cast(),
                self.contents().add(start),
                mem::size_of_val(values),
            )
        }
    }

    /// Reads `count` values from value `first` on. Panics past the end.
    ///
    /// # Safety
    /// No command and no other thread writes the bytes during the call.
    pub unsafe fn read<T: Plain>(&self, first: usize, count: usize) -> Vec<T> {
        let start = self.span::<T>(first, count);
        let mut values = Vec::<T>::with_capacity(count);
        // SAFETY: `span` checked the range, the vector has room for it, and any
        // bytes are a value of a `Plain` type.
        unsafe {
            ptr::copy_nonoverlapping(
                self.contents().add(start),
                values.as_mut_ptr().cast::<u8>(),
                count * size_of::<T>(),
            );
            values.set_len(count);
        }
        values
    }

    /// The bytes as words that the host and a running command may both change.
    /// Panics if they are not whole words.
    pub fn words(&self) -> &[AtomicU32] {
        let start = self.contents().cast::<AtomicU32>();
        assert!(
            start.is_aligned() && self.length.is_multiple_of(4),
            "The view has no whole words"
        );
        // SAFETY: the span is aligned and inside the allocation, and the host
        // changes it through atomics only while the result lives.
        unsafe { slice::from_raw_parts(start, self.length / 4) }
    }

    /// The first byte of `count` values.
    fn span<T>(&self, first: usize, count: usize) -> usize {
        let inside = first
            .checked_add(count)
            .and_then(|end| end.checked_mul(size_of::<T>()))
            .is_some_and(|end| end <= self.length);
        assert!(
            inside,
            "{count} values from value {first} are not in a view of {} bytes",
            self.length
        );
        first * size_of::<T>()
    }
}

#[derive(Debug)]
pub struct Library {
    object: Object,
    device: Arc<Opened>,
}

impl Library {
    /// A kernel that runs in groups of `threads`, 32 to a SIMD group.
    pub fn pipeline(&self, name: &str, threads: usize) -> io::Result<Pipeline> {
        self.pipeline_with(name, &[], threads)
    }

    /// `pipeline` for a kernel whose function constants 0 and on take `values`.
    pub fn pipeline_with(
        &self,
        name: &str,
        values: &[u32],
        threads: usize,
    ) -> io::Result<Pipeline> {
        let mut error = Message::new();
        // SAFETY: both objects are live, and the name, the values and the message outlive the call.
        let raw = unsafe {
            lwie_qwen4_pipeline(
                self.device.device.0,
                self.object.0,
                name.as_ptr(),
                name.len(),
                threads,
                error.0.as_mut_ptr(),
                MESSAGE,
                values.as_ptr(),
                values.len(),
            )
        };
        Ok(Pipeline {
            object: Object::new(raw, || format!("Kernel {name}: {}", error.text()))?,
            threads,
            name: name.into(),
        })
    }

    /// The bytes of a file that holds the device's code of a kernel. The file has parts
    /// of its own, so only the difference between two kernels says how large they are.
    pub fn code_bytes(&self, name: &str, values: &[u32]) -> io::Result<u64> {
        let mut error = Message::new();
        // SAFETY: both objects are live, and the name, the values and the message outlive the call.
        let bytes = unsafe {
            lwie_qwen4_code_bytes(
                self.device.device.0,
                self.object.0,
                name.as_ptr(),
                name.len(),
                error.0.as_mut_ptr(),
                MESSAGE,
                values.as_ptr(),
                values.len(),
            )
        };
        if bytes == 0 {
            Err(io::Error::other(format!("Kernel {name}: {}", error.text())))
        } else {
            Ok(bytes)
        }
    }
}

#[derive(Debug)]
pub struct Pipeline {
    object: Object,
    threads: usize,
    name: Arc<str>,
}

impl Pipeline {
    /// Threads of a group.
    pub fn threads(&self) -> usize {
        self.threads
    }
}

/// An encoder has to end before it goes away.
#[derive(Debug)]
struct Encoder(Object);

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the encoder is live and has not ended.
        unsafe { lwie_qwen4_end(self.0 .0) }
    }
}

/// A dispatch that a command holds back.
#[derive(Debug)]
struct Dispatch {
    pipeline: Raw,
    name: Arc<str>,
    threads: usize,
    bindings: Vec<Binding>,
    constants: Vec<u8>,
    groups: Binding,
    lines: usize,
}

/// Dispatches without a barrier between them.
#[derive(Debug)]
struct Group {
    block: usize,
    dispatches: Vec<Dispatch>,
}

/// How a command encodes the dispatches that it held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Played {
    pub order: Order,
    /// Puts a barrier after every dispatch, so that none runs beside another.
    pub apart: bool,
}

/// The kernel of a dispatch that `Command::play` encoded.
#[derive(Debug, Clone, PartialEq)]
pub struct Kernel {
    pipeline: Raw,
    /// Its name in the source, which kernels with other macros share.
    pub name: Arc<str>,
}

/// Dispatches that go to the device together. Without a barrier between them
/// they may run at the same time. A command that is dropped does not run.
#[derive(Debug)]
pub struct Command {
    encoder: Encoder,
    command: Object,
    device: Arc<Opened>,
    dispatches: usize,
    barriers: usize,
    /// What the command does, for a profile.
    stage: &'static str,
    /// Whether `barrier` does anything.
    waits: bool,
    /// The dispatches since `hold`, in groups with a barrier between them.
    held: Option<Vec<Group>>,
    /// `joined` of the addressed buffers when the command last named them.
    named: u64,
    /// An encoder belongs to one thread at a time.
    thread: PhantomData<Raw>,
}

impl Command {
    /// Runs `groups` groups of the kernel. The views take the kernel's buffer
    /// places from 0 on, and `constants` the place after them if there are any.
    /// Panics on more views or constants than Metal takes.
    pub fn dispatch<T: Plain>(
        &mut self,
        pipeline: &Pipeline,
        views: &[&View],
        constants: &[T],
        groups: usize,
    ) {
        self.dispatch_grid(pipeline, views, constants, [groups, 1]);
    }

    /// `dispatch` for a kernel that reads its place in columns and rows of groups.
    pub fn dispatch_grid<T: Plain>(
        &mut self,
        pipeline: &Pipeline,
        views: &[&View],
        constants: &[T],
        [columns, rows]: [usize; 2],
    ) {
        assert!(columns > 0 && rows > 0, "Metal does not take this dispatch");
        self.encode(
            pipeline,
            views,
            constants,
            Binding {
                buffer: ptr::null(),
                offset: columns,
            },
            rows,
        );
    }

    /// As `dispatch`, with the number of groups that the device finds in `groups`
    /// when the dispatch starts: three u32, of which the last two are one. The
    /// first may be zero.
    pub fn dispatch_indirect<T: Plain>(
        &mut self,
        pipeline: &Pipeline,
        views: &[&View],
        constants: &[T],
        groups: &View,
    ) {
        assert!(
            groups.length >= 12 && groups.offset.is_multiple_of(4),
            "Metal does not take this dispatch"
        );
        self.encode(
            pipeline,
            views,
            constants,
            Binding {
                buffer: groups.buffer.0.object.0,
                offset: groups.offset,
            },
            1,
        );
    }

    fn encode<T: Plain>(
        &mut self,
        pipeline: &Pipeline,
        views: &[&View],
        constants: &[T],
        groups: Binding,
        lines: usize,
    ) {
        let length = mem::size_of_val(constants);
        assert!(
            views.len() <= MAX_VIEWS && length <= MAX_CONSTANTS,
            "Metal does not take this dispatch"
        );
        let mut bindings = [Binding {
            buffer: ptr::null(),
            offset: 0,
        }; MAX_VIEWS];
        for (binding, view) in bindings.iter_mut().zip(views) {
            *binding = Binding {
                buffer: view.buffer.0.object.0,
                offset: view.offset,
            };
        }
        if let Some(held) = &mut self.held {
            held.last_mut()
                .expect("`hold` opens a group")
                .dispatches
                .push(Dispatch {
                    pipeline: pipeline.object.0,
                    name: pipeline.name.clone(),
                    threads: pipeline.threads,
                    groups,
                    lines,
                    bindings: bindings[..views.len()].to_vec(),
                    // SAFETY: a `Plain` value is its bytes.
                    constants: unsafe {
                        slice::from_raw_parts(constants.as_ptr().cast::<u8>(), length)
                    }
                    .to_vec(),
                });
            return;
        }
        self.name_addressed();
        self.dispatches += 1;
        // SAFETY: every object is live and each offset is inside its buffer. The
        // command keeps its own references, and Metal copies the constants.
        unsafe {
            lwie_qwen4_dispatch(
                self.encoder.0 .0,
                pipeline.object.0,
                bindings.as_ptr(),
                views.len(),
                constants.as_ptr().cast(),
                length,
                groups,
                pipeline.threads,
                lines,
            );
        }
    }

    /// Names the buffers that kernels reach by address, unless the queue has them all.
    fn name_addressed(&mut self) {
        if !self.device.attached.load(Ordering::Relaxed) {
            let addressed = self.device.addressed();
            if self.named != addressed.joined {
                self.named = addressed.joined;
                // SAFETY: a buffer leaves the list before it goes away, the lock
                // is held, and the command keeps its own references.
                unsafe {
                    lwie_qwen4_use_all(
                        self.encoder.0 .0,
                        addressed.buffers.as_ptr(),
                        addressed.buffers.len(),
                    )
                }
            }
        }
    }

    /// Everything after this waits for everything before it.
    pub fn barrier(&mut self) {
        if !self.waits {
            return;
        }
        if let Some(held) = &mut self.held {
            let block = held.last().expect("`hold` opens a group").block;
            held.push(Group {
                block,
                dispatches: Vec::new(),
            });
            return;
        }
        self.barriers += 1;
        // SAFETY: the encoder is live.
        unsafe { lwie_qwen4_barrier(self.encoder.0 .0) }
    }

    /// Says what the command does, for `Times::stage`.
    pub fn name(&mut self, stage: &'static str) {
        self.stage = stage;
    }

    /// Leaves out every later barrier. The outputs are then wrong. For measurements.
    pub fn without_barriers(&mut self) {
        self.waits = false;
    }

    /// Keeps the dispatches and barriers that follow, until `play` encodes them. For
    /// measurements.
    ///
    /// # Safety
    /// Until then every pipeline and buffer of these dispatches lives, and nothing
    /// writes the numbers of groups that they find in a buffer.
    pub unsafe fn hold(&mut self) {
        self.held = Some(vec![Group {
            block: 0,
            dispatches: Vec::new(),
        }]);
    }

    /// Starts the next block of the dispatches that the command holds.
    pub fn next_block(&mut self) {
        if let Some(held) = &mut self.held {
            let block = held.last().expect("`hold` opens a group").block + 1;
            held.push(Group {
                block,
                dispatches: Vec::new(),
            });
        }
    }

    /// Encodes what the command holds. In another order the outputs are wrong. Gives
    /// the kernels in the order in which they run.
    pub fn play(&mut self, played: Played) -> Vec<Kernel> {
        let mut groups = self.held.take().unwrap_or_default();
        if played.apart {
            groups = groups
                .into_iter()
                .flat_map(|Group { block, dispatches }| {
                    dispatches.into_iter().map(move |one| Group {
                        block,
                        dispatches: vec![one],
                    })
                })
                .collect();
        }
        groups.retain(|group| !group.dispatches.is_empty());
        let kernels: Vec<(usize, Vec<Raw>)> = groups
            .iter()
            .map(|group| {
                (
                    group.block,
                    group.dispatches.iter().map(|one| one.pipeline).collect(),
                )
            })
            .collect();
        let mut ran = Vec::new();
        for (place, index) in played.order.arrange(&kernels).into_iter().enumerate() {
            if place > 0 {
                self.barrier();
            }
            for one in &groups[index].dispatches {
                self.name_addressed();
                self.dispatches += 1;
                // SAFETY: `hold` says that every object lives, and `encode` checked the rest.
                unsafe {
                    lwie_qwen4_dispatch(
                        self.encoder.0 .0,
                        one.pipeline,
                        one.bindings.as_ptr(),
                        one.bindings.len(),
                        one.constants.as_ptr(),
                        one.constants.len(),
                        one.groups,
                        one.threads,
                        one.lines,
                    );
                }
                ran.push(Kernel {
                    pipeline: one.pipeline,
                    name: one.name.clone(),
                });
            }
        }
        ran
    }

    pub fn commit(self) -> Running {
        self.end(None)
    }

    /// Commits, and gives the event `value` once the device has run the command.
    pub fn commit_and_signal(self, event: &Event, value: u64) -> Running {
        self.end(Some((event, value)))
    }

    fn end(self, signal: Option<(&Event, u64)>) -> Running {
        let Self {
            encoder,
            command,
            device,
            dispatches,
            barriers,
            stage,
            ..
        } = self;
        drop(encoder);
        if let Some((event, value)) = signal {
            // SAFETY: both objects are live, and the encoder has ended.
            unsafe { lwie_qwen4_signal(command.0, event.0 .0, value) };
        }
        let committed = now();
        device.keeper.use_now();
        // SAFETY: the encoder has ended, and this is the only commit.
        unsafe { lwie_qwen4_commit(command.0) };
        Running {
            command,
            committed,
            dispatches,
            barriers,
            stage,
            _device: device,
        }
    }
}

/// A value that commands raise as they end. The host can read it at any time.
#[derive(Debug)]
pub struct Event(Object);

impl Event {
    pub fn value(&self) -> u64 {
        // SAFETY: the event is live.
        unsafe { lwie_qwen4_event_value(self.0 .0) }
    }
}

/// When a command ran on the device, in seconds of the host's clock, and what it held.
#[derive(Debug, Clone, Copy)]
pub struct Times {
    pub start: f64,
    pub end: f64,
    /// When the host committed it, and when Metal began and ended to schedule it.
    pub committed: f64,
    pub scheduling: f64,
    pub scheduled: f64,
    pub dispatches: usize,
    pub barriers: usize,
    /// The name that `Command::name` gave it.
    pub stage: &'static str,
}

impl Times {
    pub fn length(&self) -> Duration {
        Duration::from_secs_f64((self.end - self.start).max(0.0))
    }
}

/// A committed command. It runs to its end even if nobody waits for it.
#[derive(Debug)]
pub struct Running {
    command: Object,
    committed: f64,
    dispatches: usize,
    barriers: usize,
    stage: &'static str,
    _device: Arc<Opened>,
}

impl Running {
    /// Whether the command has run or failed.
    pub fn ended(&self) -> bool {
        // SAFETY: the command is live.
        unsafe { lwie_qwen4_ended(self.command.0) }
    }

    pub fn wait(self) -> io::Result<Times> {
        let mut times = Times {
            start: 0.0,
            end: 0.0,
            committed: self.committed,
            scheduling: 0.0,
            scheduled: 0.0,
            dispatches: self.dispatches,
            barriers: self.barriers,
            stage: self.stage,
        };
        let mut error = Message::new();
        // SAFETY: the command is committed, and the places outlive the call.
        let completed = unsafe {
            lwie_qwen4_wait(
                self.command.0,
                &mut times.start,
                &mut times.end,
                error.0.as_mut_ptr(),
                MESSAGE,
            )
        };
        // SAFETY: the command has ended, and the places outlive the call.
        unsafe {
            lwie_qwen4_scheduling(self.command.0, &mut times.scheduling, &mut times.scheduled)
        };
        if completed {
            Ok(times)
        } else {
            Err(io::Error::other(format!(
                "Metal command failed: {}",
                error.text()
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nothing may keep memory resident for a model that is gone.
    #[test]
    fn the_requests_for_residency_end_with_the_device() {
        let device = Device::open().unwrap();
        let buffer = device.buffer(1 << 20).unwrap();
        let weak = Arc::downgrade(&device.0);
        let keeper = thread::spawn({
            let weak = weak.clone();
            move || keep_resident(&weak)
        });
        drop(device);
        // The buffer still needs its device.
        thread::sleep(BEAT / 5);
        assert!(!keeper.is_finished());
        drop(buffer);
        thread::sleep(2 * BEAT);
        assert!(keeper.is_finished() && weak.strong_count() == 0);
    }
}
