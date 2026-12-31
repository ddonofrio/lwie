//! Keeps the memory of a session resident between its requests. Metal lets a request for
//! residency lapse after one to two idle seconds, and then the next command waits until all
//! that it binds is wired again.
use super::OwnedMetal;
use std::{ops::Deref, sync::{atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst}, Arc, Mutex, OnceLock},
    thread::Thread, time::Instant};

/// Milliseconds since the first call in this process.
fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// The command queue of a session, which knows when it was last in use.
pub(super) struct Queue {
    metal: OwnedMetal,
    usage: Arc<Usage>,
}

#[derive(Default)]
struct Usage {
    /// Commands between their first dispatch and their end.
    commands: AtomicUsize,
    /// When a request arrived or a command began or ended, by [`now`].
    last: AtomicU64,
    /// Whether the thread of [`Kept`] sleeps until the next use.
    resting: AtomicBool,
    thread: Mutex<Option<Thread>>,
}

impl Usage {
    fn note(&self) {
        self.last.store(now(), SeqCst);
        // Usually one load. The thread reads `last` again after it sets the flag.
        if self.resting.load(SeqCst) && self.resting.swap(false, SeqCst) { self.wake(); }
    }

    fn wake(&self) {
        if let Some(thread) = self.thread.lock().ok().as_deref().and_then(Option::as_ref) { thread.unpark(); }
    }
}

impl Queue {
    pub(super) fn new(metal: OwnedMetal) -> Self { Self { metal, usage: Arc::default() } }

    /// Note that a request arrived, before its first command.
    #[cfg_attr(not(all(feature = "prefill-blocked", feature = "speculative")), allow(dead_code))]
    pub(super) fn arrive(&self) { self.usage.note(); }

    /// Note a command until the result drops.
    pub(super) fn command(&self) -> Command {
        self.usage.commands.fetch_add(1, SeqCst);
        self.usage.note();
        Command(Arc::clone(&self.usage))
    }
}

impl Deref for Queue {
    type Target = OwnedMetal;
    fn deref(&self) -> &OwnedMetal { &self.metal }
}

/// A command of a session, from its first dispatch to its end.
pub(super) struct Command(Arc<Usage>);

impl Drop for Command {
    fn drop(&mut self) {
        self.0.note();
        self.0.commands.fetch_sub(1, SeqCst);
    }
}

#[cfg(all(feature = "prefill-blocked", feature = "speculative"))]
pub(super) use beat::Kept;

#[cfg(all(feature = "prefill-blocked", feature = "speculative"))]
mod beat {
    use super::{super::lwie_metal_residency_request, now, OwnedMetal, Queue, SeqCst, Usage};
    use std::{ffi::c_void, io, sync::{Arc, Mutex}, thread::{self, JoinHandle}, time::Duration};

    /// Between two requests for residency, half of the shortest time that one was seen to last.
    const BEAT: Duration = Duration::from_millis(500);
    /// How long the memory stays resident after the last use.
    const WINDOW: Duration = Duration::from_secs(600);
    /// Seconds in place of [`WINDOW`]. Zero lets the memory go after every request.
    const VARIABLE: &str = "LWIE_KEEP_RESIDENT_SECONDS";

    /// The residency sets of a session, and the thread that asks for them until this drops.
    pub(in super::super) struct Kept {
        /// Empty once the thread must end.
        sets: Arc<Sets>,
        usage: Arc<Usage>,
        thread: Option<JoinHandle<()>>,
    }

    struct Sets(Mutex<Vec<OwnedMetal>>);

    // SAFETY: a lease owns a residency set, which any thread may use, and the lock lets one at
    // a time do so.
    unsafe impl Send for Sets {}
    unsafe impl Sync for Sets {}

    /// The window of the environment, or the usual one.
    pub(in super::super) fn window() -> io::Result<Duration> {
        std::env::var(VARIABLE).map_or(Ok(WINDOW), |seconds| seconds.parse().map(Duration::from_secs)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("{VARIABLE} takes whole seconds, not {seconds:?}"))))
    }

    impl Kept {
        /// Keep the sets of `leases`, whose first request the caller has made, while `queue` is in use.
        pub(in super::super) fn new(leases: Vec<OwnedMetal>, queue: &Queue) -> io::Result<Self> {
            // SAFETY: the leases live until `drop` has the lock.
            Self::with(leases, queue, BEAT, window()?, |lease| unsafe { lwie_metal_residency_request(lease) })
        }

        pub(super) fn with(leases: Vec<OwnedMetal>, queue: &Queue, beat: Duration, window: Duration,
            ask: impl Fn(*const c_void) + Send + 'static) -> io::Result<Self>
        {
            let (sets, usage) = (Arc::new(Sets(Mutex::new(leases))), Arc::clone(&queue.usage));
            usage.note();
            let shared = (Arc::clone(&sets), Arc::clone(&usage));
            let thread = thread::Builder::new().name("lwie-residency".into()).spawn(move || {
                let (sets, usage) = shared;
                let idle = || now().saturating_sub(usage.last.load(SeqCst)) >= window.as_millis() as u64;
                loop {
                    let rests = idle();
                    {
                        let Ok(leases) = sets.0.lock() else { return };
                        if leases.is_empty() { return; }
                        // A command keeps what it binds.
                        if !rests && usage.commands.load(SeqCst) == 0 {
                            for lease in leases.iter() { ask(lease.0); }
                        }
                    }
                    if !rests { thread::park_timeout(beat); continue; }
                    usage.resting.store(true, SeqCst);
                    // A use between the two looks found no flag.
                    if idle() { thread::park(); }
                    usage.resting.store(false, SeqCst);
                }
            })?;
            if let Ok(mut place) = usage.thread.lock() { *place = Some(thread.thread().clone()); }
            Ok(Self { sets, usage, thread: Some(thread) })
        }
    }

    impl Drop for Kept {
        fn drop(&mut self) {
            // The sets leave the queue here, before the session drops its buffers.
            if let Ok(mut leases) = self.sets.0.lock() { leases.clear(); }
            if let Ok(mut place) = self.usage.thread.lock() { *place = None; }
            if let Some(thread) = self.thread.take() {
                thread.thread().unpark();
                let _ = thread.join();
            }
        }
    }
}

#[cfg(all(test, feature = "prefill-blocked", feature = "speculative"))]
mod tests {
    use super::*;
    use std::{thread::sleep, time::Duration};

    const MS: Duration = Duration::from_millis(1);

    fn kept(window: Duration) -> (Queue, Kept, Arc<AtomicU64>) {
        let (queue, asked) = (Queue::new(OwnedMetal(std::ptr::null())), Arc::new(AtomicU64::new(0)));
        let count = Arc::clone(&asked);
        let kept = Kept::with(vec![OwnedMetal(std::ptr::null())], &queue, MS, window, move |_| { count.fetch_add(1, SeqCst); });
        (queue, kept.unwrap(), asked)
    }

    /// Wait until the thread has asked more than `count` times.
    fn wait_past(asked: &AtomicU64, count: u64) {
        let begin = Instant::now();
        while asked.load(SeqCst) <= count {
            assert!(begin.elapsed() < Duration::from_secs(10), "The thread doesn't ask");
            sleep(MS);
        }
    }

    /// How often the thread asks in 50 ms, after it has had time to see the last change.
    fn asks(asked: &AtomicU64) -> u64 {
        sleep(50 * MS);
        let before = asked.load(SeqCst);
        sleep(50 * MS);
        asked.load(SeqCst) - before
    }

    #[test]
    fn it_asks_while_the_session_is_in_use_and_again_from_the_next_request() {
        let (queue, kept, asked) = kept(300 * MS);
        wait_past(&asked, 2);
        sleep(600 * MS);
        assert_eq!(asks(&asked), 0);
        for _ in 0..3 {
            let before = asked.load(SeqCst);
            queue.arrive();
            wait_past(&asked, before);
        }
        drop(kept);
        assert_eq!(asks(&asked), 0);
        // The queue outlives the thread.
        queue.arrive();
    }

    #[test]
    fn it_skips_its_beat_during_a_command() {
        let (queue, _kept, asked) = kept(Duration::from_secs(60));
        let command = queue.command();
        assert_eq!(asks(&asked), 0);
        drop(command);
        assert!(asks(&asked) > 0);
    }

    #[test]
    fn a_window_of_zero_never_asks_and_a_drop_wakes_a_resting_thread() {
        let (queue, kept, asked) = kept(Duration::ZERO);
        for _ in 0..100 { queue.arrive(); }
        assert_eq!((asks(&asked), asked.load(SeqCst)), (0, 0));
        drop(kept);
    }
}
