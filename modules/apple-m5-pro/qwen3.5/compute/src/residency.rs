//! Keeps the memory of a session resident between its requests. Metal lets a request for
//! residency lapse after one to two idle seconds, and then the next command waits until all
//! that it binds is wired again.
use super::OwnedMetal;
use std::{ops::Deref, sync::{atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst}, Arc, Mutex, OnceLock},
    thread::Thread, time::Instant};

/// Milliseconds since the first call in this process, plus one.
fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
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
    /// When a request arrived or a command began or ended, by [`now`]. Zero stands for never.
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
pub(super) use beat::{window, Kept};

#[cfg(all(feature = "prefill-blocked", feature = "speculative"))]
mod beat {
    use super::{super::lwie_metal_residency_request, now, OwnedMetal, Queue, SeqCst, Usage};
    use std::{ffi::c_void, io, sync::{Arc, Mutex}, thread::{self, JoinHandle}, time::Duration};

    /// Between two requests for residency, half of the shortest time that one was seen to last.
    const BEAT: Duration = Duration::from_millis(500);
    /// How long the memory stays resident after the last use: until the model unloads.
    pub(super) const WINDOW: Duration = Duration::from_millis(u64::MAX);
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
        /// Keep the sets of `leases` from the next use of `queue` until `window` after the last
        /// one. A model that has served nothing holds no more for it. Without a thread the
        /// leases come back.
        pub(in super::super) fn new(leases: Vec<OwnedMetal>, queue: &Queue, window: Duration) -> Result<Self, Vec<OwnedMetal>> {
            // SAFETY: the leases live until `drop` has the lock.
            Self::with(leases, queue, BEAT, window, |lease| unsafe { lwie_metal_residency_request(lease) })
        }

        pub(super) fn with(leases: Vec<OwnedMetal>, queue: &Queue, beat: Duration, window: Duration,
            ask: impl Fn(*const c_void) + Send + 'static) -> Result<Self, Vec<OwnedMetal>>
        {
            let (sets, usage) = (Arc::new(Sets(Mutex::new(leases))), Arc::clone(&queue.usage));
            // What the load ran is no use.
            usage.last.store(0, SeqCst);
            let shared = (Arc::clone(&sets), Arc::clone(&usage));
            let spawned = thread::Builder::new().name("lwie-residency".into()).spawn(move || {
                let (sets, usage) = shared;
                let idle = |time: Duration| {
                    let last = usage.last.load(SeqCst);
                    last == 0 || now().saturating_sub(last) >= time.as_millis() as u64
                };
                // A request may come before the first look.
                let mut woken = true;
                loop {
                    let rests = idle(window);
                    {
                        let Ok(leases) = sets.0.lock() else { return };
                        if leases.is_empty() { return; }
                        // Commands keep what they bind, so a reply never meets a request of this
                        // thread. The first one comes at most a beat and a half after the last command.
                        if !rests && usage.commands.load(SeqCst) == 0 && (woken || idle(beat / 2)) {
                            for lease in leases.iter() { ask(lease.0); }
                        }
                    }
                    woken = false;
                    if !rests { thread::park_timeout(beat); continue; }
                    usage.resting.store(true, SeqCst);
                    // A use between the two looks found no flag.
                    if idle(window) { thread::park(); }
                    usage.resting.store(false, SeqCst);
                    woken = true;
                }
            });
            let Ok(thread) = spawned else {
                return Err(sets.0.lock().map(|mut leases| std::mem::take(&mut *leases)).unwrap_or_default());
            };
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

    fn kept(beat: Duration, window: Duration) -> (Queue, Kept, Arc<AtomicU64>) {
        keep(Queue::new(OwnedMetal(std::ptr::null())), beat, window)
    }

    fn keep(queue: Queue, beat: Duration, window: Duration) -> (Queue, Kept, Arc<AtomicU64>) {
        let asked = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&asked);
        let kept = Kept::with(vec![OwnedMetal(std::ptr::null())], &queue, beat, window, move |_| { count.fetch_add(1, SeqCst); });
        (queue, kept.ok().unwrap(), asked)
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
    fn it_first_asks_when_a_request_comes() {
        let queue = Queue::new(OwnedMetal(std::ptr::null()));
        drop(queue.command());
        let (queue, _kept, asked) = keep(queue, MS, beat::WINDOW);
        assert_eq!((asks(&asked), asked.load(SeqCst)), (0, 0));
        queue.arrive();
        wait_past(&asked, 2);
    }

    #[test]
    fn it_asks_while_the_session_is_in_use_and_again_from_the_next_request() {
        let (queue, kept, asked) = kept(MS, 300 * MS);
        queue.arrive();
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
    fn a_request_after_a_rest_brings_the_memory_back_without_a_quiet_time() {
        let (queue, _kept, asked) = kept(300 * MS, 20 * MS);
        queue.arrive();
        wait_past(&asked, 0);
        sleep(600 * MS);
        let before = asked.load(SeqCst);
        // The thread rests again before a quiet time of 150 ms has passed.
        queue.arrive();
        wait_past(&asked, before);
    }

    #[test]
    fn it_skips_its_beat_between_the_commands_of_a_reply() {
        let (queue, _kept, asked) = kept(Duration::from_secs(1), Duration::from_secs(60));
        queue.arrive();
        wait_past(&asked, 0);
        let before = asked.load(SeqCst);
        let begin = Instant::now();
        while begin.elapsed() < Duration::from_millis(1_500) {
            drop(queue.command());
            sleep(MS);
        }
        assert_eq!(asked.load(SeqCst), before);
        wait_past(&asked, before);
    }

    #[test]
    fn it_skips_its_beat_during_a_command() {
        let (queue, _kept, asked) = kept(MS, Duration::from_secs(60));
        let command = queue.command();
        assert_eq!(asks(&asked), 0);
        drop(command);
        assert!(asks(&asked) > 0);
    }

    #[test]
    fn a_window_of_zero_never_asks_and_a_drop_wakes_a_resting_thread() {
        let (queue, kept, asked) = kept(MS, Duration::ZERO);
        for _ in 0..100 { queue.arrive(); }
        assert_eq!((asks(&asked), asked.load(SeqCst)), (0, 0));
        drop(kept);
    }
}
