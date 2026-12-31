//! Keeps the memory of a session resident between its requests. Metal lets one
//! request for residency lapse after about two idle seconds, and then the next
//! command waits until everything that it binds is wired again.
use super::{lwie_metal_residency_request, OwnedMetal};
use std::{ffi::c_void, io, sync::{atomic::{AtomicU64, Ordering}, Arc, Mutex, OnceLock},
    thread::{self, JoinHandle}, time::{Duration, Instant}};

/// Between two requests for residency.
const BEAT: Duration = Duration::from_millis(500);
/// How long the memory stays resident after the last command.
const KEPT: Duration = Duration::from_secs(600);

/// Milliseconds from the first command of the process to the last one of any session.
static LAST_COMMAND: AtomicU64 = AtomicU64::new(0);

fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Note that a command begins.
pub(super) fn used() { LAST_COMMAND.store(now(), Ordering::Relaxed); }

/// Residency sets that a thread asks for until this drops.
pub(super) struct Kept {
    sets: Arc<Sets>,
    thread: Option<JoinHandle<()>>,
}

struct Sets {
    /// Empty once the thread must end.
    leases: Mutex<Vec<OwnedMetal>>,
}

// SAFETY: a lease owns a residency set, which any thread may use, and the lock lets one at
// a time do so.
unsafe impl Send for Sets {}
unsafe impl Sync for Sets {}

impl Kept {
    /// Keep the sets of `leases`, whose first request the caller has made.
    pub(super) fn new(leases: Vec<OwnedMetal>) -> io::Result<Self> {
        // Only while these two are measured.
        let or = |name, usual: Duration| std::env::var(name).ok().and_then(|ms| ms.parse().ok())
            .map_or(usual, Duration::from_millis);
        let (beat, kept) = (or("LWIE_RESIDENT_BEAT_MS", BEAT), or("LWIE_RESIDENT_KEPT_MS", KEPT));
        Self::with(leases, beat, kept, &LAST_COMMAND, |lease| unsafe { lwie_metal_residency_request(lease) })
    }

    fn with(leases: Vec<OwnedMetal>, beat: Duration, kept: Duration, last: &'static AtomicU64,
        ask: fn(*const c_void)) -> io::Result<Self>
    {
        last.store(now(), Ordering::Relaxed);
        let sets = Arc::new(Sets { leases: Mutex::new(leases) });
        let shared = Arc::clone(&sets);
        let thread = thread::Builder::new().name("lwie-residency".into()).spawn(move || loop {
            {
                let Ok(leases) = shared.leases.lock() else { return };
                if leases.is_empty() { return; }
                if now().saturating_sub(last.load(Ordering::Relaxed)) < kept.as_millis() as u64 {
                    for lease in leases.iter() { ask(lease.0); }
                }
            }
            thread::park_timeout(beat);
        })?;
        Ok(Self { sets, thread: Some(thread) })
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        // The leases leave the queue here, before the session drops its buffers.
        if let Ok(mut leases) = self.sets.leases.lock() { leases.clear(); }
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static LAST: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);

    fn asked() -> u64 { ASKED.load(Ordering::Relaxed) }

    /// Wait until the thread has asked more than `count` times.
    fn wait_past(count: u64) {
        let begin = Instant::now();
        while asked() <= count {
            assert!(begin.elapsed() < Duration::from_secs(10), "The thread doesn't ask");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn it_asks_while_commands_come_and_stops_after_them() {
        let lease = vec![OwnedMetal(std::ptr::null())];
        let kept = Kept::with(lease, Duration::from_millis(1), Duration::from_secs(1), &LAST, |_| {
            ASKED.fetch_add(1, Ordering::Relaxed);
        }).unwrap();
        wait_past(2);
        // No command comes, so the memory may go.
        thread::sleep(Duration::from_millis(1_500));
        let stopped = asked();
        thread::sleep(Duration::from_millis(100));
        assert_eq!(asked(), stopped);
        LAST.store(now(), Ordering::Relaxed);
        wait_past(stopped);
        drop(kept);
        let ended = asked();
        thread::sleep(Duration::from_millis(20));
        assert_eq!(asked(), ended);
    }
}
