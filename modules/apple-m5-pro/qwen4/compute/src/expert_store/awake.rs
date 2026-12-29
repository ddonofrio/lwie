//! Keeps the SSD from resting while a reply runs.
//!
//! A read that comes after a pause takes longer, already after 0.3 ms, and a pass
//! waits for each missing expert. One small read every so often takes that time
//! away. QWEN4-57 has the measurements.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Between two passes of a reply the draft runs and the host chooses tokens. The
/// reads go on for this long after a pass, and then the thread sleeps.
const LINGER: Duration = Duration::from_millis(20);

/// A thread that reads one page every so often while somebody holds it.
pub struct KeepAwake {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
    reads: AtomicU64,
}

#[derive(Default)]
struct State {
    held: usize,
    /// When the last one let go.
    left: Option<Instant>,
    stopping: bool,
}

/// While this lives, the reads go on.
pub struct Held(Arc<Shared>);

impl KeepAwake {
    /// `read` gets the count of the reads before it. A read that fails ends the
    /// thread, and the SSD then rests as without it.
    pub(super) fn new(
        every: Duration,
        mut read: impl FnMut(u64) -> io::Result<()> + Send + 'static,
    ) -> io::Result<Self> {
        let shared = Arc::new(Shared::default());
        let own = shared.clone();
        let thread = std::thread::Builder::new()
            .name("lwie-ssd-awake".into())
            .spawn(move || {
                while own.wait() {
                    if read(own.reads.load(Ordering::Relaxed)).is_err() {
                        return;
                    }
                    own.reads.fetch_add(1, Ordering::Relaxed);
                    std::thread::sleep(every);
                }
            })?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    pub fn hold(&self) -> Held {
        self.shared.lock().held += 1;
        self.shared.changed.notify_one();
        Held(self.shared.clone())
    }

    /// The small reads so far.
    pub fn reads(&self) -> u64 {
        self.shared.reads.load(Ordering::Relaxed)
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        self.shared.lock().stopping = true;
        self.shared.changed.notify_one();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut state = self.0.lock();
        state.held -= 1;
        state.left = Some(Instant::now());
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Returns when a read is due, or false when the thread has to end.
    fn wait(&self) -> bool {
        let mut state = self.lock();
        while !state.stopping {
            if state.held > 0 || state.left.is_some_and(|left| left.elapsed() < LINGER) {
                return true;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        false
    }
}
