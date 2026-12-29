//! Asks the [fan helper](../../fan/README.md) for the maximum while the model works.
//!
//! The connection is the request, so the helper gives the fan back when it closes, however
//! this process ends. Without the helper everything else works as it does with it.
use crate::Shared;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, ErrorKind};
use std::os::unix::fs::MetadataExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Between two looks at the work and the policy.
const LOOK: Duration = Duration::from_millis(250);
/// Between two tries to reach the helper, in looks.
const PATIENCE: u32 = 8;
/// How long the fan stays at its maximum after a reply. The requests of a conversation
/// follow one another within it, and the next one starts on a cooler chip.
const AFTER: Duration = Duration::from_secs(120);

/// When the model works.
#[derive(Default)]
pub struct Work(Mutex<Span>);

#[derive(Default, Clone, Copy)]
enum Span {
    #[default]
    Never,
    Now,
    Since(Instant),
}

/// Lasts as long as one request runs.
pub struct Running<'a>(&'a Work);

impl Work {
    pub fn start(&self) -> Running<'_> {
        *self.0.lock().unwrap() = Span::Now;
        Running(self)
    }

    fn is_warm(&self, after: Duration) -> bool {
        match *self.0.lock().unwrap() {
            Span::Never => false,
            Span::Now => true,
            Span::Since(end) => end.elapsed() < after,
        }
    }
}

impl Drop for Running<'_> {
    fn drop(&mut self) {
        *self.0 .0.lock().unwrap() = Span::Since(Instant::now());
    }
}

/// Where the helper listens, or `None` where there can be none. The variable is for tests.
fn socket() -> Option<PathBuf> {
    let own = std::env::var_os("LWIE_FAN_SOCKET").map(PathBuf::from);
    own.or_else(|| cfg!(target_os = "macos").then(|| lwie_fan::SOCKET.into()))
}

pub fn start(shared: Shared) {
    if let Some(path) = socket() {
        let thread = std::thread::Builder::new().name("lwie-fan".into());
        // Without the thread the fan stays with the system.
        let _ = thread.spawn(move || watch(&shared, &path));
    }
}

/// What the helper answered last, and the connection that holds the fan.
struct Hold {
    reader: BufReader<UnixStream>,
    line: Vec<u8>,
}

impl Hold {
    fn new(path: &PathBuf) -> Result<Self, Value> {
        let failed = |reason: String| json!({"state":"free","reason":reason});
        let stream = UnixStream::connect(path).map_err(|e| match e.kind() {
            ErrorKind::NotFound => missing(),
            _ => failed(format!("The fan helper does not answer: {e}")),
        })?;
        let timeout = stream.set_read_timeout(Some(LOOK));
        timeout.map_err(|e| failed(e.to_string()))?;
        Ok(Self {
            reader: BufReader::new(stream),
            line: Vec::new(),
        })
    }

    /// The next state, or `None` if there is none yet. An error ends the hold.
    fn next(&mut self) -> std::io::Result<Option<Value>> {
        match self.reader.read_until(b'\n', &mut self.line) {
            Ok(_) if self.line.last() != Some(&b'\n') => Err(ErrorKind::UnexpectedEof.into()),
            Ok(_) => Ok(serde_json::from_slice(&std::mem::take(&mut self.line)).ok()),
            // A part of a line stays in `line`.
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => Ok(None),
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(None),
            Err(e) => Err(e),
        }
    }
}

fn watch(shared: &Shared, path: &PathBuf) {
    let mut hold: Option<Hold> = None;
    let mut pause = 0;
    // Why the last try got no fan. It stays in the status between requests, until another
    // helper takes the place of this one.
    let mut problem: Option<(Value, Option<Made>)> = None;
    while !shared.stopping() {
        let wanted = shared.policy.read().unwrap().config.fan.hold;
        // Without a model no request follows, so the fan goes back at once.
        let warm = shared.work.is_warm(AFTER) && shared.state.read().unwrap().model.is_some();
        if !(wanted && warm) {
            hold = None;
            let state = if !wanted {
                json!({"state":"off"})
            } else if !path.exists() {
                missing()
            } else {
                problem.take_if(|(_, made)| *made != self::made(path));
                let state = problem.as_ref().map(|(state, _)| state.clone());
                state.unwrap_or(json!({"state":"free"}))
            };
            tell(shared, state);
            std::thread::sleep(LOOK);
            pause = 0;
            continue;
        }
        let Some(own) = &mut hold else {
            if pause == 0 {
                match Hold::new(path) {
                    Ok(own) => hold = Some(own),
                    Err(state) => {
                        tell(shared, state.clone());
                        problem = Some((state, made(path)));
                    }
                }
                pause = PATIENCE;
            } else {
                pause -= 1;
                std::thread::sleep(LOOK);
            }
            continue;
        };
        match own.next() {
            Ok(Some(state)) => {
                let reason = state["reason"].is_string();
                problem = reason.then(|| (state.clone(), made(path)));
                tell(shared, state);
            }
            Ok(None) => (),
            Err(_) => {
                hold = None;
                pause = PATIENCE;
                match &problem {
                    // It said so and closed the connection. It needs a new installation, so
                    // there is no hurry.
                    Some((state, _)) if state["state"] == "refused" => pause = 15 * PATIENCE,
                    _ => tell(
                        shared,
                        json!({"state":"free","reason":"The fan helper ended"}),
                    ),
                }
            }
        }
    }
}

/// The file of the socket and when it was made. Each helper makes its own.
type Made = (u64, i64, i64);

fn made(path: &PathBuf) -> Option<Made> {
    let file = std::fs::metadata(path).ok()?;
    Some((file.ino(), file.ctime(), file.ctime_nsec()))
}

fn missing() -> Value {
    json!({"state":"free","reason":"The fan helper is not installed"})
}

/// Keeps the state for `status`, and logs a new one.
fn tell(shared: &Shared, new: Value) {
    if shared.state.read().unwrap().fan == new {
        return;
    }
    let mut state = shared.state.write().unwrap();
    let quiet = state.fan.is_null() && new["reason"].is_null() && new["state"] != "held";
    state.fan = new;
    let line = lwie_fan::describe(&state.fan);
    drop(state);
    if !quiet {
        shared.log(line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_lasts_from_a_request_until_a_while_after_it() {
        let (work, long) = (Work::default(), Duration::from_secs(60));
        assert!(!work.is_warm(long));
        let running = work.start();
        assert!(work.is_warm(Duration::ZERO));
        drop(running);
        assert!(work.is_warm(long) && !work.is_warm(Duration::ZERO));
    }
}
