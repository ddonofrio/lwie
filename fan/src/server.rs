//! Who can ask for the fans. A connection is the whole request: the fans are held while it
//! is open, and nothing that a client sends is read as a command.

use crate::{Fans, Keeper, Moment, Result};
use serde_json::{json, Value};
use std::io::{ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// More clients than one user has services.
const MOST_CLIENTS: usize = 8;

/// Listens at `path` for the user `owner` alone.
pub fn open(path: &Path, owner: u32) -> Result<UnixListener> {
    let failed = |e: std::io::Error| format!("{}: {e}", path.display());
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(failed(e)),
        _ => (),
    }
    let listener = UnixListener::bind(path).map_err(failed)?;
    std::fs::set_permissions(path, PermissionsExt::from_mode(0o600)).map_err(failed)?;
    std::os::unix::fs::chown(path, Some(owner), None).map_err(failed)?;
    listener.set_nonblocking(true).map_err(failed)?;
    Ok(listener)
}

/// Serves until `stop`, and gives the fans back. `admit` refuses a client with a reason,
/// `machine` gives the battery and sleep of a [`Moment`], and `log` gets each new state.
pub fn serve<F: Fans>(
    listener: &UnixListener,
    keeper: &mut Keeper<F>,
    admit: impl Fn(&UnixStream) -> Result<()>,
    mut machine: impl FnMut() -> Moment,
    log: impl Fn(&str),
    stop: &AtomicBool,
) {
    // Each with the last state that it was told.
    let mut clients: Vec<(UnixStream, Value)> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        wait(listener, &clients);
        clients.retain_mut(|(client, _)| is_open(client));
        while let Ok((mut client, _)) = listener.accept() {
            let admitted = client
                .set_nonblocking(true)
                .map_err(|e| e.to_string())
                .and_then(|()| match clients.len() {
                    MOST_CLIENTS => Err("Too many clients hold the fan".into()),
                    _ => admit(&client),
                });
            match admitted {
                Ok(()) => {
                    // The answer follows with the state after this client.
                    clients.push((client, Value::Null));
                    log("A client asks for the fan");
                }
                Err(reason) => {
                    let _ = say(&mut client, &json!({"state":"refused","reason":reason}));
                    log(&format!("Refused a client: {reason}"));
                }
            }
        }
        let now = Moment {
            holders: clients.len(),
            ..machine()
        };
        if keeper.check(now) {
            log(&keeper.state().to_string());
        }
        let state = keeper.state();
        clients.retain_mut(|(client, told)| {
            let news = *told != state;
            told.clone_from(&state);
            !news || say(client, &state).is_ok()
        });
    }
    drop(clients);
    keeper.check(Moment::default());
}

/// Waits for a client that comes or goes, or for the next check.
fn wait(listener: &UnixListener, clients: &[(UnixStream, Value)]) {
    let files = std::iter::once(listener.as_raw_fd())
        .chain(clients.iter().map(|(client, _)| client.as_raw_fd()));
    let mut files: Vec<_> = files
        .map(|fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        })
        .collect();
    let time = Duration::from_secs(1).as_millis() as i32;
    // SAFETY: the array lives through the call, and its files stay open in the caller.
    unsafe { libc::poll(files.as_mut_ptr(), files.len() as libc::nfds_t, time) };
}

/// Whether the client is still there. What it sends is thrown away.
fn is_open(client: &mut UnixStream) -> bool {
    let mut bytes = [0; 256];
    match client.read(&mut bytes) {
        Ok(0) => false,
        // One that talks without end has no business here.
        Ok(count) => count < bytes.len(),
        Err(e) => matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
    }
}

/// One line. A client that never reads fills its buffer and is dropped.
fn say(client: &mut UnixStream, state: &Value) -> std::io::Result<()> {
    client.write_all(format!("{state}\n").as_bytes())
}
