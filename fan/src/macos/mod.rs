//! The parts that only a Mac has.

mod caller;
mod install;
mod power;
mod smc;

use lwie_fan::{open, serve, Fans, Keeper, Moment, Result, SOCKET};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// Of one run. Nobody reads more, and nothing else limits the file.
const MOST_LINES: u32 = 10_000;

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn stop(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

pub fn run() -> Result<()> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words[..] {
        ["read"] => read(),
        ["install", lwied] => install::install(Path::new(lwied)),
        ["remove"] => install::remove(),
        ["serve"] => run_helper(),
        _ => Err("Use: read, install PATH_OF_LWIED, or remove. launchd runs serve".into()),
    }
}

/// Shows the fans and changes nothing. It needs no right.
fn read() -> Result<()> {
    let mut fans = smc::Smc::open()?;
    for fan in 0..fans.count() {
        let own = fans.read(fan)?;
        let who = if own.manual { "a program" } else { "macOS" };
        println!(
            "Fan {fan}: {:.0} of {:.0} rpm, set by {who} (mode {}, target {:.0})",
            fans.speed(fan)?,
            own.most,
            fans.mode(fan)?,
            own.target
        );
    }
    Ok(())
}

fn run_helper() -> Result<()> {
    install::trim_log();
    let handler = stop as extern "C" fn(libc::c_int) as libc::sighandler_t;
    for signal in [libc::SIGTERM, libc::SIGINT] {
        // SAFETY: the handler only stores to an atomic.
        unsafe { libc::signal(signal, handler) };
    }
    let mut keeper = Keeper::new(smc::Smc::open()?, install::marker());
    // Only after the keeper gave back what an earlier helper left.
    let allowed = install::Allowed::read()?;
    let listener = open(Path::new(SOCKET), allowed.user)?;
    let mut asleep = power::asleep();
    let machine = || {
        let before = std::mem::replace(&mut asleep, power::asleep());
        Moment {
            holders: 0,
            on_battery: power::on_battery(),
            slept: asleep.saturating_sub(before).as_secs() >= 1,
        }
    };
    let lines = std::cell::Cell::new(0);
    let log = |line: &str| {
        lines.set(lines.get() + 1);
        if lines.get() <= MOST_LINES {
            eprintln!("{line}");
        }
    };
    let admit = |client: &_| caller::check(client, &allowed);
    serve(&listener, &mut keeper, admit, machine, log, &STOP);
    let _ = std::fs::remove_file(SOCKET);
    Ok(())
}
