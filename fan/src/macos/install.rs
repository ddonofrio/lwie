//! Puts the helper where launchd starts it as root, and takes it away again.

use super::caller;
use lwie_fan::Result;
use serde_json::{json, Value};
use std::fs;
use std::io::{ErrorKind, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

const LABEL: &str = "io.github.ddonofrio.lwie-fan";
const PROGRAM: &str = "/Library/PrivilegedHelperTools/io.github.ddonofrio.lwie-fan";
const JOB: &str = "/Library/LaunchDaemons/io.github.ddonofrio.lwie-fan.plist";
const FOLDER: &str = "/Library/Application Support/lwie-fan";
const LOG: &str = "/Library/Logs/lwie-fan.log";

/// Who can ask for the fan.
pub struct Allowed {
    pub user: u32,
    /// A code requirement, in the language of `codesign`.
    pub program: String,
}

fn settings() -> PathBuf {
    Path::new(FOLDER).join("allowed.json")
}

/// Starts the log again when it is large.
pub fn trim_log() {
    if fs::metadata(LOG).is_ok_and(|file| file.len() > 1 << 20) {
        let _ = fs::OpenOptions::new().write(true).truncate(true).open(LOG);
    }
}

/// The file that says that the fans are held. It outlives a restart.
pub fn marker() -> PathBuf {
    Path::new(FOLDER).join("held")
}

impl Allowed {
    pub fn read() -> Result<Self> {
        let broken = |e: String| format!("{}: {e}. Install the helper again", settings().display());
        let text = fs::read(settings()).map_err(|e| broken(e.to_string()))?;
        let own: Value = serde_json::from_slice(&text).map_err(|e| broken(e.to_string()))?;
        let user = own["user"].as_u64().and_then(|user| user.try_into().ok());
        match (user, own["program"].as_str()) {
            (Some(user), Some(program)) => Ok(Self {
                user,
                program: program.into(),
            }),
            _ => Err(broken("a field is missing".into())),
        }
    }
}

fn need_root() -> Result<()> {
    // SAFETY: geteuid takes nothing and only reads.
    match unsafe { libc::geteuid() } {
        0 => Ok(()),
        _ => Err("Run this one step with sudo".into()),
    }
}

/// Writes a file of root beside its place and moves it there, so that no one sees a part.
fn write(path: &str, bytes: &[u8], mode: u32) -> Result<()> {
    let failed = |e: std::io::Error| format!("{path}: {e}");
    let new = format!("{path}.new");
    let _ = fs::remove_file(&new);
    let mut options = fs::OpenOptions::new();
    let mut file = options.write(true).create_new(true).mode(mode).open(&new);
    let file = file.as_mut().map_err(|e| format!("{new}: {e}"))?;
    file.write_all(bytes).map_err(failed)?;
    file.set_permissions(PermissionsExt::from_mode(mode))
        .map_err(failed)?;
    fs::rename(&new, path).map_err(failed)
}

fn launchctl(words: &[&str]) -> Result<()> {
    let output = Command::new("/bin/launchctl").args(words).output();
    let output = output.map_err(|e| format!("launchctl: {e}"))?;
    match output.status.success() {
        true => Ok(()),
        false => Err(format!(
            "launchctl {}: {}",
            words[0],
            String::from_utf8_lossy(&output.stderr).trim()
        )),
    }
}

pub fn install(lwied: &Path) -> Result<()> {
    need_root()?;
    let user = std::env::var("SUDO_UID")
        .ok()
        .and_then(|id| id.parse().ok());
    let user: u32 = user
        .filter(|&id| id != 0)
        .ok_or("Run it with sudo as the user who runs lwied")?;
    let lwied = lwied
        .canonicalize()
        .map_err(|e| format!("{}: {e}", lwied.display()))?;
    if lwied.file_name().is_none_or(|name| name != "lwied") {
        return Err("Give the path of lwied".into());
    }
    if lwie_fan::Fans::count(&super::smc::Smc::open()?) == 0 {
        return Err("This Mac has no fan that a program can set".into());
    }
    let program = caller::identity(&lwied)?;
    let own = std::env::current_exe().and_then(fs::read);
    let own = own.map_err(|e| format!("The program cannot read itself: {e}"))?;
    let _ = launchctl(&["bootout", &format!("system/{LABEL}")]);
    for folder in ["/Library/PrivilegedHelperTools", FOLDER] {
        fs::create_dir_all(folder).map_err(|e| format!("{folder}: {e}"))?;
    }
    write(PROGRAM, &own, 0o755)?;
    let allowed = json!({"user":user,"program":program}).to_string();
    write(&settings().to_string_lossy(), allowed.as_bytes(), 0o644)?;
    write(JOB, job().as_bytes(), 0o644)?;
    // The old job can take a moment to end.
    let mut started = Err(String::new());
    for _ in 0..20 {
        started = launchctl(&["bootstrap", "system", JOB]);
        if started.is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    started?;
    println!(
        "Installed. While {} answers, the fan runs at its maximum.",
        lwied.display()
    );
    println!("Allowed program: {program}");
    Ok(())
}

pub fn remove() -> Result<()> {
    need_root()?;
    // The helper gives the fan back before it ends.
    let stopped = launchctl(&["bootout", &format!("system/{LABEL}")]);
    if marker().exists() {
        // It ended without that, so this program does it.
        let keeper = lwie_fan::Keeper::new(super::smc::Smc::open()?, marker());
        if !keeper.is_settled() {
            return Err("The fan does not go back to macOS. Try again, or restart the Mac".into());
        }
    }
    for path in [JOB, PROGRAM, LOG, lwie_fan::SOCKET] {
        match fs::remove_file(path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(format!("{path}: {e}")),
            _ => (),
        }
    }
    match fs::remove_dir_all(FOLDER) {
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(format!("{FOLDER}: {e}")),
        _ => (),
    }
    match stopped {
        Ok(()) => println!("Removed. macOS has the fan."),
        Err(reason) => println!("Removed. The helper was not running ({reason})."),
    }
    Ok(())
}

fn job() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key><string>{LABEL}</string>
	<key>ProgramArguments</key><array><string>{PROGRAM}</string><string>serve</string></array>
	<key>RunAtLoad</key><true/>
	<key>KeepAlive</key><true/>
	<key>StandardErrorPath</key><string>{LOG}</string>
</dict>
</plist>
"#
    )
}
