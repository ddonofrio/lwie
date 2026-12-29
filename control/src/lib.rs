//! Local administration for a daemon owned by the current user.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::net::SocketAddr;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[cfg(test)]
mod tests;

pub type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

#[derive(Clone, Copy)]
pub enum Access {
    Models,
    Inference,
    Management,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Auth {
    pub enabled: bool,
    pub models: bool,
    pub inference: bool,
    pub management: bool,
}
impl Default for Auth {
    fn default() -> Self {
        Self {
            enabled: false,
            models: true,
            inference: true,
            management: true,
        }
    }
}
impl Auth {
    pub fn requires(&self, op: Access) -> bool {
        self.enabled
            && match op {
                Access::Models => self.models,
                Access::Inference => self.inference,
                Access::Management => self.management,
            }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

/// The embeddings service of the resident model and its own listener.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Embeddings {
    pub enabled: bool,
    pub listen: SocketAddr,
}
impl Default for Embeddings {
    fn default() -> Self {
        Self {
            enabled: true,
            listen: "127.0.0.1:8081".parse().unwrap(),
        }
    }
}

/// What the service does with the fan of the machine.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Fan {
    /// Ask the fan helper for the maximum while the model works.
    pub hold: bool,
}
impl Default for Fan {
    fn default() -> Self {
        Self { hold: true }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub listen: SocketAddr,
    pub embeddings: Embeddings,
    pub fan: Fan,
    pub auth: Auth,
    pub log: Level,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".parse().unwrap(),
            embeddings: Embeddings::default(),
            fan: Fan::default(),
            auth: Auth::default(),
            log: Level::Info,
        }
    }
}
impl Config {
    pub fn validate(&self, key_available: bool) -> Result<()> {
        if !self.listen.ip().is_loopback() {
            return Err("Use a loopback address, e.g. 127.0.0.1:8080".into());
        }
        if !self.embeddings.listen.ip().is_loopback() {
            return Err("Use a loopback address for embeddings, e.g. 127.0.0.1:8081".into());
        }
        if self.auth.enabled && !key_available {
            return Err("Set LWIE_API_KEY or create api.key in the service directory".into());
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Home(PathBuf);
impl Home {
    pub fn discover() -> Result<Self> {
        let dir = std::env::var_os("LWIE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".lwie")))
            .ok_or("Set LWIE_HOME to a private directory")?;
        Self::at(dir)
    }
    pub fn at(path: PathBuf) -> Result<Self> {
        if !path.is_absolute() {
            return Err("Set LWIE_HOME to an absolute path".into());
        }
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&path)
            .map_err(err)?;
        let metadata = path.symlink_metadata().map_err(err)?;
        // SAFETY: geteuid reads the effective UID and accepts no arguments.
        let owner = unsafe { libc::geteuid() };
        if !metadata.is_dir() || metadata.uid() != owner || metadata.mode() & 0o077 != 0 {
            return Err(format!(
                "Use a private directory with mode 700 for {}",
                path.display()
            ));
        }
        Ok(Self(path))
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
    pub fn socket(&self) -> PathBuf {
        self.0.join("control.sock")
    }
    pub fn read(&self) -> Result<Config> {
        match fs::read(self.0.join("config.json")) {
            Ok(bytes) => {
                serde_json::from_slice(&bytes).map_err(|e| format!("Check config.json: {e}"))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(err(e)),
        }
    }
    /// Atomically store a policy. Credentials live outside the configuration.
    pub fn save(&self, cfg: &Config) -> Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        cfg.validate(true)?;
        let temp = self.0.join(format!(
            ".config-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)
            .map_err(err)?;
        let result = (|| {
            serde_json::to_writer_pretty(&mut f, cfg).map_err(err)?;
            f.write_all(b"\n").map_err(err)?;
            f.sync_all().map_err(err)?;
            fs::rename(&temp, self.0.join("config.json")).map_err(err)
        })();
        if result.is_err() {
            let _ = fs::remove_file(temp);
        }
        result
    }
    pub fn credential(&self) -> Result<Option<String>> {
        let path = self.0.join("api.key");
        let s = match std::env::var("LWIE_API_KEY") {
            Ok(key) => key,
            Err(std::env::VarError::NotPresent) => match path.symlink_metadata() {
                Ok(m) if m.is_file() && m.mode() & 0o077 == 0 => {
                    fs::read_to_string(path).map_err(err)?
                }
                Ok(_) => return Err("Use a regular api.key file with mode 600".into()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(err(e)),
            },
            Err(_) => return Err("Use a text API key".into()),
        };
        let key = s.trim_end_matches(['\n', '\r']);
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("Use a nonempty ASCII API key with visible characters".into());
        }
        Ok(Some(key.to_owned()))
    }
}

#[derive(Clone)]
pub struct Client {
    home: Home,
}
impl Client {
    pub fn local() -> Result<Self> {
        Ok(Self::new(Home::discover()?))
    }
    pub fn new(home: Home) -> Self {
        Self { home }
    }
    pub fn home(&self) -> &Home {
        &self.home
    }
    pub fn connect(&self) -> Result<UnixStream> {
        UnixStream::connect(self.home.socket())
            .map_err(|e| format!("Connect to the local daemon with lwie start ({e})"))
    }
    pub fn call(&self, request: Value) -> Result<Value> {
        self.stream(request, |_| true)
    }
    /// Events arrive as JSON objects until the command returns or the reader cancels.
    pub fn stream(&self, mut req: Value, mut on_event: impl FnMut(Value) -> bool) -> Result<Value> {
        let mut connection = self.connect()?;
        let op = req["op"].as_str().ok_or("Select a command")?;
        if matches!(op, "status" | "config" | "ping") {
            connection
                .set_read_timeout(Some(Duration::from_secs(3)))
                .map_err(err)?;
        }
        if let Some(key) = self.home.credential()? {
            req["key"] = json!(key);
        }
        let mut bytes = serde_json::to_vec(&req).map_err(err)?;
        bytes.push(b'\n');
        connection.write_all(&bytes).map_err(err)?;
        for line in BufReader::new(connection).lines() {
            let mut item: Value = serde_json::from_str(&line.map_err(err)?).map_err(err)?;
            if let Some(message) = item["error"].as_str() {
                return Err(message.to_owned());
            }
            if let Some(value) = item.get_mut("result") {
                return Ok(value.take());
            }
            if !on_event(item) {
                return Err("Subscription ended".into());
            }
        }
        Err("The daemon closed this connection".into())
    }
    pub fn refresh(&self) -> Result<Value> {
        self.call(json!({"op":"refresh"}))
    }
    pub fn config(&self) -> Result<Config> {
        serde_json::from_value(self.call(json!({"op":"config"}))?["config"].take()).map_err(err)
    }
    pub fn configure(&self, cfg: &Config, persist: bool) -> Result<Value> {
        self.call(json!({"op":"configure","config":cfg,"persist":persist}))
    }
    pub fn status(&self) -> Result<Value> {
        self.call(json!({"op":"status"}))
    }
    pub fn load(&self, path: &Path, settings: &Value) -> Result<Value> {
        if !path.is_absolute() {
            return Err("Use an absolute model path".into());
        }
        self.call(json!({"op":"load","path":path,"settings":settings}))
    }
    pub fn eject(&self, id: &str) -> Result<Value> {
        self.call(json!({"op":"eject","model":id}))
    }
    pub fn set(&self, changes: &Value) -> Result<Value> {
        self.call(json!({"op":"set","settings":changes}))
    }
}
