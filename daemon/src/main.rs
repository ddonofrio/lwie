mod control;
mod embeddings;
mod fan;
mod http;
mod messages;
mod reasoning;
mod responses;
#[cfg(test)]
mod tests;
mod worker;

use lwie::service::{Access, Auth, Config, Home, Level, Result};
use serde_json::{json, Value};
use std::{
    fs,
    net::SocketAddr,
    os::unix::fs::PermissionsExt,
    sync::{Arc, Mutex, RwLock},
    time::Instant,
};
use subtle::ConstantTimeEq;
use tokio::{
    net::{TcpListener, UnixListener},
    sync::{broadcast, mpsc, oneshot, watch},
};
use worker::{Answer, Failure, Kind};

const USAGE: &str = "Usage: lwied

Serves the model that a client loads, until SIGTERM or `lwie stop`. It takes no arguments:
its settings are in config.json of its folder, which is ~/.lwie or LWIE_HOME.
`lwie -m MODEL` starts it and loads a model.";

/// Requests that wait for the engine. One more gets HTTP 429.
const QUEUE: usize = 32;

struct Policy {
    config: Config,
    key: Option<String>,
}
struct State {
    model: Option<Value>,
    loading: Option<Value>,
    /// What the fan helper does, or null where there can be none.
    fan: Value,
}
#[derive(Clone)]
struct Shared {
    state: Arc<RwLock<State>>,
    policy: Arc<RwLock<Policy>>,
    events: broadcast::Sender<String>,
    stop: watch::Sender<bool>,
    /// Of the resident model, from the first request that counts tokens.
    counter: Arc<Mutex<Option<lwie::Counter>>>,
    work: Arc<fan::Work>,
}
#[derive(Clone)]
struct App {
    shared: Shared,
    home: Home,
    address: SocketAddr,
    /// The embeddings listener when the service is enabled: its bound address
    /// or the reason it could not open.
    embeddings: Option<std::result::Result<SocketAddr, String>>,
    /// This copy serves the embeddings listener.
    dedicated: bool,
    worker: mpsc::Sender<worker::Job>,
}

fn authorized(policy: &Auth, op: Access, expected: Option<&str>, key: Option<&str>) -> bool {
    !policy.requires(op)
        || match (expected, key) {
            (Some(a), Some(b)) => bool::from(a.as_bytes().ct_eq(b.as_bytes())),
            _ => false,
        }
}
impl Shared {
    fn stopping(&self) -> bool {
        *self.stop.borrow()
    }
    fn log(&self, message: String) {
        if !matches!(
            self.policy.read().unwrap().config.log,
            Level::Error | Level::Warn
        ) {
            let _ = self.events.send(message.clone());
            eprintln!("{message}");
        }
    }
}
impl App {
    fn permitted(&self, op: Access, key: Option<&str>) -> bool {
        let p = self.shared.policy.read().unwrap();
        authorized(&p.config.auth, op, p.key.as_deref(), key)
    }
    fn status(&self) -> Value {
        let state = self.shared.state.read().unwrap();
        let embeddings = self.embeddings.as_ref().map(|listener| match listener {
            Ok(address) => json!({"base_url":format!("http://{address}/v1")}),
            Err(reason) => json!({"error":reason}),
        });
        json!({"base_url":format!("http://{}/v1",self.address),"pid":std::process::id(),
            "model":state.model,"loading":state.loading,"version":env!("CARGO_PKG_VERSION"),
            "embeddings":embeddings,"fan":state.fan})
    }
    /// Queue a job for the engine.
    fn submit(&self, job: worker::Job) -> Answer<()> {
        use mpsc::error::TrySendError::{Closed, Full};
        self.worker.try_send(job).map_err(|e| match e {
            Full(_) => Failure::new(Kind::Busy, "The request queue is full. Try again shortly"),
            Closed(_) => Failure::new(Kind::Unavailable, "The daemon is stopping"),
        })
    }
    fn embed(
        &self,
        model: String,
        body: Value,
        ids: Vec<u32>,
    ) -> Answer<oneshot::Receiver<Answer<worker::Embedded>>> {
        let (tx, rx) = oneshot::channel();
        self.submit(worker::Job::Embed(worker::Embed {
            model,
            body,
            ids,
            arrival: Instant::now(),
            tx,
        }))?;
        self.shared.log("Received embeddings request".into());
        Ok(rx)
    }
    fn generate(
        &self,
        model: String,
        body: Value,
        ids: Vec<u32>,
        arrival: Instant,
    ) -> Answer<worker::Events> {
        let (tx, done, events) = worker::channel(256);
        self.submit(worker::Job::Generate(worker::Request {
            model,
            body,
            ids,
            arrival,
            tx,
            done,
        }))?;
        self.shared.log("Received inference request".into());
        Ok(events)
    }
}

#[tokio::main(worker_threads = 2)]
async fn main() {
    // An argument that did nothing would start a service that nobody asked for.
    if let Some(word) = std::env::args_os().nth(1) {
        match word.to_str() {
            Some("-h" | "--help") => println!("{USAGE}"),
            Some("-V" | "--version") => println!("lwied {}", env!("CARGO_PKG_VERSION")),
            _ => {
                eprintln!("lwied: unknown argument {}\n\n{USAGE}", word.display());
                std::process::exit(2)
            }
        }
        return;
    }
    if let Err(e) = run().await {
        eprintln!("lwied: {e}");
        std::process::exit(1)
    }
}

async fn run() -> Result<()> {
    let home = Home::discover()?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(home.path().join("daemon.lock"))
        .map_err(|e| e.to_string())?;
    lock.try_lock()
        .map_err(|_| "A daemon already owns this service directory")?;
    let config = home.read()?;
    let key = home.credential()?;
    config.validate(key.is_some())?;
    let tcp = TcpListener::bind(config.listen).await.map_err(|e| {
        format!(
            "Choose an available address in config.json. {}: {e}",
            config.listen
        )
    })?;
    let address = tcp.local_addr().map_err(|e| e.to_string())?;
    // Generation owns the service. An unavailable embeddings address leaves
    // it running and appears in the status.
    let mut second = None;
    let embeddings = if config.embeddings.enabled {
        let wanted = config.embeddings.listen;
        let bound = match TcpListener::bind(wanted).await {
            Ok(listener) => listener.local_addr().map(|a| (listener, a)),
            Err(e) => Err(e),
        };
        Some(match bound {
            Ok((listener, address)) => {
                second = Some(listener);
                Ok(address)
            }
            Err(e) => {
                let reason =
                    format!("Choose an available embeddings address in config.json. {wanted}: {e}");
                eprintln!("lwied: {reason}");
                Err(reason)
            }
        })
    } else {
        None
    };
    let (stop, mut shutdown) = watch::channel(false);
    let shared = Shared {
        state: Arc::new(RwLock::new(State {
            model: None,
            loading: None,
            fan: Value::Null,
        })),
        policy: Arc::new(RwLock::new(Policy { config, key })),
        events: broadcast::channel(512).0,
        stop,
        counter: Arc::default(),
        work: Arc::default(),
    };
    let (tx, rx) = mpsc::channel(QUEUE);
    let (ready, wait) = oneshot::channel();
    let worker_shared = shared.clone();
    let worker = std::thread::Builder::new()
        .name("lwie-engine".into())
        .stack_size(8 << 20)
        .spawn(move || worker::serve(worker_shared, rx, ready))
        .map_err(|e| e.to_string())?;
    wait.await.map_err(|_| "SDK initialization failed")??;
    fan::start(shared.clone());
    let socket = home.socket();
    if let Ok(meta) = socket.symlink_metadata() {
        use std::os::unix::fs::FileTypeExt;
        if !meta.file_type().is_socket() {
            return Err("Choose a private service directory with an available control.sock".into());
        }
        fs::remove_file(&socket).map_err(|e| e.to_string())?;
    }
    let listener = UnixListener::bind(&socket).map_err(|e| e.to_string())?;
    fs::set_permissions(&socket, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
    let app = App {
        shared: shared.clone(),
        home,
        address,
        embeddings,
        dedicated: false,
        worker: tx,
    };
    let dedicated = App {
        dedicated: true,
        ..app.clone()
    };
    let serve_embeddings = async move {
        match second {
            Some(listener) => axum::serve(listener, http::embedding_routes(dedicated))
                .await
                .map_err(|e| e.to_string()),
            None => std::future::pending().await,
        }
    };
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| e.to_string())?;
    shared.log(format!("Listening on http://{address}/v1"));
    if let Some(Ok(address)) = &app.embeddings {
        shared.log(format!("Embeddings on http://{address}/v1"));
    }
    let result = tokio::select! {
        result=axum::serve(tcp,http::routes(app.clone()))=>result.map_err(|e|e.to_string()),
        result=serve_embeddings=>result,
        result=control::accept(listener,app.clone())=>result,
        _=shutdown.changed()=>Ok(()),
        _=tokio::signal::ctrl_c()=>Ok(()),
        _=term.recv()=>Ok(()),
    };
    shared.stop.send_replace(true);
    let _ = fs::remove_file(&socket);
    let _ = app.worker.try_send(worker::Job::Shutdown);
    drop(app);
    worker
        .join()
        .map_err(|_| "Inference worker stopped unexpectedly")?;
    result
}
