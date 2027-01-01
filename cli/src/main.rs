//! Terminal client. All device and model operations run in lwied.
mod console;
mod lookup;
use clap::{CommandFactory, Parser, Subcommand};
use lwie_control::{Client, Result};
use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::os::unix::{fs::OpenOptionsExt, process::CommandExt};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use std::{
    io::{IsTerminal, Write},
    thread,
};

#[derive(Parser)]
#[command(
    name = "lwie",
    version,
    disable_help_flag = true,
    about = "Run a local model with lwie -m omnicoder",
    after_help = "Examples:\n  lwie -m ./model.gguf            Load a model and watch requests\n  lwie -m omnicoder --help        Inspect the module and its defaults\n  lwie -m omnicoder --console     Load and chat\n  lwie --console                  Control the resident model\n  lwie eject omnicoder-9b         Free model memory\n  lwie stop                       Stop the local daemon\n\nCtrl+C closes this client. The daemon keeps serving the loaded model."
)]
struct Args {
    /// Show help. With -m, also describe model and module options
    #[arg(short, long)]
    help: bool,
    /// GGUF path, folder of safetensors, model name or literal filename fragment
    #[arg(short, long, value_name = "MODEL")]
    model: Option<String>,
    /// Open a command prompt for chat, settings and model control
    #[arg(long)]
    console: bool,
    /// Context capacity in tokens (load)
    #[arg(short = 'c', long, help_heading = "Model settings")]
    ctx_size: Option<u32>,
    /// Maximum tokens in a reply
    #[arg(short = 'n', long, help_heading = "Model settings")]
    predict: Option<u32>,
    /// Sampling temperature. Zero selects greedy generation
    #[arg(long, help_heading = "Model settings")]
    temp: Option<f64>,
    /// Number of candidate tokens
    #[arg(long, help_heading = "Model settings")]
    top_k: Option<u32>,
    /// Cumulative probability cutoff
    #[arg(long, help_heading = "Model settings")]
    top_p: Option<f64>,
    /// Sampling seed
    #[arg(long, help_heading = "Model settings")]
    seed: Option<u64>,
    /// Apply the model's reasoning template
    #[arg(long, help_heading = "Model settings")]
    enable_thinking: Option<bool>,
    /// Override any described setting. Repeat for more settings
    #[arg(
        long = "set",
        value_name = "KEY=VALUE",
        help_heading = "Module and profile controls"
    )]
    changes: Vec<String>,
    /// Print additional client diagnostics
    #[arg(short = 'v', long)]
    verbose: bool,
    #[command(subcommand)]
    command: Option<Action>,
}

#[derive(Subcommand)]
enum Action {
    /// Start the local service
    Start,
    /// Print the endpoint and resident model
    Status,
    /// List models available through the running service
    List,
    /// Release a model while keeping the service available
    Eject { model: String },
    /// Stop the service and release its model
    Stop,
    /// Restart the service with its saved configuration
    Restart,
    /// Read configuration and credentials again
    Reload,
    /// Rediscover installed profiles and modules
    Refresh,
    /// Read or change policy, e.g. lwie config auth.models=false --persist
    Config {
        #[arg(value_name = "KEY=VALUE")]
        settings: Vec<String>,
        /// Write the validated policy for subsequent starts
        #[arg(long)]
        persist: bool,
    },
    /// Print the effective model and module configuration as JSON
    Export,
}

fn assignment(pair: &str) -> Result<(String, Value)> {
    let (key, value) = pair
        .split_once('=')
        .filter(|(k, v)| !k.trim().is_empty() && !v.trim().is_empty())
        .ok_or("Use key=value, for example top-k=24")?;
    let key = key.trim().replace('-', "_");
    let key = match key.as_str() {
        "temp" => "temperature".into(),
        "predict" => "max_tokens".into(),
        "ctx_size" => "context".into(),
        _ => key,
    };
    let text = value.trim();
    Ok((
        key,
        serde_json::from_str(text).unwrap_or_else(|_| json!(text)),
    ))
}
impl Args {
    fn settings(&self) -> Result<Value> {
        let mut v = json!({"temperature":self.temp,"max_tokens":self.predict,"context":self.ctx_size,"top_k":self.top_k,"top_p":self.top_p,"seed":self.seed,"enable_thinking":self.enable_thinking});
        v.as_object_mut().unwrap().retain(|_, v| !v.is_null());
        for pair in &self.changes {
            let (k, value) = assignment(pair)?;
            if v.get(&k).is_some() {
                return Err(format!("Supply {k} once"));
            }
            v[&k] = value;
        }
        Ok(v)
    }
}

fn action(client: &Client, op: &str) -> Result<Value> {
    client.call(json!({"op":op}))
}
fn pretty(v: &Value) {
    println!("{}", serde_json::to_string_pretty(v).unwrap());
}
fn resident(client: &Client) -> Result<Value> {
    let mut status = client.status()?;
    if status["model"].is_null() {
        return Err("Load a model with lwie -m model.gguf".into());
    }
    Ok(status["model"].take())
}
fn launch(client: &Client) -> Result<()> {
    if action(client, "ping").is_ok() {
        return Ok(());
    }
    let exe = std::env::current_exe()
        .map_err(|e| e.to_string())?
        .with_file_name("lwied");
    let file = client.home().path().join("daemon.log");
    let log = OpenOptions::new()
        .append(true)
        .create(true)
        .mode(0o600)
        .open(&file)
        .map_err(|e| e.to_string())?;
    let mut child = Command::new(exe)
        .current_dir(client.home().path())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log)
        .process_group(0)
        .spawn()
        .map_err(|e| format!("Build lwied beside lwie. {e}"))?;
    let start = Instant::now();
    loop {
        if action(client, "ping").is_ok() {
            thread::spawn(move || {
                let _ = child.wait();
            });
            return Ok(());
        }
        if child.try_wait().map_err(|e| e.to_string())?.is_some()
            || start.elapsed() > Duration::from_secs(10)
        {
            return Err(format!(
                "Check service configuration and {}",
                file.display()
            ));
        }
        thread::sleep(Duration::from_millis(25));
    }
}
fn stop(client: &Client) -> Result<()> {
    action(client, "stop")?;
    let start = Instant::now();
    let lock = OpenOptions::new()
        .write(true)
        .open(client.home().path().join("daemon.lock"))
        .map_err(|e| e.to_string())?;
    while client.home().socket().exists() || lock.try_lock().is_err() {
        if start.elapsed() > Duration::from_secs(180) {
            return Err("Service is shutting down. Check lwie status".into());
        }
        thread::sleep(Duration::from_millis(25));
    }
    println!("Daemon stopped.");
    Ok(())
}
fn summary(status: &Value) {
    println!(
        "{} · daemon {}",
        status["base_url"].as_str().unwrap_or_default(),
        status["pid"]
    );
    match &status["embeddings"] {
        Value::Null => (),
        e => println!(
            "Embeddings · {}",
            e["base_url"]
                .as_str()
                .or(e["error"].as_str())
                .unwrap_or_default()
        ),
    }
    if let Some(model) = status["model"]["profile"].as_str() {
        println!(
            "{} · {} · {}",
            model,
            status["model"]["module"].as_str().unwrap_or_default(),
            status["model"]["path"].as_str().unwrap_or_default()
        );
        if let Some(line) = prediction(&status["model"]["device"]["speculation"]) {
            println!("{line}")
        }
        if let Some(line) = slower_step(&status["model"]["device"]["experts"]) {
            println!("{line}")
        }
        if !status["fan"].is_null() {
            println!("{}", lwie_fan::describe(&status["fan"]))
        }
    } else {
        println!("Idle. Load a model with lwie -m model.gguf.")
    }
    if let Some(path) = status["loading"].as_str() {
        println!("Loading {path}")
    }
}
/// Whether the loaded module drafts tokens, and why it does not.
fn prediction(speculation: &Value) -> Option<String> {
    let state = if speculation["enabled"].as_bool()? {
        "on"
    } else {
        speculation["reason"].as_str().unwrap_or("off")
    };
    Some(format!("Multi-token prediction · {state}"))
}
/// Why a loaded module runs the slower form of its step, if it does.
fn slower_step(experts: &Value) -> Option<String> {
    if experts["mechanism"].as_str()? != "host_step" {
        return None;
    }
    let reason = experts["mechanism_reason"].as_str().unwrap_or("unknown");
    Some(format!("Slower expert step · {reason}"))
}
fn detach(client: &Client) {
    if let Ok(status) = client.status() {
        if !status["loading"].is_null() {
            eprintln!("\nThe daemon is loading a model. Check lwie status. Stop with lwie stop.");
        } else if let Some(id) = status["model"]["profile"].as_str() {
            eprintln!("\n{id} is still loaded. Free memory with lwie eject {id}\nStop the daemon with lwie stop");
        } else {
            eprintln!("\nThe daemon is idle. Stop it with lwie stop")
        }
    }
}
fn describe(info: &Value, details: bool) {
    println!(
        "{} · {} · {} · {}",
        info["model"].as_str().unwrap_or_default(),
        info["artifact"]["quantization"]
            .as_str()
            .unwrap_or_default(),
        info["hardware"].as_str().unwrap_or_default(),
        info["module"].as_str().unwrap_or_default()
    );
    println!(
        "Profile {} · template {}",
        info["profile"].as_str().unwrap_or_default(),
        info["template"].as_str().unwrap_or_default()
    );
    for owner in ["module", "profile"] {
        println!("\n{owner} settings");
        for (k, opt) in info["options"].as_object().into_iter().flatten() {
            if opt["owner"] != owner {
                continue;
            }
            let current = &info["settings"][k];
            println!(
                "  {} = {}  (default {}, {})",
                k.replace('_', "-"),
                current,
                opt["default"],
                opt["scope"].as_str().unwrap_or_default()
            );
            if details {
                println!(
                    "    {}. Example: --set {}={}",
                    opt["help"].as_str().unwrap_or_default(),
                    k.replace('_', "-"),
                    current
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| current.to_string())
                );
            }
        }
    }
}

fn open(client: &Client, query: &str, settings: &Value, help: bool) -> Result<Value> {
    let choice = lookup::resolve(query)?;
    eprintln!("Found in {}", choice.label());
    let info = client.call(json!({"op":"inspect","path":choice.path}))?;
    if help {
        let status = client.status()?;
        let effective = if status["model"]["path"] == info["path"] {
            &status["model"]
        } else {
            &info
        };
        describe(effective, true);
        return Ok(info);
    }
    let reused = client.status()?["model"]["path"] == info["path"];
    eprintln!(
        "{} {} · {} · {} · {}",
        if reused { "Reusing" } else { "Loading" },
        info["model"].as_str().unwrap_or(query),
        info["artifact"]["quantization"]
            .as_str()
            .unwrap_or_default(),
        info["hardware"].as_str().unwrap_or_default(),
        info["module"].as_str().unwrap_or_default()
    );
    let loaded = client.load(&choice.path, settings)?;
    let status = client.status()?;
    let url = status["base_url"].as_str().unwrap_or_default();
    let model = loaded["profile"].as_str().unwrap_or_default();
    println!("Ready · {model} · {url}");
    println!("List served models with curl {url}/models");
    Ok(loaded)
}

fn command(client: &Client, action_name: Action) -> Result<()> {
    match action_name {
        Action::Stop => stop(client)?,
        Action::Restart | Action::Start => {
            if matches!(action_name, Action::Restart) && action(client, "ping").is_ok() {
                stop(client)?;
            }
            launch(client)?;
            summary(&client.status()?);
        }
        Action::Status | Action::List => summary(&client.status()?),
        Action::Eject { model } => {
            client.eject(&model)?;
            println!("Released {model}. The daemon is available.");
        }
        Action::Export => pretty(&resident(client)?),
        Action::Refresh => {
            client.refresh()?;
            println!("Refreshed modules and model profiles.");
        }
        Action::Reload => pretty(&action(client, "reload")?),
        Action::Config { settings, persist } => {
            if settings.is_empty() {
                pretty(&action(client, "config")?)
            } else {
                let mut policy =
                    serde_json::to_value(client.config()?).map_err(|e| e.to_string())?;
                for pair in settings {
                    let (key, value) = assignment(&pair)?;
                    let pointer = format!("/{}", key.replace('.', "/"));
                    *policy
                        .pointer_mut(&pointer)
                        .ok_or_else(|| format!("Check the setting {key} with lwie config"))? =
                        value;
                }
                let cfg = serde_json::from_value(policy).map_err(|e| e.to_string())?;
                pretty(&client.configure(&cfg, persist)?);
            }
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let args = Args::parse();
    if args.help || (args.command.is_none() && args.model.is_none() && !args.console) {
        Args::command().print_help().map_err(|e| e.to_string())?;
        if args.model.is_none() {
            return Ok(());
        }
    }
    let settings = args.settings()?;
    let client = Client::local()?;
    if args.verbose {
        eprintln!("Control socket · {}", client.home().socket().display())
    }
    if let Some(name) = args.command {
        if args.model.is_some() || args.console || settings != json!({}) {
            return Err("Use model settings with -m or --console".into());
        }
        return command(&client, name);
    }
    let detached = client.clone();
    ctrlc::set_handler(move || {
        // The console can stop inside dimmed text.
        if std::io::stdout().is_terminal() {
            print!("\x1b[0m");
            let _ = std::io::stdout().flush();
        }
        detach(&detached);
        std::process::exit(130)
    })
    .map_err(|e| e.to_string())?;
    launch(&client)?;
    if let Some(query) = args.model {
        open(&client, &query, &settings, args.help)?;
        if args.help {
            return Ok(());
        }
    } else if settings != json!({}) {
        client.set(&settings)?;
    }
    if args.console {
        let result = console::start(&client);
        detach(&client);
        result
    } else {
        println!("Watching requests. Ctrl+C closes this client.");
        std::io::stdout().flush().map_err(|e| e.to_string())?;
        let result = client.stream(json!({"op":"watch"}), |event| {
            if let Some(line) = event["log"].as_str() {
                println!("{line}")
            }
            true
        });
        if client.home().socket().exists() {
            result?;
        }
        Ok(())
    }
}
fn main() {
    if let Err(message) = run() {
        eprintln!("lwie: {message}");
        std::process::exit(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn status_says_whether_the_module_drafts_tokens() {
        let line = |v| prediction(&v);
        assert_eq!(line(Value::Null), None);
        assert_eq!(
            line(json!({"enabled":true})).unwrap(),
            "Multi-token prediction · on"
        );
        assert_eq!(
            line(json!({"enabled":false,"reason":"No file"})).unwrap(),
            "Multi-token prediction · No file"
        );
    }
    #[test]
    fn status_says_why_a_step_is_slower() {
        let line = |v| slower_step(&v);
        assert_eq!(line(Value::Null), None);
        assert_eq!(line(json!({"mechanism":"spin"})), None);
        assert_eq!(
            line(json!({"mechanism":"host_step","mechanism_reason":"The device is busy"})).unwrap(),
            "Slower expert step · The device is busy"
        );
    }
    #[test]
    fn overrides_are_explicit_and_typed() {
        let args = Args::try_parse_from([
            "lwie",
            "-m",
            "example",
            "--set",
            "attention-matrix=from:64",
            "--enable-thinking",
            "false",
            "--top-k",
            "24",
        ])
        .unwrap();
        assert_eq!(
            args.settings().unwrap(),
            json!({"attention_matrix":"from:64","enable_thinking":false,"top_k":24})
        );
        assert_eq!(
            Args::try_parse_from(["lwie", "--console"])
                .unwrap()
                .settings()
                .unwrap(),
            json!({})
        );
        assert!(Args::try_parse_from(["lwie", "--interactive"]).is_err());
    }
    #[test]
    fn a_setting_is_supplied_once_under_any_name() {
        let settings = |arguments: &[&str]| {
            Args::try_parse_from([&["lwie"], arguments].concat())
                .unwrap()
                .settings()
        };
        // An alias, a flag and a null each count as the setting.
        for arguments in [
            ["--set", "temp=null", "--set", "temperature=0.2"],
            ["--temp", "0.2", "--set", "temperature=0.4"],
            ["--predict", "8", "--set", "max-tokens=9"],
            ["--ctx-size", "512", "--set", "context=1024"],
        ] {
            let error = settings(&arguments).unwrap_err();
            let key = match arguments[0] {
                "--predict" => "max_tokens",
                "--ctx-size" => "context",
                _ => "temperature",
            };
            assert_eq!(error, format!("Supply {key} once"), "{arguments:?}");
        }
        // Only the first equals sign separates the key.
        assert_eq!(
            settings(&["--set", "tag=a=b"]).unwrap(),
            json!({"tag":"a=b"})
        );
        for blank in ["=1", " =1", "tag=", "tag= ", "tag"] {
            let error = settings(&["--set", blank]).unwrap_err();
            assert!(error.contains("key=value"), "{blank:?}: {error}");
        }
    }
}
