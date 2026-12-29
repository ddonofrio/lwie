use crate::{
    reasoning::Split,
    worker::{Event, Job},
    Access, App, Level, Policy, Result,
};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{broadcast, oneshot};
use tokio::time::timeout;

pub async fn accept(listener: UnixListener, app: App) -> Result<()> {
    let mut failing = false;
    loop {
        let socket = match listener.accept().await {
            Ok((socket, _)) => socket,
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionAborted => continue,
            // With no file left to open, the model stays and the next client waits.
            Err(e) => {
                if !failing {
                    app.shared.log(format!("Control · {e}"));
                }
                failing = true;
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        failing = false;
        // macOS has no user for a client that has left already. Whoever it was gets no answer.
        // SAFETY: geteuid reads the effective user ID without accessing caller memory.
        if !socket
            .peer_cred()
            .is_ok_and(|user| user.uid() == unsafe { libc::geteuid() })
        {
            continue;
        }
        let app = app.clone();
        tokio::spawn(async move {
            let _ = connection(socket, app).await;
        });
    }
}
async fn send(stream: &mut UnixStream, value: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    timeout(Duration::from_secs(10), stream.write_all(&bytes))
        .await
        .map_err(|_| "Client write timeout")?
        .map_err(|e| e.to_string())
}
async fn connection(mut socket: UnixStream, app: App) -> Result<()> {
    let mut input = String::new();
    let mut reader = BufReader::new((&mut socket).take(8 << 20));
    timeout(Duration::from_secs(10), reader.read_line(&mut input))
        .await
        .map_err(|_| "Command timeout")?
        .map_err(|e| e.to_string())?;
    let mut cmd: Value = serde_json::from_str(&input).map_err(|e| e.to_string())?;
    let stop = cmd["op"] == "stop";
    let key = cmd.as_object_mut().and_then(|v| v.remove("key"));
    let op = cmd["op"].as_str().unwrap_or_default();
    let access = match op {
        "ping" | "config" | "configure" | "reload" => None,
        "inspect" | "status" | "watch" => Some(Access::Models),
        "chat" => Some(Access::Inference),
        _ => Some(Access::Management),
    };
    let allowed = access.is_none_or(|a| app.permitted(a, key.as_ref().and_then(Value::as_str)));
    let result = if allowed {
        if matches!(
            app.shared.policy.read().unwrap().config.log,
            Level::Debug | Level::Trace
        ) {
            app.shared.log(format!(
                "Control · {}",
                op.chars()
                    .filter(char::is_ascii_alphabetic)
                    .take(24)
                    .collect::<String>()
            ));
        }
        execute(cmd, &mut socket, &app).await
    } else {
        Err("Provide the configured API key for this operation".into())
    };
    let success = result.is_ok();
    let response = match result {
        Ok(v) => json!({"result":v}),
        Err(e) => json!({"error":e}),
    };
    let sent = send(&mut socket, &response).await;
    if stop && success {
        app.shared.stop.send_replace(true);
    }
    sent
}

async fn execute(cmd: Value, socket: &mut UnixStream, app: &App) -> Result<Value> {
    let op = cmd["op"].as_str().ok_or("Pass a command name")?;
    match op {
        "ping" => Ok(json!({"pid":std::process::id()})),
        "status" => Ok(app.status()),
        "stop" => Ok(json!({"stopping":true})),
        "config" | "configure" | "reload" => {
            let mut active = app.shared.policy.write().unwrap();
            if op != "config" {
                let cfg = if op == "reload" {
                    app.home.read()?
                } else {
                    serde_json::from_value(cmd["config"].clone()).map_err(|e| e.to_string())?
                };
                if cfg.listen != active.config.listen || cfg.embeddings != active.config.embeddings
                {
                    return Err("Restart the daemon to change a listening address".into());
                }
                let key = app.home.credential()?;
                cfg.validate(key.is_some())?;
                if cmd["persist"] == true {
                    app.home.save(&cfg)?;
                }
                *active = Policy { config: cfg, key };
            }
            Ok(json!({"config":active.config,"key_configured":active.key.is_some()}))
        }
        "watch" => {
            let mut events = app.shared.events.subscribe();
            let mut buf = [0; 1];
            loop {
                tokio::select! {
                    _=socket.read(&mut buf)=>break,
                    msg=events.recv()=>{
                        match msg{
                            Ok(message)=>send(socket,&json!({"log":message})).await?,
                            Err(broadcast::error::RecvError::Lagged(n))=>send(socket,&json!({"log":format!("Skipped {n} events")})).await?,
                            Err(_)=>break
                        }
                    }
                }
            }
            Ok(Value::Null)
        }
        "chat" => {
            let mut rx=app.generate(cmd["model"].as_str().ok_or("Select a model")?.into(),json!({"messages":cmd["messages"],"mark_reasoning":true,"overrides":cmd.get("overrides").cloned().unwrap_or(json!({}))}),Vec::new(),Instant::now()).map_err(|e|e.message)?;
            let mut buf = [0; 1];
            let mut split = Split::default();
            loop {
                tokio::select! {
                    _=socket.read(&mut buf)=>return Err("Client closed".into()),
                    item=rx.next()=>match item{
                        Some(Event::Token(id,text))=>{
                            let piece=split.token(&text);
                            send(socket,&json!({"id":id,"reasoning":piece.reasoning,"text":piece.answer})).await?;
                        }
                        Some(Event::Thinking)=>split.open(),
                        Some(Event::End(mut stats))=>{
                            let last=split.end(stats["tail"].as_str().unwrap_or(""));
                            if !last.reasoning.is_empty() {
                                send(socket,&json!({"reasoning":last.reasoning,"text":""})).await?;
                            }
                            stats["tail"]=json!(last.answer);
                            return Ok(stats);
                        }
                        Some(Event::Error(e))=>return Err(e.message),
                        None=>return Err("Generation stopped".into()),
                    }
                }
            }
        }
        "load" | "refresh" | "inspect" | "eject" | "reset" | "set" => {
            let (tx, rx) = oneshot::channel();
            app.submit(Job::Manage(cmd, tx)).map_err(|e| e.message)?;
            rx.await.map_err(|_| "The daemon is stopping")?
        }
        _ => Err("Use a supported control command".into()),
    }
}
