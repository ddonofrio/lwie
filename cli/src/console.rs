use super::{
    action, assignment, describe, json, open, pretty, resident, summary, Client, Result, Value,
};
use std::io::{self, Write};

const HELP: &str = "Type a message to chat. Commands:
  help                  Show these commands
  list                  Show the endpoint and resident model
  settings              Show defaults, active values and setting scopes
  set top-k=24          Change a setting for the next request
  reset                 Restore settings from load
  clear                 Start a new conversation
  export [FILE]         Print or save model and module settings
  eject                 Release the resident model
  load NAME             Select a new model or path
  exit                  Close this client";

pub fn start(client: &Client) -> Result<()> {
    summary(&client.status()?);
    println!("{HELP}");
    let mut history = Vec::new();
    let mut model = String::new();
    loop {
        print!("lwie> ");
        io::stdout().flush().map_err(|e| e.to_string())?;
        let mut line = String::new();
        if io::stdin()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let line = line.trim();
        if line == "exit" {
            break;
        }
        if line.is_empty() {
            continue;
        }
        if let Err(e) = handle(line, client, &mut history, &mut model) {
            eprintln!("lwie: {e}")
        }
    }
    Ok(())
}

fn handle(line: &str, client: &Client, history: &mut Vec<Value>, model: &mut String) -> Result<()> {
    let (verb, arg) = line
        .split_once(' ')
        .map(|(k, v)| (k, v.trim()))
        .unwrap_or((line, ""));
    match verb {
        "help" => println!("{HELP}"),
        "list" => summary(&client.status()?),
        "settings" => describe(&resident(client)?, true),
        "reset" => describe(&action(client, "reset")?, false),
        "clear" => {
            history.clear();
            println!("Conversation cleared.")
        }
        "export" => {
            let value = resident(client)?;
            if arg.is_empty() {
                pretty(&value)
            } else {
                let mut f = std::fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(arg)
                    .map_err(|e| e.to_string())?;
                serde_json::to_writer_pretty(&mut f, &value).map_err(|e| e.to_string())?;
                println!("Saved {arg}");
            }
        }
        "set" => {
            let (k, v) = assignment(arg)?;
            let info = client.set(&json!({&k:v}))?;
            println!("{} = {}", k.replace('_', "-"), info["settings"][&k]);
        }
        "load" => {
            open(client, arg.trim_matches('"'), &json!({}), false)?;
            history.clear();
        }
        "eject" => {
            let v = resident(client)?;
            let id = v["profile"].as_str().ok_or("Load a model first")?;
            client.eject(id)?;
            history.clear();
            println!("Released {id}. Use load NAME to continue.");
        }
        _ => {
            let v = resident(client)?;
            let id = v["profile"].as_str().ok_or("Load a model first")?;
            if id != model {
                history.clear();
                *model = id.to_owned();
            }
            let user = json!({"role":"user","content":line});
            let mut messages = history.clone();
            messages.push(user.clone());
            let mut text = String::new();
            let reply = client.stream(
                json!({"op":"chat","model":id,"messages":messages}),
                |event| {
                    let piece = event["text"].as_str().unwrap_or_default();
                    text.push_str(piece);
                    print!("{piece}");
                    io::stdout().flush().is_ok()
                },
            )?;
            let tail = reply["tail"].as_str().unwrap_or_default();
            text.push_str(tail);
            println!("{tail}");
            history.push(user);
            history.push(json!({"role":"assistant","content":text}));
            let timing = &reply["timing"];
            println!(
                "{} tokens · {:.2} ms · {:.2} tokens/s after first",
                reply["completion_tokens"],
                timing["elapsed_ms"].as_f64().unwrap_or_default(),
                timing["tokens_per_second"].as_f64().unwrap_or_default()
            );
        }
    }
    Ok(())
}
