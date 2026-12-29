use super::{
    action, assignment, describe, json, open, pretty, resident, summary, Client, Result, Value,
};
use std::io::{self, IsTerminal, Write};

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

/// Prints a reply as it comes: the reasoning, a blank line and the answer. A terminal shows
/// the reasoning dimmed.
#[derive(Default)]
struct Reply {
    reasoning: String,
    answer: String,
    dim: bool,
}
impl Reply {
    fn add(&mut self, reasoning: &str, answer: &str, out: &mut impl Write) -> io::Result<()> {
        if !reasoning.is_empty() {
            if self.dim && self.reasoning.is_empty() {
                write!(out, "\x1b[2m")?;
            }
            write!(out, "{reasoning}")?;
            self.reasoning.push_str(reasoning);
        }
        if !answer.is_empty() {
            if self.answer.is_empty() && !self.reasoning.is_empty() {
                self.plain(out)?;
                write!(out, "\n\n")?;
            }
            write!(out, "{answer}")?;
            self.answer.push_str(answer);
        }
        out.flush()
    }
    fn plain(&self, out: &mut impl Write) -> io::Result<()> {
        if self.dim && !self.reasoning.is_empty() {
            write!(out, "\x1b[0m")?;
        }
        Ok(())
    }
    /// The turn to send back with the next message.
    fn message(self) -> Value {
        let mut message = json!({"role":"assistant","content":self.answer});
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = json!(self.reasoning);
        }
        message
    }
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
            let mut shown = Reply {
                dim: io::stdout().is_terminal(),
                ..Reply::default()
            };
            let mut out = io::stdout();
            let text = |v: &Value| v.as_str().unwrap_or_default().to_owned();
            let reply = client.stream(
                json!({"op":"chat","model":id,"messages":messages}),
                |event| {
                    let (reasoning, answer) = (text(&event["reasoning"]), text(&event["text"]));
                    shown.add(&reasoning, &answer, &mut out).is_ok()
                },
            );
            // A reply can end or fail inside its reasoning.
            if shown.answer.is_empty() {
                shown.plain(&mut out).map_err(|e| e.to_string())?;
            }
            if reply.is_err() && !(shown.reasoning.is_empty() && shown.answer.is_empty()) {
                println!();
            }
            out.flush().map_err(|e| e.to_string())?;
            let reply = reply?;
            shown
                .add("", &text(&reply["tail"]), &mut out)
                .map_err(|e| e.to_string())?;
            println!();
            history.push(user);
            history.push(shown.message());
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

#[cfg(test)]
mod tests {
    use super::*;
    fn shown(dim: bool, pieces: &[(&str, &str)]) -> (String, Value) {
        let mut reply = Reply {
            dim,
            ..Reply::default()
        };
        let mut out = Vec::new();
        for (reasoning, answer) in pieces {
            reply.add(reasoning, answer, &mut out).unwrap();
        }
        (String::from_utf8(out).unwrap(), reply.message())
    }
    #[test]
    fn the_reasoning_stands_apart_from_the_answer() {
        let pieces = [("Why", ""), ("?", ""), ("", "Yes"), ("", ".")];
        let message = json!({"role":"assistant","content":"Yes.","reasoning_content":"Why?"});
        let plain = ("Why?\n\nYes.".to_owned(), message.clone());
        assert_eq!(shown(false, &pieces), plain);
        let dimmed = ("\x1b[2mWhy?\x1b[0m\n\nYes.".to_owned(), message);
        assert_eq!(shown(true, &pieces), dimmed);
        let message = json!({"role":"assistant","content":"Yes."});
        assert_eq!(shown(true, &pieces[2..]), ("Yes.".to_owned(), message));
    }
}
