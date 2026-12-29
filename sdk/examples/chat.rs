//! Open a model with its profile and stream a single reply.
use lwie::Engine;
use serde_json::json;
use std::io::{self, Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("Pass a GGUF path")?;
    let text = args.next().ok_or("Pass a user message")?;
    let mut engine = Engine::discover()?;
    let info = engine.load(&path, &json!({}))?;
    eprintln!(
        "{} · {} · {}",
        info["model"], info["module"], info["settings"]
    );
    let req = json!({"messages":[{"role":"user","content":text}]});
    let mut out = io::stdout().lock();
    let stats = engine.run(&req, &[], &mut |_, bytes| {
        out.write_all(bytes).and_then(|_| out.flush()).is_ok()
    })?;
    eprintln!("\n{stats}");
    engine.eject();
    Ok(())
}
