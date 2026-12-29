//! Holds the fans at their maximum while a client is connected.
//!
//! [`Keeper`] decides what happens to the fans and [`serve`] who can ask for it. Neither
//! knows macOS, so their tests run on every machine. The program in `main.rs` joins them to
//! the hardware. `README.md` says how to install it.

mod keeper;
mod server;

pub use keeper::{Fans, Keeper, Moment, Reading};
pub use server::{open, serve};

pub type Result<T> = std::result::Result<T, String>;

/// Where the helper listens. Only root can put a file there.
pub const SOCKET: &str = "/var/run/lwie-fan.sock";

/// A state of the helper in one line, for a log or a person.
pub fn describe(state: &serde_json::Value) -> String {
    let reason = state["reason"].as_str().map(|text| format!(" · {text}"));
    let own = match state["state"].as_str() {
        Some("held") => format!(
            "held at {:.0} rpm, before that {}",
            state["rpm"].as_f64().unwrap_or(0.),
            state["before"].as_str().unwrap_or("unknown")
        ),
        Some("off") => "automatic, as config.json asks".into(),
        _ => "automatic".into(),
    };
    format!("Fan · {own}{}", reason.unwrap_or_default())
}
