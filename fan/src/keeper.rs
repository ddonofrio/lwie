//! What happens to the fans, moment by moment.

use crate::Result;
use serde_json::{json, Value};
use std::path::PathBuf;

/// What a fan says of itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    /// A program sets its speed, and not macOS.
    pub manual: bool,
    /// The speed that program asked for, in turns a minute.
    pub target: f64,
    /// The highest speed that the fan allows.
    pub most: f64,
}

impl Reading {
    /// The state that a hold leaves. Another program that wants the maximum too looks alike.
    fn is_ours(&self) -> bool {
        self.manual && (self.target - self.most).abs() < 1.
    }
}

/// The fans of the machine.
pub trait Fans {
    fn count(&self) -> usize;
    fn read(&mut self, fan: usize) -> Result<Reading>;
    /// Sets the fan to `most`.
    fn hold(&mut self, fan: usize, most: f64) -> Result<()>;
    /// Gives the fan back to macOS.
    fn free(&mut self, fan: usize) -> Result<()>;
}

/// What the machine is like at a check.
#[derive(Debug, Clone, Copy, Default)]
pub struct Moment {
    /// Clients that want the maximum.
    pub holders: usize,
    pub on_battery: bool,
    /// The machine slept since the last check. That gives the fans back to macOS.
    pub slept: bool,
}

#[derive(Debug, Clone, PartialEq)]
enum State {
    /// Nobody asks for the fans.
    Free,
    Held {
        most: f64,
    },
    Battery,
    /// Another program had a fan before, or took it since. It keeps it.
    Other,
    Failed(String),
}

/// Holds the fans while there are holders, and gives back only what is still its own.
pub struct Keeper<F> {
    fans: F,
    state: State,
    /// A file that exists while the fans are held, for a helper that starts after a crash.
    marker: PathBuf,
}

impl<F: Fans> Keeper<F> {
    /// Gives back the fans first if an earlier helper ended without doing so.
    pub fn new(fans: F, marker: PathBuf) -> Self {
        let mut keeper = Self {
            fans,
            state: State::Free,
            marker,
        };
        if keeper.marker.exists() {
            keeper.release();
        }
        keeper
    }

    /// Brings the fans to what `now` asks for. True if the state is another one than before.
    pub fn check(&mut self, now: Moment) -> bool {
        let before = self.state.clone();
        if now.holders == 0 || now.on_battery {
            if matches!(self.state, State::Held { .. }) {
                self.release();
            }
            self.state = match now.holders {
                0 => State::Free,
                _ => State::Battery,
            };
        } else if matches!(self.state, State::Held { .. }) && self.is_held() {
            // Nothing changed.
        } else if now.slept || matches!(self.state, State::Free | State::Battery) {
            // A sleep resets the fans, whoever had them.
            self.take();
        } else if matches!(self.state, State::Held { .. }) {
            self.release();
            self.state = State::Other;
        }
        self.state != before
    }

    fn is_held(&mut self) -> bool {
        // A reading that fails once says nothing about who has the fan.
        (0..self.fans.count()).all(|fan| self.fans.read(fan).map_or(true, |fan| fan.is_ours()))
    }

    fn take(&mut self) {
        self.state = match self.try_take() {
            Ok(state) => state,
            Err(error) => {
                self.release();
                State::Failed(error)
            }
        };
    }

    fn try_take(&mut self) -> Result<State> {
        let count = self.fans.count();
        if count == 0 {
            return Err("This Mac has no fan that a program can set".into());
        }
        let readings = (0..count).map(|fan| self.fans.read(fan));
        let readings = readings.collect::<Result<Vec<_>>>()?;
        if readings.iter().any(|fan| fan.manual) {
            return Ok(State::Other);
        }
        if let Some(fan) = readings
            .iter()
            .find(|fan| !(1000. ..=12000.).contains(&fan.most))
        {
            return Err(format!("A fan reports a maximum of {} rpm", fan.most));
        }
        // Without the file a crash would leave the fans at their maximum.
        std::fs::write(&self.marker, "").map_err(|e| format!("{}: {e}", self.marker.display()))?;
        for (fan, reading) in readings.iter().enumerate() {
            self.fans.hold(fan, reading.most)?;
            if !self.fans.read(fan)?.is_ours() {
                return Err("The fan did not take its maximum".into());
            }
        }
        let most = readings.iter().map(|fan| fan.most).fold(0., f64::max);
        Ok(State::Held { most })
    }

    /// Gives back each fan that still has what a hold sets. The file stays if one refuses,
    /// so the next start tries again.
    fn release(&mut self) {
        let mut done = true;
        for fan in 0..self.fans.count() {
            done &= match self.fans.read(fan) {
                Ok(reading) if reading.is_ours() => self.fans.free(fan).is_ok(),
                Ok(_) => true,
                Err(_) => self.fans.free(fan).is_ok(),
            };
        }
        if done {
            let _ = std::fs::remove_file(&self.marker);
        }
    }

    /// The state for a client, a log and a person.
    pub fn state(&self) -> Value {
        match &self.state {
            State::Free => json!({"state":"free"}),
            State::Held { most } => json!({"state":"held","rpm":most,"before":"automatic"}),
            State::Battery => {
                json!({"state":"free","reason":"The Mac runs on its battery"})
            }
            State::Other => {
                json!({"state":"free","reason":"Another program sets the fan"})
            }
            State::Failed(error) => json!({"state":"free","reason":error}),
        }
    }
}
