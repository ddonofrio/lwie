//! What happens to the fans, moment by moment.

use crate::Result;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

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
    /// The machine slept since the last check. That can give the fans back to macOS.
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

/// Who has the fans during a hold.
enum Seen {
    Ours,
    Automatic,
    Other,
}

/// What a hold owes to macOS until it gives the fans back.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Debt {
    /// The fans were automatic a moment ago, so any other state is from this program.
    Taking,
    /// Only a fan that still has what a hold sets is from this program.
    Holding,
}

/// Checks between two tries of a hold that failed.
const PATIENCE: u32 = 30;
/// How often a hold starts again at once when macOS takes a fan back in the middle of it.
const MOST_AGAIN: u32 = 5;
/// How long the controller can take to show a new speed. It took up to 0.2 s on an M5 Pro.
const SETTLE: Duration = Duration::from_secs(1);
/// The same for the end of a hold, which took 3 ms.
const LEAVE: Duration = Duration::from_millis(100);
const STUCK: &str = "The fan does not go back to macOS yet";

/// Holds the fans while there are holders, and gives back only what is still its own.
pub struct Keeper<F> {
    fans: F,
    state: State,
    debt: Option<Debt>,
    /// The debt as a file, for a helper that starts after a crash.
    marker: PathBuf,
    /// One bit for each fan with a release that did not end. It is from this program until
    /// it reads as automatic, whatever its target says.
    tried: u64,
    /// Checks since the hold failed.
    waited: u32,
    again: u32,
}

impl<F: Fans> Keeper<F> {
    /// Gives back the fans first if an earlier helper ended without doing so.
    pub fn new(fans: F, marker: PathBuf) -> Self {
        let debt = match std::fs::read(&marker) {
            Ok(text) if text == b"holding" => Some(Debt::Holding),
            Ok(_) => Some(Debt::Taking),
            Err(_) => None,
        };
        let mut keeper = Self {
            fans,
            state: State::Free,
            debt,
            marker,
            tried: 0,
            waited: 0,
            again: 0,
        };
        for _ in 0..20 {
            if keeper.release() {
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        keeper
    }

    /// Whether macOS has every fan that this program ever took.
    pub fn is_settled(&self) -> bool {
        self.debt.is_none()
    }

    /// Brings the fans to what `now` asks for. True if the state is another one than before.
    pub fn check(&mut self, now: Moment) -> bool {
        let before = self.state.clone();
        if now.holders == 0 || now.on_battery {
            self.again = 0;
            self.state = match self.release() {
                false => State::Failed(STUCK.into()),
                true if now.holders == 0 => State::Free,
                true => State::Battery,
            };
            return self.state != before;
        }
        if now.slept {
            self.again = 0;
        }
        // Whatever ended a hold, its rest goes back first, at every check until it does.
        if !matches!(self.state, State::Held { .. }) && !self.release() {
            self.state = State::Failed(STUCK.into());
            return self.state != before;
        }
        match &self.state {
            State::Free | State::Battery => self.take(),
            State::Held { .. } => match self.seen() {
                Seen::Ours => (),
                // macOS took it back, as it does in a sleep.
                Seen::Automatic if self.again < MOST_AGAIN => {
                    self.again += 1;
                    self.take();
                }
                Seen::Automatic => {
                    self.release();
                    self.waited = 0;
                    self.state = State::Failed("macOS takes the fan back".into());
                }
                Seen::Other => {
                    self.release();
                    self.state = State::Other;
                }
            },
            // A sleep resets the fans, whoever had them.
            State::Other if now.slept => self.take(),
            State::Other => (),
            State::Failed(_) => {
                self.waited += 1;
                if now.slept || self.waited >= PATIENCE {
                    self.take();
                }
            }
        }
        self.state != before
    }

    fn seen(&mut self) -> Seen {
        let mut seen = Seen::Ours;
        for fan in 0..self.fans.count() {
            match self.fans.read(fan) {
                Ok(fan) if fan.manual && !fan.is_ours() => return Seen::Other,
                Ok(fan) if !fan.manual => seen = Seen::Automatic,
                // A reading that fails once says nothing about who has the fan.
                _ => (),
            }
        }
        seen
    }

    fn take(&mut self) {
        self.waited = 0;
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
        if !self.release() {
            return Err(STUCK.into());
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
        // Without the file a crash would leave the fans as they are then.
        self.owe(Debt::Taking)?;
        for (fan, reading) in readings.iter().enumerate() {
            self.fans.hold(fan, reading.most)?;
            if !self.shows(fan, SETTLE, Reading::is_ours) {
                return Err("The fan did not take its maximum".into());
            }
        }
        self.owe(Debt::Holding)?;
        let most = readings.iter().map(|fan| fan.most).fold(0., f64::max);
        Ok(State::Held { most })
    }

    /// Whether the fan reads as `done` within `time`.
    fn shows(&mut self, fan: usize, time: Duration, done: impl Fn(&Reading) -> bool) -> bool {
        let start = Instant::now();
        loop {
            if self.fans.read(fan).is_ok_and(|own| done(&own)) {
                return true;
            }
            if start.elapsed() >= time {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn owe(&mut self, debt: Debt) -> Result<()> {
        let text = match debt {
            Debt::Taking => "taking",
            Debt::Holding => "holding",
        };
        std::fs::write(&self.marker, text)
            .map_err(|e| format!("{}: {e}", self.marker.display()))?;
        self.debt = Some(debt);
        Ok(())
    }

    /// Gives back each fan that is still from this program. False while one refuses. The
    /// debt then stays, and the next check tries again.
    fn release(&mut self) -> bool {
        let Some(debt) = self.debt else { return true };
        // No fan to be seen is no proof that all of them went back.
        let mut done = self.fans.count() > 0;
        for fan in 0..self.fans.count() {
            let bit = 1 << (fan % 64);
            let tried = self.tried & bit != 0;
            let ours = |own: &Reading| match debt {
                _ if tried => own.manual,
                Debt::Taking => own.manual,
                Debt::Holding => own.is_ours(),
            };
            done &= match self.fans.read(fan) {
                // A write that macOS accepts can still have no effect.
                Ok(own) if ours(&own) => {
                    self.tried |= bit;
                    self.fans.free(fan).is_ok() && self.shows(fan, LEAVE, |own| !own.manual)
                }
                Ok(_) => true,
                Err(_) => false,
            };
        }
        if done {
            self.tried = 0;
            self.debt = None;
            let _ = std::fs::remove_file(&self.marker);
        }
        done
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
