//! Counts what stores of several sizes miss, over recorded routes, the folders
//! that `routing.md` describes. No device. Issue #190.
//!
//!     cargo run --release --example store_sizes -- FOLDER... [--reply 1024] [--lent 576]
//!
//! It prints two tables of tab-separated values.
//!
//! - `reply`: experts missed in a pass of a reply after a prompt of so many tokens. The
//!   prompt leaves the store alone, but for `--lent` slots that come back empty. `start` is
//!   a new process, which has the experts that the other texts used most, or one that gave a
//!   reply before. `primed` stores got the experts of the prompt's last 64 tokens.
//! - `prompt`: absent experts that the first group of four chunks of a prompt uses, in the
//!   mean of its blocks, and the last group.

use lwie_qwen4_metal::expert_store::{Recent, Replacement, ReplyUses, SavedUses};
use lwie_qwen4_metal::routing::store::{replacement, Load, Policy, Replay, Use};
use lwie_qwen4_metal::routing::{read, Session, KEYS};
use std::error::Error;
use std::ops::Range;
use std::path::Path;

/// Tokens of a prompt, and the slots of the module's plan there.
const POINTS: [(usize, usize); 6] = [
    (1_000, 9_404),
    (4_000, 9_378),
    (8_000, 9_378),
    (16_000, 9_351),
    (32_000, 9_351),
    (96_000, 8_993),
];
const SIZES: [usize; 6] = [8_960, 8_832, 8_704, 8_576, 8_448, 8_320];
/// The last one knows the future.
const RULES: [Policy; 5] = [
    Policy::Recent,
    Policy::Switching(256.0),
    Policy::Frequent(256.0),
    Policy::Frequent(4096.0),
    Policy::Optimum,
];
const ROWS: [usize; 3] = [1, 4, 8];
/// Tokens of a session whose uses the file of a new process gets as one reply.
const REPLY: usize = 8192;
const GROUP: usize = 4 * 2048;
const PRIMED: usize = 64;

struct Store {
    rule: Box<dyn Replacement>,
    loads: usize,
}

impl Store {
    fn new(mut rule: Box<dyn Replacement>, slots: usize, best: &[u32]) -> Self {
        let mut held = vec![false; KEYS];
        let even = (0..KEYS as u32).map(|at| at % 40 * 256 + at / 40);
        let mut keys: Vec<_> = best
            .iter()
            .copied()
            .chain(even)
            .filter(|&key| !std::mem::replace(&mut held[key as usize], true))
            .take(slots)
            .collect();
        // The first of the list leaves first.
        keys.reverse();
        rule.fill(&keys);
        Self { rule, loads: 0 }
    }

    fn load(&mut self, load: &Load, uses: &[Use]) -> usize {
        let (mut missed, mut evicted) = (Vec::new(), Vec::new());
        self.rule
            .load(self.loads, load, uses, &mut missed, &mut evicted);
        self.loads += 1;
        missed.len()
    }

    fn read(&mut self, replay: &Replay) -> usize {
        replay
            .loads
            .iter()
            .map(|load| self.load(load, &replay.uses[load.uses.clone()]))
            .sum()
    }
}

fn part(session: &Session, tokens: Range<usize>) -> Session {
    let row = session.experts.len() / session.tokens.len();
    Session {
        name: session.name.clone(),
        prompt: 0,
        tokens: session.tokens[tokens.clone()].to_vec(),
        experts: session.experts[tokens.start * row..tokens.end * row].to_vec(),
        predictions: None,
    }
}

fn passes(session: &Session, tokens: Range<usize>, rows: usize) -> Replay {
    Replay::new(&[part(session, tokens)], 0, rows, rows)
}

/// The uses of every text but one, the experts used most first.
fn others(sessions: &[Session], but: usize) -> Vec<u32> {
    let mut saved = SavedUses::new(0);
    for (_, session) in sessions
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != but)
    {
        for from in (0..session.tokens.len()).step_by(REPLY) {
            let (replay, mut uses) = (
                passes(session, from..session.tokens.len().min(from + REPLY), 16),
                ReplyUses::default(),
            );
            replay
                .loads
                .iter()
                .for_each(|load| uses.add(load, &replay.uses[load.uses.clone()]));
            saved.add(&uses);
        }
    }
    saved.best()
}

/// Absent experts of a block of a group, in the mean of the blocks.
fn absent(store: &Store, session: &Session, tokens: Range<usize>) -> f64 {
    let rows = tokens.len();
    let replay = passes(session, tokens, rows);
    let count = replay
        .uses
        .iter()
        .filter(|one| !store.rule.holds(one.key))
        .count();
    count as f64 / replay.loads.len() as f64
}

fn count(
    session: &Session,
    best: &[u32],
    prompt: usize,
    planned: usize,
    reply: usize,
    lent: usize,
) {
    // An earlier reply of the conversation, which ended 1,024 tokens before the prompt does.
    let earlier =
        (prompt >= 4_000).then(|| passes(session, prompt - 1_024 - reply..prompt - 1_024, 8));
    let primed = passes(session, prompt - PRIMED..prompt, 1);
    for (start, earlier) in [("new", None), ("after a reply", earlier.as_ref())] {
        if start != "new" && earlier.is_none() {
            continue;
        }
        let ready = |rule, slots| {
            let mut store = Store::new(rule, slots, best);
            earlier.iter().for_each(|earlier| {
                store.read(earlier);
            });
            store
        };
        let recent = |slots| Box::new(Recent::new(slots)) as Box<dyn Replacement>;
        for slots in [planned].into_iter().chain(SIZES) {
            let store = ready(recent(slots), slots);
            let last = prompt.saturating_sub(GROUP)..prompt;
            println!(
                "prompt\t{}\t{prompt}\t{slots}\t{start}\t{:.1}\t{:.1}",
                session.name,
                absent(&store, session, 0..prompt.min(GROUP)),
                absent(&store, session, last),
            );
            for hand in [false, true] {
                let missed = ROWS.map(|rows| {
                    let mut store = ready(recent(slots), slots);
                    store.rule.resize(slots - lent, &mut Vec::new());
                    if hand {
                        store.read(&primed);
                    }
                    store.rule.resize(slots, &mut Vec::new());
                    let replay = passes(session, prompt..prompt + reply, rows);
                    format!(
                        "{:.2}",
                        store.read(&replay) as f64 / reply.div_ceil(rows) as f64
                    )
                });
                println!(
                    "reply\t{}\t{prompt}\t{slots}\t{start}\tRecent{}\t{}",
                    session.name,
                    if hand { ", primed" } else { "" },
                    missed.join("\t")
                );
            }
        }
        // Other rules do not know the text before the reply: only a new process, and no loan.
        if start == "new" {
            for slots in [planned, SIZES[2], SIZES[5]] {
                for policy in &RULES {
                    let missed = ROWS.map(|rows| {
                        let replay = passes(session, prompt..prompt + reply, rows);
                        let mut store =
                            Store::new(replacement(policy, slots, &replay), slots, best);
                        format!(
                            "{:.2}",
                            store.read(&replay) as f64 / reply.div_ceil(rows) as f64
                        )
                    });
                    println!(
                        "reply\t{}\t{prompt}\t{slots}\tnew, nothing lent\t{policy:?}\t{}",
                        session.name,
                        missed.join("\t")
                    );
                }
            }
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let (mut folders, mut reply, mut lent) = (Vec::new(), 1024, 576);
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        let place = match argument.as_str() {
            "--reply" => &mut reply,
            "--lent" => &mut lent,
            _ => {
                folders.push(argument);
                continue;
            }
        };
        *place = arguments
            .next()
            .ok_or_else(|| format!("{argument} needs a value"))?
            .parse()?;
    }
    let mut sessions = Vec::new();
    for folder in &folders {
        sessions.extend(read(Path::new(folder))?);
    }
    if sessions.is_empty() {
        return Err("Pass folders of recorded routes".into());
    }
    println!("# reply\ttext\tprompt\tslots\tstart\trule\tmissed in a pass of 1 row\tof 4\tof 8");
    println!("# prompt\ttext\tprompt\tslots\tstart\tabsent in the first group\tin the last");
    for (index, session) in sessions.iter().enumerate() {
        let best = others(&sessions, index);
        for (prompt, planned) in POINTS
            .into_iter()
            .filter(|(prompt, _)| prompt + reply <= session.tokens.len())
        {
            count(session, &best, prompt, planned, reply, lent);
        }
    }
    Ok(())
}
