//! The session that stays between two requests, with the copies that let the next
//! prompt start inside the text. `../prefix.rs` plans what a prompt reuses.

use super::device::{start_prompt, Begun, Guesser, Unread};
use crate::draft::WINDOW;
use crate::engine::{Copy, Engine, Session};
use crate::metal::Device;
use crate::output::{penalties::Penalties, Candidate};
use crate::prefix::{self, Held, Start};
use crate::prompt::Options;
use std::io;
use std::time::{Duration, Instant};

/// A prompt, and what the caller knows of the next ones.
#[derive(Debug, Clone, Copy)]
pub struct Prompt<'a> {
    pub tokens: &'a [u32],
    /// As `prefix::Request::stable`.
    pub stable: &'a [usize],
    /// As `prefix::Request::exact`.
    pub exact: bool,
    /// Those of the reply. They come anew with each prompt, over its whole text.
    pub penalties: Penalties,
}

/// What reading a prompt gave.
#[derive(Debug)]
pub struct Read {
    /// The best tokens to follow.
    pub best: Vec<Candidate>,
    /// Tokens that were there already.
    pub reused: usize,
    /// The time until the first token was read: to make or take back a session, and to
    /// make room for the copies.
    pub before: Duration,
    /// The prompt pass, and the step of the last token if the pass has not read it.
    pub pass: Duration,
    pub steps: Duration,
    /// For `Joined::after`, before the first pass of the reply.
    pub unread: Unread,
}

/// The text of one engine and one draft.
pub struct Conversation {
    session: Option<Session>,
    /// The tokens that the session has read.
    text: Vec<u32>,
    whole: usize,
    /// As `prefix::Held::few`.
    few: bool,
    copies: Vec<Copy>,
    /// The memory of a copy that no text needs now. The next prompt with a copy takes it,
    /// and so spends no time on new memory.
    spare: Option<Copy>,
    limit: usize,
    /// False from the start of a prompt to the end of its reply, so what an error
    /// leaves is not used again.
    ended: bool,
}

impl Conversation {
    /// Keeps up to `limit` copies. 0 reuses nothing of a text, only its memory.
    pub fn new(limit: usize) -> Self {
        Self {
            session: None,
            text: Vec::new(),
            whole: 0,
            few: false,
            copies: Vec::new(),
            spare: None,
            limit,
            ended: false,
        }
    }

    /// Reads a prompt, but for what it shares with the text before. `end` has to
    /// follow after the reply, or the next prompt starts from nothing.
    pub fn read(
        &mut self,
        device: &Device,
        engine: &mut Engine,
        guesser: &mut impl Guesser,
        prompt: Prompt<'_>,
        options: &Options,
    ) -> io::Result<Read> {
        let start = Instant::now();
        let Prompt {
            tokens,
            stable,
            exact,
            penalties,
        } = prompt;
        if tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prompt needs a token",
            ));
        }
        if !std::mem::take(&mut self.ended) {
            // Before the next session, so that both do not hold memory at once.
            *self = Self::new(self.limit);
        }
        let mut session = match self.session.take() {
            Some(session) => session,
            None => engine.session()?,
        };
        let positions: Vec<_> = self.copies.iter().map(|copy| copy.position).collect();
        let held = Held {
            text: &self.text,
            whole: self.whole,
            few: self.few,
            copies: &positions,
            window: guesser.held(),
        };
        let request = prefix::Request {
            prompt: tokens,
            stable,
            exact,
            window: WINDOW,
            step: options.copy_step(),
            few: options.own_bits(),
            limit: self.limit,
        };
        let plan = prefix::plan(&held, &request);
        let count = tokens.len() as u64;
        match plan.start {
            Start::Empty => engine.restart(&mut session, count),
            Start::Copy(index) => engine.resume(
                &mut session,
                &self.copies[index],
                &tokens[..plan.reused],
                count,
            )?,
            Start::End => (),
        }
        engine.penalize(&mut session, penalties, tokens)?;

        // The memory of the copies that go serves the new ones, one more stays for the next
        // prompt, and the rest goes back.
        let (mut kept, mut free) = (Vec::new(), Vec::from_iter(self.spare.take()));
        for (index, copy) in self.copies.drain(..).enumerate() {
            if plan.keep.contains(&index) {
                &mut kept
            } else {
                &mut free
            }
            .push(copy);
        }
        let spare = free.drain(plan.make.len().min(free.len())..).next();
        let more = plan.make.len() - free.len();
        if more > 0 {
            free.extend(engine.copies(&mut session, more, count)?);
        }
        // With less room than planned, the first positions go without.
        let positions = &plan.make[plan.make.len() - free.len()..];
        free.iter_mut()
            .zip(positions)
            .for_each(|(copy, &position)| copy.position = position);

        // The form of the kernels does not count the last token, which can take a step.
        let last = tokens.len() - 1;
        let options = if exact {
            options.as_whole(last, last - plan.reused)
        } else {
            *options
        };
        let before = start.elapsed();
        let begun = start_prompt(
            device,
            engine,
            &mut session,
            guesser,
            &tokens[plan.reused..],
            Some(&options),
            &free,
        )?;
        kept.append(&mut free);
        (self.copies, self.whole, self.few, self.session, self.spare) =
            (kept, plan.whole, plan.few, Some(session), spare);
        let Begun {
            best,
            unread,
            pass,
            steps,
        } = begun;
        Ok(Read {
            best,
            reused: plan.reused,
            before,
            pass,
            steps,
            unread,
        })
    }

    /// The session of the last prompt, for its reply.
    pub fn session(&mut self) -> Option<&mut Session> {
        self.session.as_mut()
    }

    /// The reply has ended without an error. `text` is the prompt with the reply, and
    /// can have tokens at its end that the session has not read.
    pub fn end(&mut self, mut text: Vec<u32>) {
        let read = self
            .session
            .as_ref()
            .map_or(0, |session| session.tokens() as usize);
        self.ended = read > 0 && read <= text.len();
        text.truncate(read);
        self.text = text;
    }

    /// The tokens that a prompt without a seed can go on from. None after an error, or
    /// when nothing is reused.
    pub fn text(&self) -> &[u32] {
        if self.ended && self.limit > 0 {
            &self.text
        } else {
            &[]
        }
    }

    /// The copies whose memory the conversation holds, with one that no text needs.
    pub fn held(&self) -> usize {
        self.copies.len() + usize::from(self.spare.is_some())
    }

    /// The positions of the copies, ascending.
    pub fn copies(&self) -> impl Iterator<Item = usize> + '_ {
        self.copies.iter().map(|copy| copy.position)
    }
}
