//! Copies of what a text leaves in the recurrent blocks and in the n-gram stage, the
//! only parts of a session that cannot go back.

use super::{invalid, Engine, Mix, Session, FLOAT, ROW};
use crate::engine::Aside;
use crate::metal::View;
use crate::ngram::history::REACH;
use crate::ngram::kernels::FACTORS;
use crate::ngram::store::Window;
use crate::prompt::recurrent::COPIED;
use crate::recurrent;
use std::io;

/// The state after the first `position` tokens of a text, with room for one of them.
/// `Engine::prompt_with_copies` fills it. It holds 66 MB.
pub struct Copy {
    pub position: usize,
    /// The state of every recurrent block, each with the raw inputs of its last tokens.
    blocks: View,
    /// The value rows and the factors of the last tokens of the n-gram stage.
    pub(super) ngram: [View; 2],
    /// Dropped after the memory that it counts.
    _aside: Option<Aside>,
}

impl Copy {
    /// The state of a recurrent block, and the raw inputs of its last three tokens.
    pub(super) fn block(&self, index: usize) -> io::Result<[View; 2]> {
        let state = recurrent::Recurrent::STATE_BYTES;
        let first = index * recurrent::COPY;
        Ok([
            self.blocks.part(first, state)?,
            self.blocks.part(first + state, recurrent::COPY - state)?,
        ])
    }
}

impl Engine {
    fn recurrent_blocks(&self) -> usize {
        self.kernels
            .blocks
            .iter()
            .filter(|block| matches!(block.mixer, Mix::Recurrent { .. }))
            .count()
    }

    /// The bytes of a copy.
    pub fn copy_bytes(&self) -> usize {
        self.recurrent_blocks() * recurrent::COPY + REACH * (ROW + FACTORS) * FLOAT
    }

    /// Up to `count` copies without a state. They are fewer if the plan has no room
    /// for them beside a full context. The expert store makes room for them, and for a
    /// text of `tokens` tokens in `session`.
    pub fn copies(
        &mut self,
        session: &mut Session,
        count: usize,
        tokens: u64,
    ) -> io::Result<Vec<Copy>> {
        let bytes = self.copy_bytes();
        let asides: Vec<_> = match &self.room {
            Some(room) => (0..count)
                .map_while(|_| room.aside(bytes as u64))
                .map(Some)
                .collect(),
            None => (0..count).map(|_| None).collect(),
        };
        self.make_room(session, tokens)?;
        let blocks = self.recurrent_blocks() * recurrent::COPY;
        asides
            .into_iter()
            .map(|aside| {
                let whole = self.device.buffer(bytes)?.whole();
                let values = REACH * ROW * FLOAT;
                Ok(Copy {
                    position: 0,
                    blocks: whole.part(0, blocks)?,
                    ngram: [
                        whole.part(blocks, values)?,
                        whole.part(blocks + values, bytes - blocks - values)?,
                    ],
                    _aside: aside,
                })
            })
            .collect()
    }

    /// Forgets the text of a session, also after an error, and keeps its memory for one
    /// of `tokens` tokens.
    pub fn restart(&self, session: &mut Session, tokens: u64) {
        session.tape.clear();
        session.ngram.history.clear();
        self.go_back(session, 0, Window::START, tokens);
    }

    /// Goes back to the first tokens of the text of a session, `text`, after which
    /// `copy` was taken. The keys and values after them stay until the next tokens
    /// write over them. Keeps memory for `tokens` tokens.
    pub fn resume(
        &self,
        session: &mut Session,
        copy: &Copy,
        text: &[u32],
        tokens: u64,
    ) -> io::Result<()> {
        if session.broken || copy.position != text.len() || copy.position > session.tokens as usize
        {
            return Err(invalid(format!(
                "A session of {} tokens does not go back to a copy at {}",
                session.tokens, copy.position
            )));
        }
        let reader = self
            .reader
            .as_ref()
            .ok_or_else(|| invalid("No prompt has filled the copy".into()))?;
        session.broken = true;
        let mut command = self.device.command()?;
        for index in 0..self.recurrent_blocks() {
            let [state, raw] = copy.block(index)?;
            for (from, to) in [
                (state, session.memory.state(index)),
                (raw, session.memory.tape(index)),
            ] {
                command.dispatch::<u32>(
                    &reader.kernels.recurrent.copy,
                    &[&from, &to],
                    &[],
                    from.length() / COPIED,
                );
            }
        }
        command.commit().wait()?;
        session.tape.resume();
        // SAFETY: every command of this session has ended.
        unsafe {
            let rows = [
                copy.ngram[0].read(0, REACH * ROW),
                copy.ngram[1].read(0, REACH * FACTORS),
            ];
            session.ngram.restart(&rows);
        }
        let window = text
            .iter()
            .fold(Window::START, |window, &token| window.then(token));
        self.go_back(session, text.len(), window, tokens);
        Ok(())
    }

    fn go_back(&self, session: &mut Session, position: usize, window: Window, tokens: u64) {
        session.open = None;
        session.broken = false;
        session.window = window;
        session.tokens = position as u32;
        let tokens = tokens.max(position as u64);
        session.cache.release(tokens);
        if let Some(share) = &mut session.share {
            share.give(tokens);
        }
    }
}

const _: () = assert!(
    recurrent::Recurrent::STATE_BYTES.is_multiple_of(COPIED)
        && recurrent::COPY.is_multiple_of(COPIED)
);
