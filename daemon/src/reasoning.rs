//! Tells the reasoning of a reply from its answer.

/// What a module that knows it puts before a reply that starts with reasoning.
pub const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";

/// Splits the text of a reply at the end of its reasoning.
#[derive(Default)]
pub struct Split {
    thinking: bool,
    /// The reasoning has ended and the answer has no text yet.
    fresh: bool,
    /// Text that can be the start of the end mark.
    held: String,
    /// Tokens of the reasoning, its end mark included.
    pub tokens: u64,
}

/// A piece of the reply.
#[derive(Debug, Default, PartialEq)]
pub struct Piece {
    pub reasoning: String,
    pub answer: String,
}

impl Piece {
    pub fn add(&mut self, next: Self) {
        self.reasoning.push_str(&next.reasoning);
        self.answer.push_str(&next.answer);
    }
}

impl Split {
    /// The reply starts with reasoning.
    pub fn open(&mut self) {
        self.thinking = true;
    }

    /// Takes the text of one token.
    pub fn token(&mut self, text: &str) -> Piece {
        self.tokens += u64::from(self.thinking);
        self.text(text)
    }

    /// Takes text that belongs to no new token.
    pub fn text(&mut self, text: &str) -> Piece {
        if !self.thinking {
            return Piece {
                reasoning: String::new(),
                answer: self.answer(text),
            };
        }
        self.held.push_str(text);
        if let Some(at) = self.held.find(CLOSE) {
            let held = std::mem::take(&mut self.held);
            (self.thinking, self.fresh) = (false, true);
            return Piece {
                reasoning: held[..at].to_owned(),
                answer: self.answer(&held[at + CLOSE.len()..]),
            };
        }
        let free = (0..self.held.len())
            .find(|&at| self.held.is_char_boundary(at) && CLOSE.starts_with(&self.held[at..]))
            .unwrap_or(self.held.len());
        Piece {
            reasoning: self.held.drain(..free).collect(),
            answer: String::new(),
        }
    }

    /// The last text, and what was held back. Nothing comes after it.
    pub fn end(&mut self, tail: &str) -> Piece {
        let mut last = self.text(tail);
        last.reasoning.push_str(&std::mem::take(&mut self.held));
        last
    }

    /// Without the line breaks between the reasoning and the answer.
    fn answer(&mut self, text: &str) -> String {
        let text = if self.fresh {
            text.trim_start_matches('\n')
        } else {
            text
        };
        self.fresh &= text.is_empty();
        text.to_owned()
    }
}
