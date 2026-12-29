//! Which tokens can follow a beginning of a reply.

use crate::schema::Hold;
use crate::{Outline, Result};
use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{
    ApproximateTokEnv, InferenceCapabilities, SimpleVob, TokEnv, TokRxInfo, TokTrie,
};
use llguidance::{Matcher, ParserFactory};
use std::sync::Arc;

/// Tokens that share a word of a mask.
const WORD: usize = u32::BITS as usize;

/// Tokens inside a JSON string, whose mask is ready in advance. More such sets make strings
/// with a limit no faster, and each takes about 15 MB.
const STRING: &str = r#"[^"\\\x00-\x1F\x7F]{1,30}"#;

/// The control tokens that a rule places or refuses.
#[derive(Debug, Clone, PartialEq)]
pub struct Marks {
    /// Ends the reasoning.
    pub think_end: u32,
    pub tool_call: u32,
    pub tool_call_end: u32,
    /// Those that end a reply. A finished answer takes the first one.
    pub ends: Vec<u32>,
    /// A `tool_call` inside the reasoning starts a call too.
    pub calls_in_reasoning: bool,
}

/// The tokens of a model, as the grammars of its replies read them.
pub struct Vocabulary {
    factory: ParserFactory,
    marks: Marks,
    count: usize,
}

impl Vocabulary {
    /// `bytes` gives the text of each of `count` tokens: `Ok` for one that ordinary text can
    /// become, `Err` for a control token, and an empty one for an ID that no reply uses.
    pub fn new(
        count: usize,
        marks: Marks,
        bytes: impl Fn(u32) -> std::result::Result<Vec<u8>, Vec<u8>>,
    ) -> Result<Self> {
        let words: Vec<_> = (0..count as u32)
            .map(|id| match bytes(id) {
                Ok(text) => text,
                Err(name) if name.is_empty() => name,
                // The mark keeps the spelling of a control token apart from ordinary text.
                Err(name) => [&[TokTrie::SPECIAL_TOKEN_MARKER], &name[..]].concat(),
            })
            .collect();
        let end = *marks
            .ends
            .first()
            .ok_or("A reply needs a token that ends it")?;
        let info = TokRxInfo::new(count as u32, end);
        let trie = TokTrie::from(&info, &words);
        let tokens: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory =
            ParserFactory::new(&tokens, InferenceCapabilities::default(), &[STRING.into()])
                .map_err(short)?;
        factory.quiet();
        Ok(Self {
            factory,
            marks,
            count,
        })
    }

    /// Compiles `outline`. `thinking` says that the reply starts inside the reasoning. An
    /// error names what the request declares and no grammar can hold.
    pub fn rule(&self, outline: &Outline, thinking: bool) -> Result<Rule> {
        // Only the library knows which patterns it can read.
        let matcher = self
            .matcher(outline, Hold::Known)
            .or_else(|error| self.matcher(outline, Hold::Shape).map_err(|_| error))?;
        let mut open = SimpleVob::alloc_ones(self.count);
        for &id in self.marks.ends.iter().chain([&self.marks.tool_call]) {
            open.disallow_token(id);
        }
        Ok(Rule {
            matcher,
            marks: self.marks.clone(),
            whole: outline.holds_all(),
            thinking,
            open: words(&open, self.count),
            start: 0,
            read: Vec::new(),
            count: self.count,
        })
    }
}

impl Vocabulary {
    fn matcher(&self, outline: &Outline, softest: Hold) -> Result<Matcher> {
        let grammar = TopLevelGrammar::from_lark(outline.grammar(&self.marks, softest)?);
        let matcher = Matcher::new(self.factory.create_parser(grammar));
        match matcher.get_error() {
            Some(error) => Err(format!(
                "The declared output is not supported: {}",
                short(error)
            )),
            None => Ok(matcher),
        }
    }
}

/// The first line of an error. The others show the reply, which belongs to the client.
fn short(error: impl ToString) -> String {
    let text = error.to_string();
    text.lines().next().unwrap_or_default().to_owned()
}

fn words(mask: &SimpleVob, count: usize) -> Vec<u32> {
    let mut words = mask.as_slice().to_vec();
    words.resize(count.div_ceil(WORD), 0);
    words
}

/// The rule of one reply.
pub struct Rule {
    matcher: Matcher,
    marks: Marks,
    /// Everything after the reasoning follows the grammar, and not only each call.
    whole: bool,
    thinking: bool,
    /// What the reasoning admits before an answer that has to come.
    open: Vec<u32>,
    /// Where in the reply the tokens start that the grammar has read, and those tokens.
    start: usize,
    read: Vec<u32>,
    count: usize,
}

impl std::fmt::Debug for Rule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rule")
            .field("whole", &self.whole)
            .field("start", &self.start)
            .field("read", &self.read.len())
            .finish_non_exhaustive()
    }
}

/// What a beginning of a reply admits next.
enum Place {
    Free,
    Reasoning,
    /// The grammar reads from this token on.
    Held(usize),
}

impl Rule {
    /// The tokens that can follow `reply`, a bit for each, the lowest of the first word for
    /// token 0. `None` admits all. A `reply` that breaks the rule itself admits none.
    ///
    /// The calls can come in any order. One that shares most of its reply with the last is
    /// fast, so the paths of a speculative pass cost little.
    pub fn admitted(&mut self, reply: &[u32]) -> Result<Option<Vec<u32>>> {
        let start = match self.place(reply) {
            Place::Free => return Ok(None),
            Place::Reasoning => return Ok(Some(self.open.clone())),
            Place::Held(start) => start,
        };
        let held = &reply[start..];
        let none = vec![0; self.count.div_ceil(WORD)];
        if held.iter().any(|id| self.marks.ends.contains(id)) || !self.follow(start, held)? {
            return Ok(Some(none));
        }
        let mask = self.matcher.compute_mask_or_eos().map_err(short)?;
        Ok(Some(words(&mask, self.count)))
    }

    fn place(&self, reply: &[u32]) -> Place {
        let marks = &self.marks;
        let answer = match self.thinking {
            true => reply
                .iter()
                .position(|&id| id == marks.think_end)
                .map(|at| at + 1),
            false => Some(0),
        };
        if self.whole {
            return answer.map_or(Place::Reasoning, Place::Held);
        }
        let from = if marks.calls_in_reasoning {
            Some(0)
        } else {
            answer
        };
        let Some(from) = from else { return Place::Free };
        let last = reply[from..]
            .iter()
            .rposition(|&id| id == marks.tool_call || id == marks.tool_call_end);
        match last.map(|at| from + at) {
            Some(at) if reply[at] == marks.tool_call => Place::Held(at + 1),
            _ => Place::Free,
        }
    }

    /// Brings the grammar to the end of `held`. False if that breaks it.
    fn follow(&mut self, start: usize, held: &[u32]) -> Result<bool> {
        let matcher = &mut self.matcher;
        let mut shared = 0;
        if start == self.start {
            shared = self
                .read
                .iter()
                .zip(held)
                .take_while(|(a, b)| a == b)
                .count();
        }
        if shared < self.read.len() {
            matcher.rollback(self.read.len() - shared).map_err(short)?;
            self.read.truncate(shared);
        }
        self.start = start;
        let more = &held[shared..];
        let taken = matcher.try_consume_tokens(more).map_err(short)?;
        self.read.extend(&more[..taken]);
        Ok(taken == more.len())
    }
}
