//! Writes grammars in the Lark form of `llguidance`.

use serde_json::Value;

/// The rules of a grammar, one a line.
#[derive(Debug, Default)]
pub struct Text {
    lines: String,
    count: usize,
}

/// A text that has to appear as it is.
pub fn literal(text: &str) -> String {
    Value::from(text).to_string()
}

impl Text {
    fn add(&mut self, letter: char, options: &str, body: &str) -> String {
        let name = format!("{letter}{}", self.count);
        self.count += 1;
        self.lines += &format!("{name}{options}: {body}\n");
        name
    }

    /// The bytes written so far.
    pub fn len(&self) -> usize {
        self.lines.len()
    }

    /// A new rule, by its name.
    pub fn rule(&mut self, body: &str) -> String {
        self.add('r', "", body)
    }

    /// One of several.
    pub fn choice(&mut self, choices: &[String]) -> String {
        self.rule(&choices.join(" | "))
    }

    /// Any text up to the first `end`, and that end.
    pub fn up_to(&mut self, end: &str) -> String {
        self.lazy("/(?s:.*)/", end)
    }

    /// As `up_to`, for a text that `body` describes. It has to match every beginning of
    /// what it matches, or the text can pass its first `end`.
    pub fn lazy(&mut self, body: &str, end: &str) -> String {
        let options = format!("[suffix={}]", literal(end));
        self.add('r', &options, body)
    }

    /// A single piece of text that a regular expression describes.
    pub fn terminal(&mut self, body: &str) -> String {
        self.add('T', "", body)
    }

    /// The whole grammar, which starts with `start`.
    pub fn finish(self, start: &str) -> String {
        format!("start: {start}\n{}", self.lines)
    }
}
