//! Cuts text into the pieces that the merges run on, by the pattern that Splash gives
//! this model (`../../../prompt.md`):
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//! | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! The first alternative that matches wins, as in the regular expression.

use super::unicode::{LETTERS, NUMBERS};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    /// A letter or a mark.
    Letter,
    Number,
    /// A carriage return or a line feed.
    Break,
    Space,
    Other,
}

fn within(ranges: &[(u32, u32)], code: u32) -> bool {
    let after = ranges.partition_point(|&(first, _)| first <= code);
    after > 0 && code <= ranges[after - 1].1
}

fn class(c: char) -> Class {
    match c {
        'a'..='z' | 'A'..='Z' => Class::Letter,
        '0'..='9' => Class::Number,
        '\r' | '\n' => Class::Break,
        _ if c.is_whitespace() => Class::Space,
        _ if c.is_ascii() => Class::Other,
        _ if within(&LETTERS, c.into()) => Class::Letter,
        _ if within(&NUMBERS, c.into()) => Class::Number,
        _ => Class::Other,
    }
}

/// Bytes at the start of `text` whose characters pass `test`.
fn run(text: &str, test: impl Fn(Class) -> bool) -> usize {
    text.find(|c| !test(class(c))).unwrap_or(text.len())
}

fn letters(text: &str) -> usize {
    run(text, |class| class == Class::Letter)
}

/// Bytes of an ending such as `'s` or `'LL` at the start of `text`.
fn contraction(text: &str) -> Option<usize> {
    let mut chars = text.strip_prefix('\'')?.chars();
    let first = chars.next()?;
    Some(
        match (
            first.to_ascii_lowercase(),
            chars.next().map(|c| c.to_ascii_lowercase()),
        ) {
            // The long s is an s when case is ignored.
            ('s' | 't' | 'm' | 'd' | 'ſ', _) => 1 + first.len_utf8(),
            ('r' | 'v', Some('e')) | ('l', Some('l')) => 3,
            _ => return None,
        },
    )
}

/// Bytes of the first piece of `text`, which is not empty.
fn first(text: &str) -> usize {
    if let Some(end) = contraction(text) {
        return end;
    }
    let c = text.chars().next().expect("text is not empty");
    let (kind, rest) = (class(c), &text[c.len_utf8()..]);
    if matches!(kind, Class::Letter | Class::Space | Class::Other) {
        let end = letters(rest);
        if end > 0 || kind == Class::Letter {
            return c.len_utf8() + end;
        }
    }
    if kind == Class::Number {
        return c.len_utf8();
    }
    let other = usize::from(c == ' ');
    let end = other + run(&text[other..], |class| class == Class::Other);
    if end > other {
        return end + run(&text[end..], |class| class == Class::Break);
    }
    // Only white space is left. It ends after its last line break, or before the
    // space that belongs to the word behind it.
    let end = run(text, |class| matches!(class, Class::Space | Class::Break));
    if let Some(last) = text[..end].rfind(['\r', '\n']) {
        return last + 1;
    }
    let last = text[..end].chars().next_back().map_or(0, char::len_utf8);
    if end == text.len() || end == last {
        end
    } else {
        end - last
    }
}

/// The pieces of `text` in order. Joined they are `text`.
pub fn pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (piece, after) = rest.split_at(first(rest));
        rest = after;
        Some(piece)
    })
}
