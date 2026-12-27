//! The tokens that a run guesses from beside a leading range of the head.
//!
//! A reply repeats its own words, and the tokens that the target ranks high now
//! often come later. A list of both lets a run read a small part of the head
//! (`../../../draft.md`). The list depends on the text of one request only, so a
//! seed gives the same guesses whatever the process did before.

use super::{Vocabulary, TILE};

/// Rows of the table that holds the head's rows of the listed tokens.
pub const LISTED: usize = 4096;
/// The ID of an empty row. No score of it counts.
pub const NOBODY: u32 = u32::MAX;
/// Rows that a cycle can add: the best 20 tokens of 16 rows and the kept ones. A
/// run encoded before they are known reads as many more.
const ROOM: usize = 16 * 20 + 8;
/// Tiles of the table that a run reads come in steps, so that runs one after
/// another mostly read as many.
const STEP: usize = 16;
/// Rows that make place at once when the table is full.
const EVICTED: usize = 64;
/// Tokens of the text that choose the range, and how many of them it may miss.
const RECENT: u32 = 32;
const MOST_MISSED: u32 = 1;

/// What a run reads of the head: a range, and tiles of the table of listed tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub range: Vocabulary,
    pub tiles: usize,
}

impl From<Vocabulary> for Span {
    /// Without a list.
    fn from(range: Vocabulary) -> Self {
        Self { range, tiles: 0 }
    }
}

/// Host state of the table. `Draft` copies the rows.
#[derive(Debug, Clone)]
pub struct List {
    /// The token of each row.
    ids: Vec<u32>,
    /// For each token, its row plus one, or 0.
    rows: Vec<u16>,
    /// When a row was last seen, for the choice of those that go.
    seen: Vec<u64>,
    clock: u64,
    free: Vec<u16>,
    used: usize,
    /// Rows with another token than at the last call of `changes`.
    changed: Vec<u16>,
    /// A bit for each of the last tokens, set where a range and the list lacked it.
    missed: [u32; RANGES.len()],
}

/// The ranges that a list goes with, the smallest first.
const RANGES: [Vocabulary; 2] = [Vocabulary::Listed, Vocabulary::Narrow];

impl Default for List {
    fn default() -> Self {
        Self {
            ids: vec![NOBODY; LISTED], rows: vec![0; Vocabulary::SPECIAL as usize], seen: vec![0; LISTED], clock: 0,
            free: Vec::new(), used: 0, changed: Vec::new(), missed: [0; RANGES.len()],
        }
    }
}

impl List {
    /// Forgets the text before and takes the tokens of a prompt.
    pub fn start(&mut self, prompt: &[u32]) {
        for id in self.ids[..self.used].iter_mut().filter(|id| **id != NOBODY) {
            self.rows[*id as usize] = 0;
            *id = NOBODY;
        }
        (self.used, self.clock, self.missed) = (0, 0, [0; RANGES.len()]);
        self.free.clear();
        self.changed.clear();
        self.offer(prompt.iter().copied());
    }

    /// Takes a text whose first tokens the list has already, as many as `followed`.
    /// Without any, or when the text was cut back, the list starts again.
    pub fn go_on(&mut self, text: &[u32], followed: Option<usize>) {
        match followed.and_then(|followed| text.get(followed..)) {
            Some(new) => self.follow(new),
            None => self.start(text),
        }
    }

    /// The next tokens of the text. Call it before `offer` with the target's
    /// choices in the same places, or no token would ever count as missed.
    pub fn follow(&mut self, tokens: &[u32]) {
        for &token in tokens {
            let listed = self.contains(token);
            for (missed, range) in self.missed.iter_mut().zip(RANGES) {
                *missed = *missed << 1 | u32::from(!listed && !range.contains(token));
            }
            self.offer([token]);
        }
    }

    /// Tokens that may come soon.
    pub fn offer(&mut self, tokens: impl IntoIterator<Item = u32>) {
        self.clock += 1;
        for token in tokens {
            if Vocabulary::Listed.contains(token) {
                continue;
            }
            let row = match self.rows[token as usize] {
                0 => self.take(token),
                row => usize::from(row) - 1,
            };
            self.seen[row] = self.clock;
        }
    }

    fn take(&mut self, token: u32) -> usize {
        if self.free.is_empty() && self.used == LISTED {
            let mut oldest: Vec<u16> = (0..LISTED as u16).collect();
            // The row breaks ties, so that the choice is the same in every run.
            oldest.select_nth_unstable_by_key(EVICTED - 1, |&row| (self.seen[usize::from(row)], row));
            oldest.truncate(EVICTED);
            oldest.sort_unstable();
            for &row in &oldest {
                let id = std::mem::replace(&mut self.ids[usize::from(row)], NOBODY);
                self.rows[id as usize] = 0;
            }
            self.free = oldest;
        }
        let row = self.free.pop().map_or(self.used, usize::from);
        self.used = self.used.max(row + 1);
        self.ids[row] = token;
        self.rows[token as usize] = row as u16 + 1;
        self.changed.push(row as u16);
        row
    }

    pub fn contains(&self, token: u32) -> bool {
        self.rows.get(token as usize).is_some_and(|&row| row != 0)
    }

    /// The smallest range that, with the list, missed at most one of the last 32
    /// tokens. A text that the list does not fit reads what it needs.
    pub fn range(&self) -> Vocabulary {
        const { assert!(RECENT == u32::BITS) };
        RANGES.into_iter().zip(self.missed).find(|(_, missed)| missed.count_ones() <= MOST_MISSED)
            .map_or(Vocabulary::Whole, |(range, _)| range)
    }

    /// What the next run reads, with room for the rows of one more cycle.
    pub fn span(&self) -> Span {
        let range = self.range();
        let rows = if RANGES.contains(&range) { (self.used + ROOM).min(LISTED) } else { 0 };
        Span { range, tiles: rows.div_ceil(TILE).next_multiple_of(STEP) }
    }

    /// Whether a run encoded for `span` still guesses as one encoded now.
    pub fn fits(&self, span: Span) -> bool {
        span.range == self.range() && (span.range == Vocabulary::Whole || self.used <= span.tiles * TILE)
    }

    /// The token of each row.
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// The rows that got a token since the last call.
    pub fn changes(&mut self) -> Vec<u16> {
        std::mem::take(&mut self.changed)
    }
}
