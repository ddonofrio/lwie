//! The tokenizer of the model file, by the rules of `../../../prompt.md`.
//!
//! Text becomes ordinary tokens only. A control token spelled in it stays text, and the
//! caller places the real ones by their ID. The tables hold each token's bytes once and
//! numbers for the rest, about 11 MB, because every byte here is taken from the experts.

pub mod split;
mod unicode;

use crate::gguf::{Directory, Header};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{self, BufReader, Seek, SeekFrom};

pub const END_OF_TEXT: u32 = 248_044;
pub const IM_START: u32 = 248_045;
pub const IM_END: u32 = 248_046;
pub const TOOL_CALL: u32 = 248_058;
pub const TOOL_CALL_END: u32 = 248_059;
pub const TOOL_RESPONSE: u32 = 248_066;
pub const TOOL_RESPONSE_END: u32 = 248_067;
pub const THINK: u32 = 248_068;
pub const THINK_END: u32 = 248_069;

/// The control tokens that a prompt or a reply uses, with their text.
pub const CONTROLS: [(u32, &str); 9] = [
    (END_OF_TEXT, "<|endoftext|>"),
    (IM_START, "<|im_start|>"),
    (IM_END, "<|im_end|>"),
    (TOOL_CALL, "<tool_call>"),
    (TOOL_CALL_END, "</tool_call>"),
    (TOOL_RESPONSE, "<tool_response>"),
    (TOOL_RESPONSE_END, "</tool_response>"),
    (THINK, "<think>"),
    (THINK_END, "</think>"),
];

/// Whether `id` ends a reply. Splash stops at these two, also inside the reasoning.
pub fn ends_reply(id: u32) -> bool {
    matches!(id, END_OF_TEXT | IM_END)
}

/// `token_type` of a token that ordinary text can become.
const ORDINARY: u64 = 1;
const NONE: u32 = u32::MAX;
/// Where a GGUF file states how many metadata entries follow.
const ENTRIES: u64 = 16;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// The character that stands for each byte in a stored token (GPT-2).
fn alphabet() -> [char; 256] {
    let mut next = 256;
    std::array::from_fn(|byte| {
        let code = match byte as u32 {
            plain @ (33..=126 | 161..=172 | 174..=255) => plain,
            _ => {
                next += 1;
                next - 1
            }
        };
        char::from_u32(code).expect("a code below 324 is a character")
    })
}

fn hash(bytes: impl IntoIterator<Item = u8>) -> usize {
    let hash = bytes
        .into_iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
        });
    (hash ^ hash >> 32) as usize
}

/// Open addressing over numbers whose keys live elsewhere. At most half full.
struct Table(Vec<u32>);

impl Table {
    fn new(count: usize) -> Self {
        Self(vec![NONE; (2 * count).next_power_of_two()])
    }

    /// The place of the entry that `same` accepts, or the free place for it.
    fn place(&self, hash: usize, same: impl Fn(u32) -> bool) -> usize {
        let mask = self.0.len() - 1;
        let mut at = hash & mask;
        while self.0[at] != NONE && !same(self.0[at]) {
            at = (at + 1) & mask;
        }
        at
    }
}

pub struct Tokenizer {
    /// The bytes of every token, one after the other, and where each ends.
    bytes: Vec<u8>,
    ends: Vec<u32>,
    /// Ordinary tokens by their bytes.
    words: Table,
    /// Merges by their pair of tokens, in order of rank, and what each makes.
    merges: Table,
    pairs: Vec<[u32; 2]>,
    merged: Vec<u32>,
    /// The token of each single byte.
    singles: [u32; 256],
}

/// Builds the tables from the three lists of the file.
struct Builder {
    tokenizer: Tokenizer,
    /// The byte of each character of the alphabet.
    values: [Option<u8>; 324],
    scratch: Vec<u8>,
}

impl Builder {
    fn new() -> Self {
        let mut values = [None; 324];
        for (byte, c) in alphabet().into_iter().enumerate() {
            values[c as usize] = Some(byte as u8);
        }
        Self {
            tokenizer: Tokenizer {
                bytes: Vec::new(),
                ends: Vec::new(),
                words: Table::new(0),
                merges: Table::new(0),
                pairs: Vec::new(),
                merged: Vec::new(),
                singles: [NONE; 256],
            },
            values,
            scratch: Vec::new(),
        }
    }

    fn unmap(&mut self, text: &str) -> io::Result<()> {
        self.scratch.clear();
        for c in text.chars() {
            let byte = self.values.get(c as usize).copied().flatten();
            self.scratch.push(
                byte.ok_or_else(|| invalid(format!("Token {text:?} is not spelled in bytes")))?,
            );
        }
        Ok(())
    }

    /// Takes the next token. Its type arrives later, so its text stays as stored.
    fn token(&mut self, text: &str) -> io::Result<()> {
        let tokenizer = &mut self.tokenizer;
        tokenizer.bytes.extend(text.as_bytes());
        let end = u32::try_from(tokenizer.bytes.len())
            .map_err(|_| invalid("The vocabulary is too long"))?;
        tokenizer.ends.push(end);
        Ok(())
    }

    /// Takes the types, turns the ordinary tokens into bytes and indexes them.
    fn types(&mut self, types: &[u64]) -> io::Result<()> {
        let count = self.tokenizer.ends.len();
        if types.len() != count {
            return Err(invalid(format!(
                "tokenizer.ggml.token_type has {} items; expected {count}",
                types.len()
            )));
        }
        let stored = std::mem::take(&mut self.tokenizer.bytes);
        let ends = std::mem::take(&mut self.tokenizer.ends);
        self.tokenizer.bytes = Vec::with_capacity(stored.len());
        self.tokenizer.ends = Vec::with_capacity(count);
        self.tokenizer.words = Table::new(count);
        let mut start = 0;
        for (id, (&kind, &end)) in types.iter().zip(&ends).enumerate() {
            let text = &stored[start..end as usize];
            start = end as usize;
            if kind == ORDINARY {
                let text = std::str::from_utf8(text).expect("tokens arrive as text");
                self.unmap(text)?;
            } else {
                self.scratch.clear();
                self.scratch.extend(text);
            }
            let tokenizer = &mut self.tokenizer;
            tokenizer.bytes.extend(&self.scratch);
            tokenizer.ends.push(tokenizer.bytes.len() as u32);
            if kind != ORDINARY {
                continue;
            }
            let place = tokenizer.word(&self.scratch);
            if tokenizer.words.0[place] != NONE {
                return Err(invalid(format!(
                    "Token {id} repeats token {}",
                    tokenizer.words.0[place]
                )));
            }
            tokenizer.words.0[place] = id as u32;
            if let [byte] = self.scratch[..] {
                tokenizer.singles[usize::from(byte)] = id as u32;
            }
        }
        match self.tokenizer.singles.iter().position(|&id| id == NONE) {
            Some(byte) => Err(invalid(format!("No token stands for the byte {byte}"))),
            None => Ok(()),
        }
    }

    fn expect_merges(&mut self, count: usize) {
        self.tokenizer.merges = Table::new(count);
        self.tokenizer.pairs = Vec::with_capacity(count);
        self.tokenizer.merged = Vec::with_capacity(count);
    }

    /// Takes the next merge, its two tokens with a space between them.
    fn merge(&mut self, text: &str) -> io::Result<()> {
        let unknown = || {
            invalid(format!(
                "Merge {text:?} is not two tokens that make a third"
            ))
        };
        let (left, right) = text.split_once(' ').ok_or_else(unknown)?;
        let mut find = |text: &str| {
            self.unmap(text)?;
            self.tokenizer.ordinary(&self.scratch).ok_or_else(unknown)
        };
        let pair = [find(left)?, find(right)?];
        let merged = find(&format!("{left}{right}"))?;
        let tokenizer = &mut self.tokenizer;
        let place = tokenizer.pair(pair);
        // The first of two equal merges has the better rank.
        if tokenizer.merges.0[place] == NONE {
            tokenizer.merges.0[place] = tokenizer.pairs.len() as u32;
            tokenizer.pairs.push(pair);
            tokenizer.merged.push(merged);
        }
        Ok(())
    }
}

/// Room for the merges of one piece, kept between pieces.
#[derive(Default)]
struct Scratch {
    /// The token that starts at each byte, or `NONE` once it joined another.
    tokens: Vec<u32>,
    /// The start of the token after it and of the one before it.
    next: Vec<u32>,
    previous: Vec<u32>,
    /// The rank of the merge with the next token. It tells whether an edge still holds.
    ranks: Vec<u32>,
    edges: BinaryHeap<Reverse<(u32, u32)>>,
}

impl Tokenizer {
    /// Reads the tables of a model that the binder accepted.
    pub fn load(directory: &Directory) -> io::Result<Self> {
        let part = &directory.parts[0];
        let mut reader = BufReader::with_capacity(1 << 16, File::open(&part.path)?);
        let mut places = Places::default();
        reader.seek(SeekFrom::Start(ENTRIES))?;
        let mut header = Header::new(reader, ENTRIES, part.bytes);
        for _ in 0..header.u64()? {
            let key = header.string()?;
            let kind = header.u32()?;
            let place = header.position();
            let value = header.value(kind)?;
            places.take(&key, kind, place, value)?;
        }
        places.build(part)
    }

    /// Builds the tables from tokens in order of ID with their `token_type`, and from
    /// merges in order of rank, in the spelling of the file.
    pub fn from_tables<'a>(
        tokens: impl IntoIterator<Item = (&'a str, u64)>,
        merges: &[&str],
    ) -> io::Result<Self> {
        let mut builder = Builder::new();
        let mut types = Vec::new();
        for (text, kind) in tokens {
            builder.token(text)?;
            types.push(kind);
        }
        builder.types(&types)?;
        builder.expect_merges(merges.len());
        for merge in merges {
            builder.merge(merge)?;
        }
        Ok(builder.tokenizer)
    }

    /// Tokens in the vocabulary.
    pub fn count(&self) -> usize {
        self.ends.len()
    }

    /// Bytes that the tables hold.
    pub fn resident_bytes(&self) -> usize {
        let numbers = self.ends.capacity()
            + self.words.0.capacity()
            + self.merges.0.capacity()
            + 2 * self.pairs.capacity()
            + self.merged.capacity();
        self.bytes.capacity() + 4 * numbers
    }

    /// The bytes of a token, or `None` when the vocabulary has no such ID. They can be a
    /// part of a character. A control token gives its own spelling.
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        let at = id as usize;
        let end = *self.ends.get(at)?;
        let start = at.checked_sub(1).map_or(0, |before| self.ends[before]);
        Some(&self.bytes[start as usize..end as usize])
    }

    /// The bytes of a token that ordinary text can become, and `None` for any other, such as
    /// a control token.
    pub fn text(&self, id: u32) -> Option<&[u8]> {
        self.bytes(id)
            .filter(|bytes| self.ordinary(bytes) == Some(id))
    }

    fn word(&self, text: &[u8]) -> usize {
        self.words.place(hash(text.iter().copied()), |id| {
            self.bytes(id) == Some(text)
        })
    }

    fn ordinary(&self, text: &[u8]) -> Option<u32> {
        Some(self.words.0[self.word(text)]).filter(|&id| id != NONE)
    }

    fn pair(&self, pair: [u32; 2]) -> usize {
        let bytes = pair.into_iter().flat_map(u32::to_le_bytes);
        self.merges
            .place(hash(bytes), |rank| self.pairs[rank as usize] == pair)
    }

    /// Adds the ordinary tokens of `text` to `ids`. The text between two control tokens
    /// has to arrive in one call, because a token can cross any other boundary.
    pub fn encode(&self, text: &str, ids: &mut Vec<u32>) {
        let mut scratch = Scratch::default();
        for piece in split::pieces(text) {
            // A piece that is a token is that token, whatever the merges would give.
            match self.ordinary(piece.as_bytes()) {
                Some(id) => ids.push(id),
                None => self.merge(piece.as_bytes(), &mut scratch, ids),
            }
        }
    }

    /// Applies the merges of a piece, best rank first and leftmost among equals.
    fn merge(&self, piece: &[u8], scratch: &mut Scratch, ids: &mut Vec<u32>) {
        let Scratch {
            tokens,
            next,
            previous,
            ranks,
            edges,
        } = scratch;
        let count = piece.len() as u32;
        for list in [&mut *tokens, &mut *next, &mut *previous, &mut *ranks] {
            list.clear();
        }
        tokens.extend(piece.iter().map(|&byte| self.singles[usize::from(byte)]));
        next.extend(1..=count);
        previous.extend((0..count).map(|at| at.wrapping_sub(1)));
        ranks.resize(piece.len(), NONE);
        edges.clear();

        let edge = |left: u32, tokens: &[u32], next: &[u32], ranks: &mut [u32]| {
            let right = next[left as usize];
            let rank = match tokens.get(right as usize) {
                Some(&right) => self.merges.0[self.pair([tokens[left as usize], right])],
                None => NONE,
            };
            ranks[left as usize] = rank;
            (rank != NONE).then_some(Reverse((rank, left)))
        };
        edges.extend((0..count).filter_map(|left| edge(left, tokens, next, ranks)));
        while let Some(Reverse((rank, left))) = edges.pop() {
            let at = left as usize;
            if ranks[at] != rank {
                continue;
            }
            let right = next[at] as usize;
            tokens[at] = self.merged[rank as usize];
            tokens[right] = NONE;
            ranks[right] = NONE;
            next[at] = next[right];
            if let Some(after) = previous.get_mut(next[at] as usize) {
                *after = left;
            }
            edges.extend(edge(left, tokens, next, ranks));
            if at > 0 {
                edges.extend(edge(previous[at], tokens, next, ranks));
            }
        }
        ids.extend(tokens.iter().filter(|&&id| id != NONE));
    }
}

/// Where the lists of the tokenizer lie in the header.
#[derive(Default)]
struct Places {
    tokens: Option<u64>,
    types: Option<u64>,
    merges: Option<u64>,
}

impl Places {
    fn take(
        &mut self,
        key: &str,
        kind: u32,
        place: u64,
        value: crate::gguf::Value,
    ) -> io::Result<()> {
        use crate::gguf::Value;
        let slot = match key {
            "tokenizer.ggml.tokens" => &mut self.tokens,
            "tokenizer.ggml.token_type" => &mut self.types,
            "tokenizer.ggml.merges" => &mut self.merges,
            "tokenizer.ggml.model" | "tokenizer.ggml.pre" => {
                let expected = if key.ends_with("model") {
                    "gpt2"
                } else {
                    "qwen4"
                };
                return match value {
                    Value::Text(found) if found == expected => Ok(()),
                    _ => Err(invalid(format!("{key} is {value:?}; expected {expected}"))),
                };
            }
            _ => return Ok(()),
        };
        if kind != 9 {
            return Err(invalid(format!("{key} is not a list")));
        }
        *slot = Some(place);
        Ok(())
    }

    fn build(self, part: &crate::gguf::Part) -> io::Result<Tokenizer> {
        // The list at `place`, after its item type and its count.
        let open = |name: &str, place: Option<u64>, expected: u32| {
            let place =
                place.ok_or_else(|| invalid(format!("Missing metadata tokenizer.ggml.{name}")))?;
            let mut file = File::open(&part.path)?;
            file.seek(SeekFrom::Start(place))?;
            let mut header =
                Header::new(BufReader::with_capacity(1 << 16, file), place, part.bytes);
            let kind = header.u32()?;
            if kind != expected {
                return Err(invalid(format!(
                    "tokenizer.ggml.{name} has items of type {kind}; expected {expected}"
                )));
            }
            let count = header.u64()?;
            Ok((header, count))
        };
        let mut builder = Builder::new();
        let (mut list, count) = open("tokens", self.tokens, 8)?;
        for _ in 0..count {
            builder.token(&list.string()?)?;
        }
        let (mut list, count) = open("token_type", self.types, 5)?;
        let types = (0..count)
            .map(|_| list.u32().map(u64::from))
            .collect::<io::Result<Vec<_>>>()?;
        builder.types(&types)?;
        let (mut list, count) = open("merges", self.merges, 8)?;
        builder.expect_merges(count as usize);
        for _ in 0..count {
            builder.merge(&list.string()?)?;
        }
        let tokenizer = builder.tokenizer;
        for (id, text) in CONTROLS {
            let ordinary = types.get(id as usize) == Some(&ORDINARY);
            if ordinary || tokenizer.bytes(id) != Some(text.as_bytes()) {
                return Err(invalid(format!(
                    "Token {id} is not the control token {text}"
                )));
            }
        }
        Ok(tokenizer)
    }
}
