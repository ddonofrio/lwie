//! GPT-2 byte mapping and ordered BPE merges for Qwen3.5 pre-tokenized text.
//! The caller owns segmentation and decides how to handle special tokens.

use crate::gguf::TokenizerData;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    io,
};

const MAX_SEGMENT_BYTES: usize = 4096;
const NO_NODE: usize = usize::MAX;
type Symbol = usize;
type Edge = Reverse<(usize, usize, usize, Symbol, Symbol, Symbol)>;

struct Node {
    symbol: Symbol,
    prev: usize,
    next: usize,
}

fn intern(symbols: &mut HashMap<String, Symbol>, text: &str) -> Symbol {
    if let Some(&symbol) = symbols.get(text) {
        return symbol;
    }
    let symbol = symbols.len();
    symbols.insert(text.to_owned(), symbol);
    symbol
}

pub struct ByteBpe {
    tokens: Vec<String>,
    normal: HashMap<String, u32>,
    merges: HashMap<(Symbol, Symbol), (usize, Symbol)>,
    ordinary_ids: Vec<Option<u32>>,
    byte_symbols: [Symbol; 256],
    alphabet: [char; 256],
    eos: u32,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn alphabet() -> [char; 256] {
    let mut additional = 256;
    std::array::from_fn(|i| {
        let n = i as u32;
        let scalar = match n {
            33..=126 | 161..=172 | 174..=255 => n,
            _ => {
                let current = additional;
                additional += 1;
                current
            }
        };
        char::from_u32(scalar).expect("GPT-2 byte symbols are valid Unicode scalars")
    })
}

impl ByteBpe {
    pub fn from_gguf(data: TokenizerData) -> io::Result<Self> {
        if data.tokens.len() != data.token_types.len() || data.eos as usize >= data.tokens.len() {
            return Err(invalid("Inconsistent tokenizer vocabulary"));
        }

        let normal: HashMap<String, u32> = data
            .tokens
            .iter()
            .zip(&data.token_types)
            .enumerate()
            .filter(|(id, (_, ty))| **ty == 1 && *id != data.eos as usize)
            .map(|(id, (text, _))| (text.clone(), id as u32))
            .collect();
        let alphabet = alphabet();
        let mut symbols = HashMap::with_capacity(data.merges.len() + 256);
        let byte_symbols = alphabet.map(|ch| intern(&mut symbols, &ch.to_string()));
        let mut merges = HashMap::with_capacity(data.merges.len());
        for (rank, pair) in data.merges.iter().enumerate() {
            let (left, right) = pair
                .split_once(' ')
                .ok_or_else(|| invalid("Malformed BPE merge"))?;
            if left.is_empty() || right.is_empty() || right.contains(' ') {
                return Err(invalid("Malformed BPE merge"));
            }
            // Keep the first rank if the input repeats a pair.
            let pair = (intern(&mut symbols, left), intern(&mut symbols, right));
            merges.entry(pair).or_insert_with(|| {
                let mut combined = String::with_capacity(left.len() + right.len());
                combined.push_str(left);
                combined.push_str(right);
                (rank, intern(&mut symbols, &combined))
            });
        }

        let mut ordinary_ids = vec![None; symbols.len()];
        for (text, &id) in &normal {
            if let Some(&symbol) = symbols.get(text) {
                ordinary_ids[symbol] = Some(id);
            }
        }
        Ok(Self {
            tokens: data.tokens,
            normal,
            merges,
            ordinary_ids,
            byte_symbols,
            alphabet,
            eos: data.eos,
        })
    }

    /// Encodes one piece already split by the Qwen pre-tokenizer.
    pub fn encode_piece(&self, piece: &str) -> io::Result<Vec<u32>> {
        if piece.len() > MAX_SEGMENT_BYTES {
            return Err(invalid("Tokenizer piece exceeds the MVP limit"));
        }
        let mut nodes: Vec<Node> = piece
            .bytes()
            .enumerate()
            .map(|(i, byte)| Node {
                symbol: self.byte_symbols[byte as usize],
                prev: i.checked_sub(1).unwrap_or(NO_NODE),
                next: if i + 1 == piece.len() { NO_NODE } else { i + 1 },
            })
            .collect();

        let mut ready = BinaryHeap::new();
        let enqueue = |left: usize, nodes: &[Node], ready: &mut BinaryHeap<Edge>| {
            if left == NO_NODE {
                return;
            }
            let right = nodes[left].next;
            if right == NO_NODE {
                return;
            }
            let pair = (nodes[left].symbol, nodes[right].symbol);
            if let Some(&(rank, merged)) = self.merges.get(&pair) {
                ready.push(Reverse((rank, left, right, pair.0, pair.1, merged)));
            }
        };
        for left in 0..nodes.len() {
            enqueue(left, &nodes, &mut ready);
        }

        // Stable node indices preserve left-to-right ties. Old edges stay
        // in the heap until their adjacency or symbols fail validation.
        while let Some(Reverse((_, left, right, a, b, merged))) = ready.pop() {
            if nodes[left].next != right || nodes[left].symbol != a || nodes[right].symbol != b {
                continue;
            }
            let next = nodes[right].next;
            nodes[left].symbol = merged;
            nodes[left].next = next;
            nodes[right].next = NO_NODE;
            if next != NO_NODE {
                nodes[next].prev = left;
            }
            enqueue(nodes[left].prev, &nodes, &mut ready);
            enqueue(left, &nodes, &mut ready);
        }

        let mut result = Vec::new();
        let mut i = 0;
        while let Some(node) = nodes.get(i) {
            result.push(self.ordinary_ids[node.symbol].ok_or_else(|| {
                invalid("Byte-BPE piece is missing from the ordinary vocabulary")
            })?);
            i = node.next;
        }
        Ok(result)
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// Decodes a token to bytes, not text: a token may split a UTF-8 character.
    pub fn decode_bytes(&self, token: u32) -> io::Result<Vec<u8>> {
        let text = self
            .tokens
            .get(token as usize)
            .ok_or_else(|| invalid("Token ID out of range"))?;
        if self.normal.get(text) != Some(&token) {
            return Err(invalid("Control tokens are not plain byte-BPE output"));
        }
        text.chars()
            .map(|c| {
                self.alphabet
                    .iter()
                    .position(|&symbol| symbol == c)
                    .map(|i| i as u8)
                    .ok_or_else(|| invalid("Invalid byte symbol in token"))
            })
            .collect()
    }
}
