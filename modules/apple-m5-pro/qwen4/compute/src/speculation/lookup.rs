//! Finds where the last tokens of a text occurred earlier in it.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The fewest tokens that count as a match, and the most that are compared. They
/// are Splash's (4250b866, `runtime/model/LookupProposals.hpp:33-38`).
pub const SHORTEST: usize = 3;
pub const LONGEST: usize = 64;

/// The longest run of last tokens that also ends earlier in the text, and the
/// most recent place among those of that length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    /// From `SHORTEST` to `LONGEST`.
    pub length: usize,
    /// The index of the last token of the earlier run.
    pub end: usize,
}

impl Match {
    /// The `count` tokens that followed the earlier run. Where it reaches the end
    /// of `text`, the copy goes on over its own tokens, as a repeated pattern does.
    pub fn copy(&self, text: &[u32], count: usize) -> Vec<u32> {
        let mut copied = Vec::with_capacity(count);
        for index in self.end + 1..self.end + 1 + count {
            copied.push(
                text.get(index)
                    .copied()
                    .unwrap_or_else(|| copied[index - text.len()]),
            );
        }
        copied
    }
}

/// Marks a child that is the position of a token and not a node.
const LEAF: u32 = 1 << 31;

#[derive(Debug, Clone, Copy)]
struct Node {
    depth: u32,
    /// The last place where the tokens of the path end.
    end: u32,
}

/// The last `LONGEST` tokens at each place of a text, as paths that begin with the
/// newest token. Paths share their common part, so a token adds at most one node
/// and visits at most `LONGEST`.
///
/// The structure is Splash's `LookupIndex`, with maps for the branches.
#[derive(Debug, Clone, Default)]
pub struct Lookup {
    nodes: Vec<Node>,
    /// The first `SHORTEST` tokens of a path.
    starts: HashMap<[u32; SHORTEST], u32, BuildHasherDefault<Mix>>,
    /// By node and the token after its path.
    branches: HashMap<(u32, u32), u32, BuildHasherDefault<Mix>>,
    read: usize,
    found: Option<Match>,
}

impl Lookup {
    /// Reads the tokens that `text` has gained, and gives the match of its end.
    pub fn read(&mut self, text: &[u32]) -> Option<Match> {
        assert!(
            self.read <= text.len() && text.len() < LEAF as usize,
            "a text only grows"
        );
        for place in self.read..text.len() {
            self.found = if place + 1 < SHORTEST {
                None
            } else {
                self.extend(text, place)
            };
        }
        self.read = text.len();
        self.found
    }

    fn extend(&mut self, text: &[u32], place: usize) -> Option<Match> {
        let own = LEAF | place as u32;
        let mut link = match self
            .starts
            .entry([text[place], text[place - 1], text[place - 2]])
        {
            Entry::Vacant(link) => {
                link.insert(own);
                return None;
            }
            Entry::Occupied(link) => link.into_mut(),
        };
        // The path and `child` agree in this many tokens.
        let mut common = SHORTEST;
        loop {
            let child = *link;
            let (depth, end) = match self.nodes.get(child as usize) {
                Some(node) => (node.depth as usize, node.end as usize),
                None => (
                    LONGEST.min((child ^ LEAF) as usize + 1),
                    (child ^ LEAF) as usize,
                ),
            };
            while common < depth && text[place - common] == text[end - common] {
                common += 1;
            }
            let found = Some(Match {
                length: common,
                end,
            });
            if common < depth {
                let node = self.nodes.len() as u32;
                *link = node;
                self.nodes.push(Node {
                    depth: common as u32,
                    end: place as u32,
                });
                self.branches.insert((node, text[end - common]), child);
                self.branches.insert((node, text[place - common]), own);
                return found;
            }
            if child & LEAF != 0 {
                // Every match of the earlier place is one of this place too.
                *link = own;
                return found;
            }
            self.nodes[child as usize].end = place as u32;
            // A node is less deep than `LONGEST` and than any place on its path.
            match self.branches.entry((child, text[place - common])) {
                Entry::Vacant(link) => {
                    link.insert(own);
                    return found;
                }
                Entry::Occupied(next) => link = next.into_mut(),
            }
            common += 1;
        }
    }
}

/// A hash for a few small integers. The standard one costs more than the rest of a
/// visit.
#[derive(Debug, Clone, Copy, Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        bytes
            .iter()
            .for_each(|&byte| self.write_u32(u32::from(byte)));
    }

    fn write_u32(&mut self, value: u32) {
        let mixed = (self.0 ^ u64::from(value)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ mixed >> 32;
    }

    fn finish(&self) -> u64 {
        self.0.wrapping_mul(0xbf58_476d_1ce4_e5b9)
    }
}
