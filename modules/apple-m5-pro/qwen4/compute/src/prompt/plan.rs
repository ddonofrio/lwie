//! How a prompt is cut, and what the kernels are told about it.

use crate::routing::EXPERTS;
use std::ops::Range;

/// Experts of a room.
pub const ROOM: usize = 32;
/// The source of an expert that a part leaves to another one.
pub const NOT_NOW: u32 = u32::MAX;
/// Marks a source as a place in the room.
const IN_ROOM: u32 = 1 << 31;
/// Bytes of the scores and weights of the rows that attend at once.
pub const ATTENTION_BATCH: usize = 32 << 20;

/// Cuts `rows` rows into as few chunks of at most `width` rows as possible, with
/// about the same rows in each. All but the last have a multiple of 64.
pub fn chunks(rows: usize, width: usize) -> Vec<Range<usize>> {
    let count = rows.div_ceil(width).max(1);
    let size = rows.div_ceil(count).next_multiple_of(64).max(64);
    (0..rows)
        .step_by(size)
        .map(|first| first..rows.min(first + size))
        .collect()
}

/// Where the experts of one part of a block are. A part has the experts of a room,
/// and those of the store with numbers near them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    first: bool,
    sources: [u32; EXPERTS],
    places: [[u32; 3]; ROOM],
}

impl Part {
    /// `first` says that no earlier part added its experts. `slots` has the slot of
    /// each expert that this part runs from the store. `room` names the experts of the room by their number in the
    /// block, with the places of their matrices.
    pub fn new(first: bool, slots: &[Option<u32>; EXPERTS], room: &[(usize, [usize; 3])]) -> Self {
        assert!(room.len() <= ROOM, "A room has {ROOM} experts");
        let mut sources = slots.map(|slot| slot.unwrap_or(NOT_NOW));
        let mut places = [[0; 3]; ROOM];
        for (index, &(expert, place)) in room.iter().enumerate() {
            assert_eq!(
                sources[expert], NOT_NOW,
                "Expert {expert} is in the store too"
            );
            sources[expert] = IN_ROOM | index as u32;
            places[index] = place.map(|start| start as u32);
        }
        Self {
            first,
            sources,
            places,
        }
    }

    /// Whether an expert runs from the store.
    pub fn stored(&self) -> bool {
        self.sources.iter().any(|&source| source & IN_ROOM == 0)
    }

    /// `Part` of experts.metal, for a chunk of `rows` rows in tiles of `sets` sets.
    pub fn words(&self, rows: usize, sets: usize) -> Vec<u32> {
        let mut words = vec![rows as u32, self.first.into(), places(rows, sets) as u32];
        words.extend(self.sources);
        words.extend(self.places.as_flattened());
        words
    }
}

/// The most tiles of `sets` sets of 16 rows that the routes of a chunk of `rows`
/// rows make: whole ones, and a smaller one for each expert.
pub fn places(rows: usize, sets: usize) -> usize {
    rows * crate::routing::USED / (16 * sets) + EXPERTS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_are_few_and_even() {
        assert_eq!(chunks(5, 2048).as_slice(), std::slice::from_ref(&(0..5)));
        assert_eq!(
            chunks(2048, 2048).as_slice(),
            std::slice::from_ref(&(0..2048))
        );
        // Two chunks of about the same size, and not one row alone.
        assert_eq!(chunks(2049, 2048), [0..1088, 1088..2049]);
        for (rows, width) in [
            (1, 64),
            (64, 64),
            (65, 64),
            (8191, 2048),
            (100_000, 2048),
            (4097, 1024),
        ] {
            let all = chunks(rows, width);
            assert_eq!(all.iter().map(Range::len).sum::<usize>(), rows);
            assert!(all
                .windows(2)
                .all(|pair| pair[0].end == pair[1].start && pair[0].len().is_multiple_of(64)));
            assert!(all.iter().all(|chunk| (1..=width).contains(&chunk.len())));
            assert!(all.len() <= rows.div_ceil(width));
        }
        assert!(chunks(0, 64).is_empty());
    }

    #[test]
    fn a_part_names_each_expert_once() {
        let mut slots = [None; EXPERTS];
        (slots[0], slots[255]) = (Some(7), Some(9_000));
        let part = Part::new(true, &slots, &[(3, [10, 20, 30]), (4, [1, 2, 3])]);
        let words = part.words(100, 4);
        assert_eq!(words.len(), 3 + 256 + 96);
        assert_eq!(words[..3], [100, 1, 12 + 256]);
        assert_eq!((words[3], words[3 + 255], words[4]), (7, 9_000, NOT_NOW));
        assert_eq!((words[6], words[7]), (IN_ROOM, IN_ROOM | 1));
        assert_eq!(words[259..265], [10, 20, 30, 1, 2, 3]);
        assert!(part.stored());
        let room = Part::new(false, &[None; EXPERTS], &[(3, [0; 3])]);
        assert!(!room.stored() && room.words(1, 1)[1] == 0);
        assert_eq!(
            room.words(1, 1)[3..259]
                .iter()
                .filter(|&&source| source != NOT_NOW)
                .count(),
            1
        );
    }
}
