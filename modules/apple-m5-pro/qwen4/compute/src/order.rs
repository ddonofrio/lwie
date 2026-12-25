//! The order in which `Engine::replay` runs the dispatches of a finished pass.

use std::collections::HashMap;
use std::hash::Hash;

/// A change of kernel can cost time. A replay in another order than the pass tells
/// how much, because its work is the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    AsRun,
    /// All groups with the same kernels, then those with the next ones.
    ByKernel,
    /// The blocks in their order, and `ByKernel` inside each.
    InBlocks,
}

impl Order {
    /// The places of the groups of dispatches in this order. Each group has the number
    /// of its block and its kernels. A group stays whole, so what runs side by side and
    /// the barriers between the groups are those of the pass.
    pub fn arrange<K: Hash + Ord + Clone>(self, groups: &[(usize, Vec<K>)]) -> Vec<usize> {
        let mut found = HashMap::new();
        let ranks: Vec<_> = groups.iter().map(|(_, kernels)| {
            let mut kernels = kernels.clone();
            kernels.sort_unstable();
            let next = found.len();
            *found.entry(kernels).or_insert(next)
        }).collect();
        let mut places: Vec<_> = (0..groups.len()).collect();
        match self {
            Self::AsRun => {}
            Self::ByKernel => places.sort_by_key(|&place| ranks[place]),
            Self::InBlocks => places.sort_by_key(|&place| (groups[place].0, ranks[place])),
        }
        places
    }
}

/// How often a dispatch has another kernel than the one before it.
pub fn changes<K: PartialEq>(kernels: &[K]) -> usize {
    kernels.windows(2).filter(|pair| pair[0] != pair[1]).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_of_the_same_kernels_stand_together() {
        let block = |index| [(index, vec!['m']), (index, vec!['a', 'b']), (index, vec!['m']), (index, vec!['b', 'a'])];
        let pass: Vec<_> = [vec![(0, vec!['e'])], block(0).to_vec(), block(1).to_vec()].concat();
        assert_eq!(Order::AsRun.arrange(&pass), [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(Order::ByKernel.arrange(&pass), [0, 1, 3, 5, 7, 2, 4, 6, 8]);
        assert_eq!(Order::InBlocks.arrange(&pass), [0, 1, 3, 2, 4, 5, 7, 6, 8]);
    }

    #[test]
    fn a_change_is_a_kernel_after_another() {
        assert_eq!(changes(&['a', 'a', 'b', 'a']), 2);
        assert_eq!(changes::<char>(&[]), 0);
    }
}
