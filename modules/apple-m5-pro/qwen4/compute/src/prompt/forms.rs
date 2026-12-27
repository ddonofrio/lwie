//! The newer forms of the kernels of a prompt, each with a switch.
//!
//! A form is written beside the kernel that it replaces, so that both can take turns
//! in one process. Once it wins on whole prompts it joins `Forms::BEST`.

use std::ops::{BitOr, Sub};

/// A set of forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Forms(u32);

impl Forms {
    /// None of them: the pass as its first measurement found it.
    pub const NONE: Self = Self(0);
    /// The products of the routed experts take the rows from where they lie (`ExpertForm::BEST`).
    pub const EXPERTS: Self = Self(1 << 5);
    /// The routed experts run over the rows of a whole group and not of one chunk,
    /// where a group has up to 8,192 rows.
    pub const GROUPED: Self = Self(1 << 6);
    /// The attention takes tiles of neighboring rows in one kernel that stores no scores
    /// (`attention_tile.metal`), over the whole history and over lists of blocks.
    pub const ATTENTION_TILES: Self = Self(1 << 7);
    /// Those that won on whole prompts.
    pub const BEST: Self = Self(
        Self::SORT.0 | Self::ROUTER.0 | Self::ROUTER_TWO.0 | Self::ROUTER_SHARED.0 | Self::ROUTER_NEAR.0
            | Self::ROUTER_DIRECT.0 | Self::EXPERTS.0 | Self::GROUPED.0 | Self::STATE_SUMS.0
            | Self::STATE_JOINED.0 | Self::NEAR_BLOCKS.0 | Self::MIXES.0 | Self::MIX_ONCE.0
            | Self::MIX_INJECT.0 | Self::ATTENTION_TILES.0 | Self::PAIR_LISTS.0,
    );
    /// A mix takes three dispatches: the small step after each product runs in its
    /// kernel, `staged.metal` with `MIX`.
    pub const MIXES: Self = Self(1 << 23);
    /// A block stores its streams once, at the second mix. The first one only reads
    /// them with the output of the block before. It needs `MIXES`.
    pub const MIX_ONCE: Self = Self(1 << 24);
    /// The norm of a mix computes the weights of the streams, and the first product then has
    /// 256 outputs, over weights that stay in the operands. It needs `MIXES`.
    pub const MIX_INJECT: Self = Self(1 << 25);
    /// Every form with the name that `plain_step prompt --arms` takes. A name says
    /// what the form changes.
    pub const NAMES: &'static [(&'static str, Self)] = &[
        ("experts", Self::EXPERTS), ("grouped", Self::GROUPED),
        ("sort", Self::SORT), ("router", Self::ROUTER), ("router_two", Self::ROUTER_TWO), ("router_staged", Self::ROUTER_STAGED),
        ("router_shared", Self::ROUTER_SHARED), ("router_near", Self::ROUTER_NEAR), ("router_direct", Self::ROUTER_DIRECT),
        ("router_joined", Self::ROUTER_JOINED), ("router_rounded", Self::ROUTER_ROUNDED),
        ("state_sums", Self::STATE_SUMS), ("state_pairs", Self::STATE_PAIRS), ("state_blocks", Self::STATE_BLOCKS),
        ("state_rounded", Self::STATE_ROUNDED), ("state_joined", Self::STATE_JOINED),
        ("near_blocks", Self::NEAR_BLOCKS), ("pair_lists", Self::PAIR_LISTS), ("four_lists", Self::FOUR_LISTS),
        ("attention_tiles", Self::ATTENTION_TILES),
        ("mixes", Self::MIXES), ("mixonce", Self::MIX_ONCE), ("mixinject", Self::MIX_INJECT),
    ];

    /// Scores the blocks of tokens in the matrix units first, where rows choose among them.
    pub const NEAR_BLOCKS: Self = Self(1 << 10);
    /// Two neighboring rows attend over one joined list of blocks. This form and the next
    /// need `ATTENTION_TILES`.
    pub const PAIR_LISTS: Self = Self(1 << 11);
    /// Four of them do. It goes before `PAIR_LISTS`.
    pub const FOUR_LISTS: Self = Self(1 << 12);

    /// Walks the recurrent state with a thread for each of the 16 sums of a row, so that
    /// it reads fewer keys. The bits are the same.
    pub const STATE_SUMS: Self = Self(1 << 15);
    /// The same with the two value heads that share their keys in one SIMD group. It goes
    /// before `STATE_SUMS` and `STATE_JOINED`.
    pub const STATE_PAIRS: Self = Self(1 << 16);
    /// Updates the recurrent state for 16 rows at a time in the matrix units. The state
    /// differs by rounding. It goes before `STATE_PAIRS`.
    pub const STATE_BLOCKS: Self = Self(1 << 17);
    /// The same blocks with keys, queries, values and products in BF16, half the bytes. It
    /// goes before all the others.
    pub const STATE_ROUNDED: Self = Self(1 << 14);
    /// `STATE_BLOCKS` with two kernels in place of four. About as exact, with fewer bytes
    /// through memory. It goes before `STATE_SUMS` alone, so that the other forms can be added to it.
    pub const STATE_JOINED: Self = Self(1 << 13);
    /// Sorts the routes on 32 threadgroups, and not on one.
    pub const SORT: Self = Self(1 << 18);
    /// Scores 64 rows by 32 experts at a time in the matrix units.
    pub const ROUTER: Self = Self(1 << 19);
    /// The weights of the router wait in the operands of the matrix units for two sets of
    /// 16 rows. It needs `ROUTER`.
    pub const ROUTER_TWO: Self = Self(1 << 20);
    /// They go through threadgroup memory for 48 rows, and the units read the rows from
    /// buffers. It goes before `ROUTER_TWO` and needs `ROUTER` too.
    pub const ROUTER_STAGED: Self = Self(1 << 21);
    /// The same for four SIMD groups with 16 rows each, which share the weights. It goes
    /// before `ROUTER_STAGED` and needs `ROUTER` too.
    pub const ROUTER_SHARED: Self = Self(1 << 22);
    /// The tiles of the same rows run side by side, so they can find the rows in the cache.
    /// This form and the next three need `ROUTER_SHARED`. This one and the next keep its bits.
    pub const ROUTER_NEAR: Self = Self(1 << 28);
    /// A tile splits its rows into FP16 values itself, and no kernel writes them before.
    pub const ROUTER_DIRECT: Self = Self(1 << 29);
    /// Both products with a small part take one run of the matrix units.
    pub const ROUTER_JOINED: Self = Self(1 << 30);
    /// The rows are one FP16 value, and two products remain of three. It rounds the rows, as
    /// Splash's router does, and goes before `ROUTER_JOINED`.
    pub const ROUTER_ROUNDED: Self = Self(1 << 31);

    /// Whether every form of `other` is in this set.
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// The form with this name.
    pub fn named(name: &str) -> Option<Self> {
        Self::NAMES.iter().find(|(known, _)| *known == name).map(|&(_, form)| form)
    }

    /// Neighboring rows with one list of blocks, 1, 2 or 4, if the attention takes tiles.
    pub fn listed(self) -> Option<usize> {
        let rows = if self.has(Self::FOUR_LISTS) {
            4
        } else if self.has(Self::PAIR_LISTS) {
            2
        } else {
            1
        };
        self.has(Self::ATTENTION_TILES).then_some(rows)
    }

    /// All the forms.
    pub fn all() -> Self {
        Self::NAMES.iter().fold(Self::NONE, |all, &(_, form)| all | form)
    }

    /// These forms but for those of `other`.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl BitOr for Forms {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl Sub for Forms {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.without(other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_form_has_a_name_and_a_bit_of_its_own() {
        let mut seen = Forms::NONE;
        for (index, &(name, form)) in Forms::NAMES.iter().enumerate() {
            assert_eq!(form.0.count_ones(), 1, "{name}");
            assert!(!seen.has(form), "{name} shares its bit");
            assert!(!name.contains(['+', '-', ',']), "{name} cannot be told apart in an arm");
            assert!(Forms::NAMES[..index].iter().all(|(other, _)| *other != name), "{name} comes twice");
            seen = seen | form;
        }
        assert!(Forms::all().has(Forms::BEST));
    }

    #[test]
    fn sets_join_and_part() {
        let (one, two) = (Forms(1), Forms(2));
        assert!((one | two).has(two) && !one.has(two) && one.has(Forms::NONE));
        assert_eq!((one | two) - two, one);
        assert_eq!(Forms::named("no such form"), None);
    }
}
