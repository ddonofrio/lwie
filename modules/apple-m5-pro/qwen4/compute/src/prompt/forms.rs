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
    /// The products of the routed experts take the rows from where they lie (`ExpertForm::PAIR`).
    pub const EXPERTS: Self = Self(1 << 5);
    /// The routed experts run over the rows of a whole group and not of one chunk.
    pub const GROUPED: Self = Self(1 << 6);
    /// Those that won on whole prompts.
    pub const BEST: Self = Self::NONE;
    /// Every form with the name that `plain_step prompt --arms` takes. A name says
    /// what the form changes.
    pub const NAMES: &'static [(&'static str, Self)] = &[("experts", Self::EXPERTS), ("grouped", Self::GROUPED)];

    /// Whether every form of `other` is in this set.
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// The form with this name.
    pub fn named(name: &str) -> Option<Self> {
        Self::NAMES.iter().find(|(known, _)| *known == name).map(|&(_, form)| form)
    }

    /// All the forms.
    pub fn all() -> Self {
        Self::NAMES.iter().fold(Self::NONE, |all, &(_, form)| all | form)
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
        Self(self.0 & !other.0)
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
