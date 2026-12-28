//! What a prompt can reuse of the text that the engine read before it.
//!
//! Keys and values have a place for each position, so those of a shared prefix are
//! still there. The recurrent blocks have one state for the whole text, which
//! cannot go back. A prompt therefore starts from a copy of that state, or goes on
//! from the text itself. `../../prefix-reuse.md` explains the choices. This part
//! runs on every machine.

use std::ops::Range;

/// Copies that a conversation keeps unless told otherwise. One has the end of the prompt,
/// or the end of the last user query if that is close to it, and shows no loss of rate.
/// Three also have the system instructions and a query far from the end, and cost 0.5%
/// of the generation rate at 32,000 tokens. None reuses nothing.
pub const COPIES: usize = 1;
pub const MOST_COPIES: usize = 8;

/// Tokens that share an index key of the attention. A text goes back only to a
/// multiple of this, because the key of an open block is not there any more.
pub const BLOCK: usize = 4;
/// Two copies are at least this far apart, and the first one from the start. Fewer
/// tokens go beside others in the first chunk of a prompt.
pub const NEAR: usize = 256;

/// What the engine still has of the text that it read last.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Held<'a> {
    /// Every token that the session has read.
    pub text: &'a [u32],
    /// The tokens from the start that prompt passes read, without a reply between.
    pub whole: usize,
    /// Those tokens have the form of a prompt of up to `Request::few` tokens.
    pub few: bool,
    /// The positions of the copies, ascending.
    pub copies: &'a [usize],
    /// The positions whose rows the draft holds. A draft that needs none has all.
    pub window: Range<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    pub prompt: &'a [u32],
    /// Positions up to which later prompts probably repeat this one, the most
    /// probable first. The end of the prompt goes before all of them.
    pub stable: &'a [usize],
    /// The reply has to be the one that the prompt would get by itself.
    pub exact: bool,
    /// Rows before the end of the prompt that its draft reads.
    pub window: usize,
    /// Copies go to a multiple of this, which `BLOCK` divides. A prompt that goes on
    /// from one has the bits of a whole prompt.
    pub step: usize,
    /// A prompt pass of at most so many tokens rounds in a form of its own. An exact
    /// request takes the form of its whole prompt for the part that it reads.
    pub few: usize,
    /// The most copies, and 0 reuses nothing.
    pub limit: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    Empty,
    /// The copy with this index in `Held::copies`.
    Copy(usize),
    /// The end of the text.
    End,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    pub start: Start,
    /// Tokens of the prompt that no pass reads again.
    pub reused: usize,
    /// The indices of the copies that stay.
    pub keep: Vec<usize>,
    /// Where to copy the state while the prompt runs, ascending.
    pub make: Vec<usize>,
    /// `Held::whole` and `Held::few` after the prompt.
    pub whole: usize,
    pub few: bool,
}

/// The last place for a copy at or before `position` of a prompt of `tokens`
/// tokens. The last token takes a plain step, which gives the first scores.
fn boundary(position: usize, tokens: usize, step: usize) -> usize {
    position.min(tokens.saturating_sub(1)) / step * step
}

pub fn plan(held: &Held<'_>, request: &Request<'_>) -> Plan {
    let Request { prompt, stable, exact, window, step, few, limit } = *request;
    let tokens = prompt.len();
    let last = tokens.saturating_sub(1);
    let common = held.text.iter().zip(&prompt[..last]).take_while(|(old, new)| old == new).count();

    // A prompt from the start leaves the draft these rows.
    let first = last.saturating_sub(window);
    let serves = |position: usize| {
        let same = position <= held.whole && held.few == (last <= few) && (position <= first || held.window.start <= first);
        position <= common && (same || !exact)
    };
    let copy = held.copies.iter().rposition(|&position| serves(position));
    let start = match copy {
        _ if limit == 0 => Start::Empty,
        _ if !exact && common > 0 && common == held.text.len() => Start::End,
        Some(index) => Start::Copy(index),
        None => Start::Empty,
    };
    let reused = match start {
        Start::Empty => 0,
        Start::Copy(index) => held.copies[index],
        Start::End => common,
    };
    let own = (if exact { last } else { last - reused }) <= few;
    let whole = held.whole.min(reused);
    let (whole, few) = if reused == 0 || (whole == reused && held.few == own) { (last, own) } else { (whole, held.few) };

    // A wanted place near an earlier choice joins it, at the first of the two
    // positions, which more prompts repeat.
    let valid = held.copies.iter().take_while(|&&position| position <= reused).count();
    let near = |a: usize, b: usize| a.abs_diff(b) < NEAR;
    let mut chosen: Vec<(usize, Option<usize>)> = Vec::new();
    for position in std::iter::once(tokens).chain(stable.iter().copied()) {
        let at = boundary(position, tokens, step);
        let own = held.copies[..valid].iter().rposition(|&held| held <= at && near(held, at));
        if at < NEAR || (at <= reused && own.is_none()) {
            continue;
        }
        let place = (own.map_or(at, |index| held.copies[index]), own);
        let joined = |&(other, _): &(usize, Option<usize>)| near(other, place.0);
        if !chosen.iter().any(joined) {
            if chosen.len() < limit {
                chosen.push(place);
            }
        } else if chosen.iter().filter(|other| joined(other)).all(|&(other, _)| place.0 < other) {
            chosen.retain(|other| !joined(other));
            chosen.push(place);
        }
    }
    for index in (0..valid).rev() {
        if chosen.len() < limit && chosen.iter().all(|(other, _)| !near(*other, held.copies[index])) {
            chosen.push((held.copies[index], Some(index)));
        }
    }
    chosen.sort_unstable();
    Plan {
        start,
        reused,
        keep: chosen.iter().filter_map(|(_, index)| *index).collect(),
        make: chosen.iter().filter(|(_, index)| index.is_none()).map(|(position, _)| *position).collect(),
        whole,
        few,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WINDOW: usize = 2048;

    fn text(tokens: usize) -> Vec<u32> {
        (0..tokens as u32).collect()
    }

    /// The first `same` tokens of `text`, and then others.
    fn changed(tokens: usize, same: usize) -> Vec<u32> {
        (0..tokens as u32).map(|token| if (token as usize) < same { token } else { token + 1_000_000 }).collect()
    }

    fn request<'a>(prompt: &'a [u32], stable: &'a [usize]) -> Request<'a> {
        Request { prompt, stable, exact: false, window: WINDOW, step: BLOCK, few: 0, limit: 3 }
    }

    const NOTHING: Held<'_> = Held { text: &[], whole: 0, few: false, copies: &[], window: 0..0 };

    #[test]
    fn a_first_prompt_copies_its_end_its_last_query_and_its_instructions() {
        let prompt = text(8002);
        let plan = plan(&NOTHING, &request(&prompt, &[7700, 1203]));
        assert_eq!(plan, Plan { start: Start::Empty, reused: 0, keep: vec![], make: vec![1200, 7700, 8000], whole: 8001, few: false });
    }

    /// The last token is read by itself, and a copy ends a block of four.
    #[test]
    fn the_last_token_is_never_reused() {
        let same = text(1001);
        let plan = plan(&Held { text: &same, whole: 1001, few: false, copies: &[600, 1000], window: 0..1001 }, &request(&same, &[]));
        assert_eq!((plan.start, plan.reused), (Start::Copy(1), 1000));
        assert_eq!(super::plan(&NOTHING, &request(&same[..1000], &[])).make, [996]);
        assert_eq!(super::plan(&NOTHING, &request(&[7], &[])), Plan { start: Start::Empty, reused: 0, keep: vec![], make: vec![], whole: 0, few: true });
    }

    #[test]
    fn places_that_are_near_share_the_first_one() {
        let prompt = text(8000);
        // The last query ends 24 tokens before the prompt, the instructions 300 after its start.
        assert_eq!(plan(&NOTHING, &request(&prompt, &[7976, 300])).make, [300, 7976]);
        assert_eq!(plan(&NOTHING, &request(&prompt, &[7976, 100])).make, [7976]);
        assert_eq!(plan(&NOTHING, &Request { limit: 1, ..request(&prompt, &[5000, 1000]) }).make, [7996]);
    }

    #[test]
    fn copies_go_where_the_state_can_stop() {
        let prompt = text(8002);
        let plan = plan(&NOTHING, &Request { step: 64, ..request(&prompt, &[7700, 1203]) });
        assert_eq!(plan.make, [1152, 7680, 8000]);
    }

    #[test]
    fn a_text_that_goes_on_starts_from_its_end() {
        let (old, new) = (text(5003), text(6000));
        let held = Held { text: &old, whole: 4000, few: false, copies: &[1200, 4000], window: 2955..5003 };
        let plan = plan(&held, &request(&new, &[5900, 1203]));
        assert_eq!((plan.start, plan.reused, plan.whole), (Start::End, 5003, 4000));
        assert_eq!((plan.keep, plan.make), (vec![0, 1], vec![5900]));
        // The text itself has nothing left to read, so its last copy serves.
        assert_eq!(super::plan(&held, &request(&old, &[])).start, Start::Copy(1));
    }

    #[test]
    fn a_text_that_changes_goes_back_to_the_last_copy_before_it() {
        let old = text(9000);
        let held = Held { text: &old, whole: 8000, few: false, copies: &[1200, 7000, 8000], window: 6952..9000 };
        let new = changed(9500, 7500);
        let plan = plan(&held, &request(&new, &[9400, 1200]));
        assert_eq!((plan.start, plan.reused, plan.whole), (Start::Copy(1), 7000, 9499));
        assert_eq!((plan.keep, plan.make), (vec![0, 1], vec![9400]));
        let new = changed(9500, 100);
        let plan = super::plan(&held, &request(&new, &[]));
        assert_eq!((plan.start, plan.reused, plan.keep), (Start::Empty, 0, vec![]));
    }

    /// Verify passes round differently from prompt passes, so what a reply left is
    /// not what the prompt alone gives.
    #[test]
    fn an_exact_request_starts_only_from_what_a_prompt_left() {
        let (old, new) = (text(5003), text(9000));
        let held = Held { text: &old, whole: 4000, few: false, copies: &[1200, 4000, 5000], window: 2955..5003 };
        let exact = Request { exact: true, ..request(&new, &[]) };
        let plan = plan(&held, &exact);
        assert_eq!((plan.start, plan.reused, plan.whole), (Start::Copy(1), 4000, 8999));
        // The later copy goes, because the text after the start is read again.
        assert_eq!(plan.keep, [0, 1]);
        assert_eq!(super::plan(&held, &request(&new, &[])).start, Start::End);
    }

    /// A prompt after a reply starts between two blocks of the recurrent state, so with
    /// some forms its copies round differently from those of a whole prompt.
    #[test]
    fn an_exact_request_takes_no_copy_of_a_prompt_that_followed_a_reply() {
        let all = text(9001);
        let ask = |tokens: usize, exact| Request { step: 64, exact, ..request(&all[..tokens], &[]) };
        let first = plan(&NOTHING, &ask(5000, true));
        assert_eq!((&first.make, first.whole), (&vec![4992], 4999));
        // The reply ends at a token between two blocks.
        let held = Held { text: &all[..5301], whole: first.whole, few: false, copies: &first.make, window: 3253..5301 };
        let second = plan(&held, &ask(8001, false));
        assert_eq!((second.start, second.reused, second.whole), (Start::End, 5301, 4999));
        assert_eq!((&second.keep, &second.make), (&vec![0], &vec![8000]));
        let held = Held { text: &all[..8100], whole: second.whole, few: false, copies: &[4992, 8000], window: 6052..8100 };
        assert_eq!(plan(&held, &ask(9001, true)).start, Start::Copy(0));
        assert_eq!(plan(&Held { text: &all[..8100], ..held }, &ask(9001, false)).start, Start::End);
    }

    /// A prompt of few tokens takes a form of its own, which rounds differently.
    #[test]
    fn an_exact_request_takes_only_copies_of_its_own_form() {
        let all = text(3000);
        let ask = |tokens: usize, exact| Request { few: 384, exact, ..request(&all[..tokens], &[]) };
        let short = plan(&NOTHING, &ask(361, false));
        assert_eq!((&short.make, short.whole, short.few), (&vec![360], 360, true));
        let held = Held { text: &all[..370], whole: 360, few: true, copies: &[360], window: 0..370 };
        assert_eq!(plan(&held, &ask(380, true)).reused, 360);
        // The whole prompt has more tokens, so it reads its first ones in the other form.
        let long = plan(&held, &ask(1001, true));
        assert_eq!((long.reused, long.whole, long.few), (0, 1000, false));
        assert_eq!(plan(&held, &ask(1001, false)).reused, 370);

        let held = Held { text: &all[..1010], whole: 1000, few: false, copies: &[1000], window: 0..1010 };
        let changed = |exact| {
            let new: Vec<_> = all[..1005].iter().copied().chain(5000..5200).collect();
            let plan = plan(&held, &Request { prompt: &new, ..ask(1, exact) });
            (plan.reused, plan.whole, plan.few)
        };
        // An exact request reads its 200 tokens as the whole prompt would. Another one
        // reads them in the form of few tokens, so they serve no exact request later.
        assert_eq!((changed(true), changed(false)), ((1000, 1204, false), (1000, 1000, false)));
    }

    /// The guesses decide which draws a reply uses, and they come from the window.
    #[test]
    fn an_exact_request_needs_the_window_that_its_prompt_would_leave() {
        let old = text(9000);
        let held = Held { text: &old, whole: 6000, few: false, copies: &[1200, 6000], window: 6952..9000 };
        let exact = |tokens: usize| {
            let new = changed(tokens, 6000);
            plan(&held, &Request { exact: true, ..request(&new, &[]) }).reused
        };
        // The reply wrote over the rows from 4,952 on, which this prompt reads.
        assert_eq!(exact(7001), 1200);
        // This one reads rows from 6,952 on.
        assert_eq!(exact(9001), 6000);
        // And this one only its own.
        assert_eq!(exact(8049), 6000);
        assert_eq!(exact(8048), 1200);
        let free = Held { window: 0..usize::MAX, ..held.clone() };
        let new = changed(7001, 6000);
        assert_eq!(plan(&free, &Request { exact: true, ..request(&new, &[]) }).reused, 6000);
    }

    #[test]
    fn without_copies_nothing_is_reused() {
        let (old, new) = (text(5000), text(6000));
        let held = Held { text: &old, whole: 4999, few: false, copies: &[4000], window: 2952..5000 };
        let plan = plan(&held, &Request { limit: 0, ..request(&new, &[500]) });
        assert_eq!(plan, Plan { start: Start::Empty, reused: 0, keep: vec![], make: vec![], whole: 5999, few: false });
    }

    #[test]
    fn copies_stay_while_there_is_room() {
        let (old, new) = (text(9000), text(12_000));
        let held = Held { text: &old, whole: 9000, few: false, copies: &[1200, 4000, 8000], window: 6952..9000 };
        let keep = |limit| {
            let plan = plan(&held, &Request { limit, ..request(&new, &[11_000]) });
            assert_eq!((plan.start, plan.make), (Start::End, vec![11_000, 11_996]));
            plan.keep
        };
        assert_eq!((keep(2), keep(3), keep(8)), (vec![], vec![2], vec![0, 1, 2]));
    }

    /// Whatever the texts are, the plan names places that exist, in order and apart.
    #[test]
    fn plans_are_sound() {
        let mut state = 7_u64;
        let mut next = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 20) as usize % below
        };
        for _ in 0..20_000 {
            let (step, old) = ([BLOCK, 64][next(2)], text(next(5000)));
            let new = changed(1 + next(6000), next(6000));
            let mut copies: Vec<_> = (0..next(9)).map(|_| next(old.len() + 1) / step * step).filter(|&at| at >= NEAR).collect();
            copies.sort_unstable();
            copies.dedup();
            let stable = [next(7000), next(7000)];
            let held = Held { text: &old, whole: next(old.len() + 1), few: next(2) == 0, copies: &copies, window: old.len().saturating_sub(WINDOW)..old.len() };
            let request = Request { prompt: &new, stable: &stable, exact: next(2) == 0, window: WINDOW, step, few: next(3000), limit: next(9) };
            let plan = plan(&held, &request);
            assert!(plan.reused < new.len() && plan.whole < new.len());
            assert!(old[..plan.reused] == new[..plan.reused]);
            assert!(plan.keep.len() + plan.make.len() <= request.limit);
            assert!(plan.keep.iter().all(|&index| copies[index] <= plan.reused) && plan.keep.is_sorted());
            assert!(plan.make.iter().all(|&at| at > plan.reused && at < new.len() && at.is_multiple_of(step) && at >= NEAR));
            assert!(plan.make.windows(2).all(|pair| pair[1] - pair[0] >= NEAR));
            assert!(!request.exact || plan.reused <= held.whole);
        }
    }
}
