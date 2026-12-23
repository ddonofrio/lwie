//! The acceptance rule of an exact speculative pass.
//!
//! A pass consumes `n` known IDs in order. `pass[0]` is the anchor: the last
//! emitted ID, which the model has not consumed yet. `pass[1..]` are the
//! proposals, the IDs a proposer guessed would follow the anchor.
//!
//! Position `i` of the pass consumes `pass[i]` (the token before it) and
//! yields `output[i]`, the model's greedy choice for the token *after*
//! `pass[i]`. So proposal `pass[i]` for `i >= 1` is judged against
//! `output[i - 1]`, never against `output[i]`: it is accepted when it equals
//! `output[i - 1]` and every proposal before it was accepted. `output[i]` is
//! meaningful only while `pass[..=i]` is the model's own sequence; the rule
//! never reads an output past the first rejection.
//!
//! The result counts consumed IDs, anchor included: `keep` is 1 plus the
//! number of accepted proposals, so `1 <= keep <= n`. `next` is
//! `output[keep - 1]`: the model's token at the first disagreement, or after
//! the last position when everything was accepted. A pass therefore emits
//! exactly `keep` new tokens (the accepted proposals and `next`), and `next`
//! becomes the anchor of the following pass. With `n == 1` (no proposal) the
//! pass is a plain single step: `keep == 1` and `next == output[0]`.
use std::io;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Accepted {
    pub keep: usize,
    pub next: u32,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// Apply the rule above. `output` holds one model token per pass position,
/// so `output.len()` is the width the pass computed. A pass with no anchor,
/// or with more IDs than the pass computed (a proposal longer than the pass
/// allows), or fewer, is an error.
pub fn agreement(pass: &[u32], output: &[u32]) -> io::Result<Accepted> {
    if pass.is_empty() {
        return Err(invalid("A pass consumes at least its anchor"));
    }
    if pass.len() != output.len() {
        return Err(invalid(
            "A pass yields exactly one model token per consumed ID",
        ));
    }
    let keep = 1 + pass[1..]
        .iter()
        .zip(output)
        .take_while(|(proposal, model)| proposal == model)
        .count();
    Ok(Accepted {
        keep,
        next: output[keep - 1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // The model's greedy continuation after anchor 88557 is 175891, 71349, 11, 874.
    const OUT: [u32; 4] = [175891, 71349, 11, 874];

    #[test]
    fn no_proposal_is_a_single_step() {
        assert_eq!(
            agreement(&[88557], &[175891]).unwrap(),
            Accepted {
                keep: 1,
                next: 175891
            }
        );
    }

    #[test]
    fn every_proposal_accepted_emits_the_token_after_the_last() {
        let pass = [88557, 175891, 71349, 11];
        assert_eq!(
            agreement(&pass, &OUT).unwrap(),
            Accepted { keep: 4, next: 874 }
        );
    }

    #[test]
    fn first_proposal_rejected_keeps_only_the_anchor() {
        let pass = [88557, 220, 71349, 11];
        assert_eq!(
            agreement(&pass, &OUT).unwrap(),
            Accepted {
                keep: 1,
                next: 175891
            }
        );
    }

    #[test]
    fn rejection_in_the_middle_discards_everything_after_it() {
        assert_eq!(
            agreement(&[88557, 175891, 220, 11], &OUT).unwrap(),
            Accepted {
                keep: 2,
                next: 71349
            }
        );
        assert_eq!(
            agreement(&[88557, 175891, 71349, 220], &OUT).unwrap(),
            Accepted { keep: 3, next: 11 }
        );
        // A later proposal that happens to match does not revive a rejected one.
        assert_eq!(
            agreement(&[88557, 220, 71349, 11], &[175891, 9, 9, 9]).unwrap(),
            Accepted {
                keep: 1,
                next: 175891
            }
        );
    }

    #[test]
    fn widths_other_than_powers_of_two_work() {
        assert_eq!(
            agreement(&[5, 6, 7], &[6, 7, 8]).unwrap(),
            Accepted { keep: 3, next: 8 }
        );
        let pass: Vec<u32> = (0..16).collect();
        let out: Vec<u32> = (1..17).collect();
        assert_eq!(
            agreement(&pass, &out).unwrap(),
            Accepted { keep: 16, next: 16 }
        );
    }

    #[test]
    fn a_proposal_longer_than_the_pass_is_an_error() {
        assert!(agreement(&[88557, 175891, 71349, 11, 874], &OUT).is_err());
        assert!(agreement(&[88557, 175891], &OUT).is_err());
        assert!(agreement(&[], &[]).is_err());
    }
}
