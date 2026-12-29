//! Compares the bounds on the Q6_K head with full scoring.

use lwie_qwen4_metal::decode::Format;
use lwie_qwen4_metal::head::{best, Directions, Head, Prepared, Scheme, Scores, BEST};
use std::collections::BTreeSet;

const WIDTH: usize = 512;
const ROWS: usize = 700;
const SCHEMES: [Scheme; 9] = [
    Scheme::Scales,
    Scheme::Norms,
    Scheme::Planes {
        bits: 0,
        directions: 6,
    },
    Scheme::Planes {
        bits: 1,
        directions: 0,
    },
    Scheme::Planes {
        bits: 2,
        directions: 0,
    },
    Scheme::Planes {
        bits: 2,
        directions: 6,
    },
    Scheme::Planes {
        bits: 3,
        directions: 0,
    },
    Scheme::Planes {
        bits: 4,
        directions: 3,
    },
    Scheme::Planes {
        bits: 5,
        directions: 0,
    },
];

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// From -1 to 1.
    fn value(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32 * 2.0 - 1.0
    }
}

/// Random blocks with scales of both signs, zero and subnormal ones included.
fn packed(random: &mut Random) -> Vec<u8> {
    let scales = [0x1400_u16, 0x9400, 0x1555, 0x0000, 0x0001, 0x1abc];
    let mut packed = Vec::new();
    for block in 0..ROWS * WIDTH / 256 {
        packed.extend((0..208).map(|_| random.next() as u8));
        packed.extend(scales[block % 11 % scales.len()].to_le_bytes());
    }
    // Rows 40 to 79 repeat the 40 rows before them, so many scores tie.
    let row = WIDTH / 256 * 210;
    packed.copy_within(..40 * row, 40 * row);
    packed
}

fn decoded(packed: &[u8]) -> Vec<f32> {
    let mut weights = vec![0.0; packed.len() / 210 * 256];
    Format::Q6_K.decode(packed, &mut weights).unwrap();
    weights
}

/// Hidden rows of several kinds: random, near six directions, equal to a head
/// row, large, tiny and zero.
fn hidden(random: &mut Random, weights: &[f32]) -> Vec<f32> {
    let basis: Vec<f32> = (0..6 * WIDTH).map(|_| random.value()).collect();
    let mut hidden: Vec<f32> = (0..3 * WIDTH).map(|_| random.value()).collect();
    for _ in 0..4 {
        let factors: Vec<f32> = (0..6).map(|_| 3.0 * random.value()).collect();
        hidden.extend((0..WIDTH).map(|i| {
            (0..6)
                .map(|j| factors[j] * basis[j * WIDTH + i])
                .sum::<f32>()
                + 0.01 * random.value()
        }));
    }
    hidden.extend_from_slice(&weights[45 * WIDTH..46 * WIDTH]);
    hidden.extend((0..WIDTH).map(|_| 1e6 * random.value()));
    hidden.extend((0..WIDTH).map(|_| 1e-6 * random.value()));
    hidden.extend([0.0; WIDTH]);
    hidden
}

fn full_score(weights: &[f32], hidden: &[f32]) -> f64 {
    weights
        .iter()
        .zip(hidden)
        .map(|(&weight, &value)| f64::from(weight) * f64::from(value))
        .sum()
}

/// The best rows by a full sort, in the order of Splash.
fn sorted_best(scores: &[f32]) -> Vec<u32> {
    let mut order: Vec<_> = (0..scores.len() as u32).collect();
    order.sort_by(|&a, &b| scores[b as usize].partial_cmp(&scores[a as usize]).unwrap());
    order.truncate(BEST);
    order
}

#[test]
fn every_scheme_keeps_the_best_rows_of_full_scoring() {
    let mut random = Random(7);
    let packed = packed(&mut random);
    let weights = decoded(&packed);
    let hidden = hidden(&mut random, &weights);
    let head = Head::new(packed, WIDTH).unwrap();
    let directions = Directions::fit(&hidden[..7 * WIDTH], WIDTH, 6).unwrap();
    let schemes: Vec<_> = SCHEMES
        .iter()
        .map(|&scheme| Prepared::new(&head, scheme, &directions).unwrap())
        .collect();
    let scores = Scores::new(&head, &schemes, &hidden).unwrap();
    let mut tied = 0;
    for (position, hidden) in hidden.as_chunks::<WIDTH>().0.iter().enumerate() {
        let exact = &scores.exact[position];
        let full: Vec<_> = weights
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .map(|weights| full_score(weights, hidden))
            .collect();
        let length = full_score(hidden, hidden).sqrt();
        for (row, weights) in weights.as_chunks::<WIDTH>().0.iter().enumerate() {
            let slack = 1e-5 * length * full_score(weights, weights).sqrt();
            assert!(
                (f64::from(exact[row]) - full[row]).abs() <= slack,
                "row {row}"
            );
        }
        let expected = sorted_best(exact);
        assert_eq!(best(exact), expected);
        tied += expected
            .windows(2)
            .filter(|pair| exact[pair[0] as usize] == exact[pair[1] as usize])
            .count();

        for (scheme, name) in SCHEMES.iter().enumerate() {
            for (row, bound) in scores.bounds[scheme][position].iter().enumerate() {
                assert!(
                    bound.upper >= exact[row],
                    "{name:?} position {position} row {row}"
                );
                assert!(
                    f64::from(bound.upper) >= full[row],
                    "{name:?} position {position} row {row}"
                );
            }
            let previous = best(&scores.exact[position.saturating_sub(1)]);
            for seeds in [
                scores.first_pass_best(scheme, position),
                previous,
                expected.clone(),
                Vec::new(),
            ] {
                let kept = scores.survivors(scheme, position, &seeds);
                // Score only the kept rows, as the second pass does.
                let mut partial = vec![f32::NEG_INFINITY; ROWS];
                kept.iter()
                    .for_each(|&row| partial[row as usize] = exact[row as usize]);
                assert_eq!(best(&partial), expected, "{name:?} position {position}");
                assert!(seeds.iter().all(|seed| kept.contains(seed)));
                assert!(!seeds.is_empty() || kept.len() == ROWS);
            }
        }
    }
    assert!(tied > 0, "the repeated rows give ties among the best");
}

/// The worst input for a row is its own remainder. The bound must reach the score
/// there and exceed it by little.
#[test]
fn the_bound_is_tight_for_the_worst_input() {
    let mut random = Random(11);
    let packed = packed(&mut random);
    let weights = decoded(&packed);
    let head = Head::new(packed.clone(), WIDTH).unwrap();
    let none = Directions::none(WIDTH);
    for bits in 1..6 {
        let scheme = Prepared::new(
            &head,
            Scheme::Planes {
                bits,
                directions: 0,
            },
            &none,
        )
        .unwrap();
        for row in [0, 6, 8, 300] {
            let low = 6 - bits;
            let remainder: Vec<f32> = (row * WIDTH..(row + 1) * WIDTH)
                .map(|i| {
                    let block = &packed[i / 256 * 210..][..210];
                    let unit = {
                        let mut unit = [0.0; 256];
                        // The same scales with every code at 33, which stands for one.
                        let mut ones = block.to_vec();
                        ones[..128].fill(0x11);
                        ones[128..192].fill(0xaa);
                        Format::Q6_K.decode(&ones, &mut unit).unwrap();
                        unit[i % 256]
                    };
                    if unit == 0.0 {
                        return 0.0;
                    }
                    let code = (weights[i] / unit).round() as i32 + 32;
                    let middle = ((1 << low) - 1) as f32 / 2.0;
                    unit * ((code & ((1 << low) - 1)) as f32 - middle)
                })
                .collect();
            let energy = full_score(&remainder, &remainder);
            assert!(energy > 0.0);
            let scores = Scores::new(&head, std::slice::from_ref(&scheme), &remainder).unwrap();
            let (exact, bound) = (scores.exact[0][row], scores.bounds[0][0][row]);
            assert!(bound.upper >= exact);
            assert!(
                f64::from(bound.upper - exact) <= 0.02 * energy,
                "bits {bits} row {row}: {bound:?} {exact} {energy}"
            );
        }
    }
}

/// Rows whose codes are all at one end, so an input of one sign reaches the bound.
#[test]
fn the_scale_bound_is_tight_at_both_ends_of_the_codes() {
    // The scale is 2^-10 and the multipliers are 5 or -5.
    let row = |code: u8, multiplier: i8| {
        let mut block = [code; 210];
        block[192..208].fill(multiplier as u8);
        block[208..].copy_from_slice(&0x1400_u16.to_le_bytes());
        block
    };
    let packed = [row(0, 5), row(0, -5), row(255, 5), row(255, -5)].concat();
    let head = Head::new(packed, 256).unwrap();
    let none = Directions::none(256);
    let schemes =
        [Scheme::Scales, Scheme::Norms].map(|scheme| Prepared::new(&head, scheme, &none).unwrap());
    let hidden = [[1.0; 256], [-1.0; 256]].concat();
    let scores = Scores::new(&head, &schemes, &hidden).unwrap();
    for (position, exact) in [[-40.0, 40.0, 38.75, -38.75], [40.0, -40.0, -38.75, 38.75]]
        .iter()
        .enumerate()
    {
        assert_eq!(scores.exact[position], exact);
        for (row, bound) in scores.bounds[0][position].iter().enumerate() {
            // The largest score that any codes give with this sign of the scale.
            let most = if row % 2 == position { 38.75 } else { 40.0 };
            assert!((most..most + 0.01).contains(&bound.upper), "{bound:?}");
        }
        for (row, bound) in scores.bounds[1][position].iter().enumerate() {
            let norm = if row < 2 { 40.0 } else { 38.75 };
            assert!((norm..norm + 0.01).contains(&bound.upper), "{bound:?}");
        }
    }
}

/// With every code at the end that its input asks for, the score is the bound of
/// the scales before rounding. Rounding then puts some scores above the real sum,
/// and only the margin covers them.
#[test]
fn the_margin_covers_scores_that_round_up() {
    let mut random = Random(17);
    let mut above = 0;
    for _ in 0..20 {
        let hidden: Vec<f32> = (0..2048).map(|_| random.value()).collect();
        let mut packed = vec![0; 8 * 210];
        for (block, hidden) in packed
            .as_chunks_mut::<210>()
            .0
            .iter_mut()
            .zip(hidden.as_chunks::<256>().0)
        {
            for (i, _) in hidden.iter().enumerate().filter(|(_, value)| **value > 0.0) {
                let (half, run, l) = (i / 128, i / 32 % 4, i % 32);
                block[64 * half + 32 * (run % 2) + l] |= 15 << (4 * (run / 2));
                block[128 + 32 * half + l] |= 3 << (2 * run);
            }
            block[192..208]
                .iter_mut()
                .for_each(|multiplier| *multiplier = (random.next() % 127 + 1) as u8);
            block[208..].copy_from_slice(&0x1555_u16.to_le_bytes());
        }
        let full = full_score(&decoded(&packed), &hidden);
        let head = Head::new(packed, 2048).unwrap();
        let none = Directions::none(2048);
        let scheme = Prepared::new(&head, Scheme::Scales, &none).unwrap();
        let scores = Scores::new(&head, &[scheme], &hidden).unwrap();
        let (exact, upper) = (scores.exact[0][0], scores.bounds[0][0][0].upper);
        assert!(
            upper >= exact && f64::from(upper) < full * 1.0001,
            "{upper} {exact} {full}"
        );
        above += usize::from(f64::from(exact) > full * (1.0 + 1e-7));
    }
    assert!(above > 0, "no score rounds up past the real sum");
}

#[test]
#[should_panic(expected = "a seed is repeated")]
fn a_repeated_seed_is_refused() {
    let head = Head::new(packed(&mut Random(5)), WIDTH).unwrap();
    let none = Directions::none(WIDTH);
    let scheme = Prepared::new(&head, Scheme::Scales, &none).unwrap();
    Scores::new(&head, &[scheme], &[1.0; WIDTH])
        .unwrap()
        .survivors(0, 0, &[3; BEST]);
}

#[test]
fn direction_products_are_rounded_within_the_bound() {
    let mut random = Random(13);
    let packed = packed(&mut random);
    let weights = decoded(&packed);
    let head = Head::new(packed, WIDTH).unwrap();
    // Three random rows and one head row span the directions. Every input is a
    // mix of them, so only the rounding of the stored products separates the
    // estimate from the score.
    let mut span: Vec<f32> = (0..3 * WIDTH).map(|_| random.value()).collect();
    let own = 6;
    let length = full_score(
        &weights[own * WIDTH..][..WIDTH],
        &weights[own * WIDTH..][..WIDTH],
    )
    .sqrt() as f32;
    span.extend(
        weights[own * WIDTH..][..WIDTH]
            .iter()
            .map(|weight| weight / length),
    );
    let directions = Directions::fit(&span, WIDTH, 4).unwrap();
    let scheme = Prepared::new(
        &head,
        Scheme::Planes {
            bits: 0,
            directions: 4,
        },
        &directions,
    )
    .unwrap();
    let mixes: Vec<f32> = (0..16)
        .flat_map(|_| {
            let factors: Vec<f32> = (0..4).map(|_| random.value()).collect();
            (0..WIDTH)
                .map(|i| (0..4).map(|j| factors[j] * span[j * WIDTH + i]).sum())
                .collect::<Vec<f32>>()
        })
        .collect();
    let scores = Scores::new(&head, std::slice::from_ref(&scheme), &mixes).unwrap();
    for (exact, bounds) in scores.exact.iter().zip(&scores.bounds[0]) {
        assert!(exact
            .iter()
            .zip(bounds)
            .all(|(exact, bound)| bound.upper >= *exact));
    }
    // The directions hold the whole head row, so nothing is left to bound for any input.
    let input: Vec<f32> = (0..WIDTH).map(|_| random.value()).collect();
    let scores = Scores::new(&head, &[scheme], &input).unwrap();
    let gap = scores.bounds[0][0][own].upper - scores.exact[0][own];
    let most = length * full_score(&input, &input).sqrt() as f32;
    assert!(gap >= 0.0 && gap < 0.02 * most, "{gap} of {most}");
}

#[test]
fn directions_remove_the_part_that_hidden_rows_share() {
    let mut random = Random(3);
    let packed = packed(&mut random);
    let weights = decoded(&packed);
    let all = hidden(&mut random, &weights);
    let near = &all[3 * WIDTH..7 * WIDTH];
    let head = Head::new(packed, WIDTH).unwrap();
    // The fit sees three of the four rows, and ten directions are more than they span.
    let directions = Directions::fit(&near[..3 * WIDTH], WIDTH, 10).unwrap();
    let count = |count| {
        let scheme = Prepared::new(
            &head,
            Scheme::Planes {
                bits: 2,
                directions: count,
            },
            &directions,
        )
        .unwrap();
        let scores = Scores::new(&head, &[scheme], &near[..WIDTH]).unwrap();
        scores.survivors(0, 0, &best(&scores.exact[0])).len()
    };
    let (without, with) = (count(0), count(10));
    assert!(
        with <= BEST + 5 && without > 2 * with,
        "{without} rows without directions, {with} with them"
    );
}

#[test]
fn a_zero_input_ties_every_row() {
    let head = Head::new(packed(&mut Random(5)), WIDTH).unwrap();
    let none = Directions::none(WIDTH);
    let scheme = Prepared::new(
        &head,
        Scheme::Planes {
            bits: 2,
            directions: 0,
        },
        &none,
    )
    .unwrap();
    let scores = Scores::new(&head, &[scheme], &[0.0; WIDTH]).unwrap();
    let first: Vec<u32> = (0..BEST as u32).collect();
    assert_eq!(best(&scores.exact[0]), first);
    assert_eq!(best(&[0.0, -0.0, 1.0]), [2, 0, 1]);
    assert_eq!(scores.survivors(0, 0, &first).len(), ROWS);
}

#[test]
fn passes_count_the_bytes_of_the_real_width() {
    let bytes = |scheme: Scheme| {
        [
            scheme.head_bytes(2048),
            scheme.extra_bytes(2048),
            scheme.rest_bytes(2048),
        ]
    };
    assert_eq!(bytes(Scheme::Scales), [144, 0, 1536]);
    assert_eq!(bytes(Scheme::Norms), [0, 132, 1680]);
    assert_eq!(
        bytes(Scheme::Planes {
            bits: 0,
            directions: 128
        }),
        [0, 148, 1680]
    );
    assert_eq!(
        bytes(Scheme::Planes {
            bits: 2,
            directions: 0
        }),
        [656, 16, 1024]
    );
    assert_eq!(
        bytes(Scheme::Planes {
            bits: 4,
            directions: 16
        }),
        [1168, 36, 512]
    );
}

#[test]
fn incomplete_or_invalid_inputs_are_refused() {
    let whole = packed(&mut Random(9));
    let none = Directions::none(WIDTH);
    assert!(Head::new(whole[..whole.len() - 1].to_vec(), WIDTH).is_err());
    assert!(Head::new(whole.clone(), 100).is_err());
    let mut broken = whole.clone();
    broken[208..210].copy_from_slice(&0x7c00_u16.to_le_bytes());
    assert!(Head::new(broken, WIDTH).is_err());
    let head = Head::new(whole, WIDTH).unwrap();
    assert!(Prepared::new(
        &head,
        Scheme::Planes {
            bits: 6,
            directions: 0
        },
        &none
    )
    .is_err());
    assert!(Prepared::new(
        &head,
        Scheme::Planes {
            bits: 2,
            directions: 1
        },
        &none
    )
    .is_err());
    assert!(Directions::fit(&[1.0; 10], WIDTH, 1).is_err());
    assert!(Scores::new(&head, &[], &[1.0; WIDTH - 1]).is_err());
    assert!(Scores::new(&head, &[], &[f32::NAN; WIDTH]).is_err());
    let rows: BTreeSet<_> = [head.rows(), head.width(), head.row_bytes()].into();
    assert_eq!(rows, [420, WIDTH, ROWS].into());
}
