//! The selection of the best tokens and the sampler.

use lwie_qwen4_metal::output::penalties::{History, Penalties};
use lwie_qwen4_metal::output::sampler::{draw, Settings, Share, Uniforms};
use lwie_qwen4_metal::output::{best_of, Candidate, MOST_KEPT, WHOLE_ERROR};
use lwie_qwen4_metal::speculation::{Draws, Seeded};

/// Scores with ties, zeros of both signs, infinities and NaNs.
fn scores(count: usize, seed: u64) -> Vec<f32> {
    let uniforms = Uniforms::new(seed);
    (0..count as u32)
        .map(|id| {
            let (kind, value) = (uniforms.at(id, 0), uniforms.at(id, 1) as f32 * 20.0 - 10.0);
            match (kind * 1000.0) as u32 {
                0 => f32::NAN,
                1 => -f32::NAN,
                2 => f32::NEG_INFINITY,
                3..100 => -0.0,
                100..200 => 0.0,
                200..700 => value.round(),
                _ => value,
            }
        })
        .collect()
}

/// Sorts every token, which `best_of` does not.
fn sorted(scores: &[f32], admitted: Option<&[u32]>, keep: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<_> = scores
        .iter()
        .enumerate()
        .filter(|(id, score)| {
            !score.is_nan() && admitted.is_none_or(|words| words[id / 32] & 1 << (id % 32) != 0)
        })
        .map(|(id, score)| (id as u32, *score))
        .collect();
    // Stable, so equal scores stay in the order of their IDs.
    all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    all.truncate(keep);
    all
}

fn pairs(best: &[Candidate]) -> Vec<(u32, f32)> {
    best.iter().map(|one| (one.id, one.score)).collect()
}

#[test]
fn the_best_tokens_are_in_order_and_admitted() {
    let scores = scores(3000, 1);
    let words: Vec<u32> = (0..3000_u32.div_ceil(32))
        .map(|word| word.wrapping_mul(0x9e37_79b9))
        .collect();
    for keep in [0, 1, 20, 64, 500, 5000] {
        for admitted in [None, Some(&words[..]), Some(&[0; 94][..])] {
            assert_eq!(
                pairs(&best_of(&scores, admitted, keep)),
                sorted(&scores, admitted, keep),
                "{keep}"
            );
        }
    }
}

#[test]
fn the_odds_equal_those_of_the_fidelity_tool() {
    let lines: Vec<_> = include_str!("fixtures/output/odds.txt").lines().collect();
    assert_eq!(lines.len(), 12);
    for [scores, odds] in lines.as_chunks::<2>().0 {
        let scores: Vec<f32> = scores
            .split(' ')
            .map(|score| score.parse().unwrap())
            .collect();
        let expected: Vec<(u32, f64)> = odds
            .split(' ')
            .map(|share| {
                let (id, odds) = share.split_once(':').unwrap();
                (id.parse().unwrap(), odds.parse().unwrap())
            })
            .collect();
        let settings = Settings::LAUNCH;
        let found = settings
            .odds(&best_of(&scores, None, settings.kept()))
            .unwrap();
        assert_eq!(found.len(), expected.len());
        for (found, (id, odds)) in found.iter().zip(expected) {
            assert_eq!(found.id, id);
            assert!((found.odds - odds).abs() < 1e-14, "{found:?} {odds}");
        }
    }
}

fn candidates(weights: &[u32]) -> Vec<Candidate> {
    weights
        .iter()
        .zip(0..)
        .map(|(&weight, id)| Candidate {
            id,
            score: (weight as f32).ln(),
        })
        .collect()
}

/// Every descending list of up to five weights from 1 to 4.
fn small_cases() -> Vec<Vec<u32>> {
    let (mut all, mut last) = (Vec::new(), vec![Vec::new()]);
    for _ in 0..5 {
        last = last
            .iter()
            .flat_map(|list: &Vec<u32>| {
                (1..=*list.last().unwrap_or(&4)).map(move |weight| [&list[..], &[weight]].concat())
            })
            .collect();
        all.extend(last.clone());
    }
    all
}

#[test]
fn top_p_keeps_the_fewest_tokens_whose_part_passes_it() {
    for weights in small_cases() {
        for top_k in 1..=5 {
            let kept = &weights[..top_k.min(weights.len())];
            let total: u32 = kept.iter().sum();
            // Between two sums of whole weights, so that no rounding decides.
            for half in 0..total {
                let top_p = (f64::from(half) + 0.5) / f64::from(total);
                let fewest = (1..=kept.len())
                    .find(|&count| kept[..count].iter().sum::<u32>() > half)
                    .unwrap();
                let settings = Settings {
                    temperature: 1.0,
                    top_k,
                    top_p,
                    min_p: 0.0,
                };
                let found = settings.odds(&candidates(&weights)).unwrap();
                assert_eq!(found.len(), fewest, "{weights:?} {settings:?}");
                let sum: u32 = kept[..fewest].iter().sum();
                for (share, &weight) in found.iter().zip(kept) {
                    assert!((share.odds - f64::from(weight) / f64::from(sum)).abs() < 1e-6);
                }
            }
        }
    }
    // Equal scores have exact weights. A part equal to top_p does not pass it.
    let equal = candidates(&[1; 4]);
    for (top_p, count) in [(0.0, 1), (0.25, 2), (0.5, 3), (0.75, 4), (1.0, 4)] {
        assert_eq!(
            Settings {
                temperature: 1.0,
                top_k: 0,
                top_p,
                min_p: 0.0
            }
            .odds(&equal)
            .unwrap()
            .len(),
            count
        );
    }
}

#[test]
fn temperature_and_min_p_shape_the_odds() {
    let best = candidates(&[4, 2, 1]);
    let all = Settings {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };
    let odds = |settings: Settings| {
        settings
            .odds(&best)
            .unwrap()
            .iter()
            .map(|share| share.odds)
            .collect::<Vec<_>>()
    };
    let near = |found: Vec<f64>, expected: &[f64]| {
        assert_eq!(found.len(), expected.len(), "{found:?}");
        assert!(
            found
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-6),
            "{found:?}"
        );
    };
    // Half the temperature squares the weights.
    near(
        odds(Settings {
            temperature: 0.5,
            ..all
        }),
        &[16.0 / 21.0, 4.0 / 21.0, 1.0 / 21.0],
    );
    near(
        odds(Settings { min_p: 0.4, ..all }),
        &[2.0 / 3.0, 1.0 / 3.0],
    );
    // The cut of top_p reads what min_p leaves.
    near(
        odds(Settings {
            min_p: 0.4,
            top_p: 0.6,
            ..all
        }),
        &[1.0],
    );
    near(
        odds(Settings {
            temperature: 0.0,
            ..all
        }),
        &[1.0],
    );
    near(
        odds(Settings {
            temperature: 1e-300,
            ..all
        }),
        &[1.0],
    );
}

#[test]
fn a_row_without_a_finite_best_score_is_an_error() {
    for best in [
        vec![],
        vec![Candidate {
            id: 0,
            score: f32::NEG_INFINITY,
        }],
        vec![Candidate {
            id: 0,
            score: f32::INFINITY,
        }],
    ] {
        assert!(Settings::LAUNCH.odds(&best).is_err());
    }
}

#[test]
fn settings_choose_the_path_and_refuse_bad_values() {
    let launch = Settings::LAUNCH;
    launch.validate().unwrap();
    assert_eq!(launch.kept(), 20);
    assert_eq!(
        Settings {
            temperature: 0.0,
            ..launch
        }
        .kept(),
        1
    );
    assert_eq!(
        Settings {
            top_k: MOST_KEPT,
            ..launch
        }
        .kept(),
        MOST_KEPT
    );
    assert!(!Settings {
        top_k: MOST_KEPT,
        ..launch
    }
    .is_wider());
    for top_k in [0, MOST_KEPT + 1, usize::MAX] {
        assert_eq!(Settings { top_k, ..launch }.kept(), MOST_KEPT);
        assert!(Settings { top_k, ..launch }.is_wider());
        assert!(!Settings {
            top_k,
            temperature: 0.0,
            ..launch
        }
        .is_wider());
    }
    for wrong in [
        Settings {
            temperature: -1.0,
            ..launch
        },
        Settings {
            temperature: f64::NAN,
            ..launch
        },
        Settings {
            top_p: 1.1,
            ..launch
        },
        Settings {
            min_p: f64::NAN,
            ..launch
        },
    ] {
        assert!(wrong.validate().is_err());
    }
}

/// The odds from the best 128 and the whole weight, as the engine takes them, equal
/// those of a full sort, whatever error the weight has within its limit.
#[test]
fn a_request_past_the_selection_gets_the_odds_of_a_full_sort() {
    let uniforms = Uniforms::new(11);
    let (mut proven, mut asked) = (0, 0);
    // From one clear token to a nearly flat row, where thousands stay.
    for (case, spread) in [0.02, 0.2, 0.5, 1.0, 2.0].into_iter().enumerate() {
        let scores: Vec<f32> = (0..20_000)
            .map(|id| {
                // The logarithm of a power law with noise, rounded so that some tie.
                let place = 1.0 + uniforms.at(id, case as u32) * 20_000.0;
                match id % 500 {
                    0 => f32::NAN,
                    1 => f32::NEG_INFINITY,
                    _ => ((-place.ln() / spread) as f32 * 64.0).round() / 64.0,
                }
            })
            .collect();
        let full = sorted(&scores, None, scores.len())
            .into_iter()
            .map(|(id, score)| Candidate { id, score })
            .collect::<Vec<_>>();
        for top_k in [0, 129, 200, 5000, 1 << 40] {
            for top_p in [0.0, 0.5, 0.95, 0.999, 1.0] {
                for min_p in [0.0, 0.05, 1e-4] {
                    for temperature in [0.3, 1.0, 1.7] {
                        let settings = Settings {
                            temperature,
                            top_k,
                            top_p,
                            min_p,
                        };
                        let expected = settings.odds(&full).unwrap();
                        let same = |found: &[Share]| {
                            assert_eq!(found.len(), expected.len(), "{settings:?} {spread}");
                            assert!(found
                                .iter()
                                .zip(&expected)
                                .all(|(a, b)| a.id == b.id && (a.odds - b.odds).abs() < 1e-12));
                        };
                        same(&settings.odds_of(&scores).unwrap());
                        let whole: f64 = full
                            .iter()
                            .map(|one| (f64::from(one.score - full[0].score) / temperature).exp())
                            .sum();
                        for off in [-1.0, 0.0, 1.0] {
                            asked += 1;
                            if let Some(found) = settings
                                .odds_within(
                                    &full[..MOST_KEPT],
                                    whole * (1.0 + off * 0.9 * WHOLE_ERROR),
                                    WHOLE_ERROR,
                                )
                                .unwrap()
                            {
                                proven += 1;
                                same(&found);
                            }
                        }
                    }
                }
            }
        }
    }
    let scores = [1.0; 200]
        .iter()
        .zip(0..)
        .map(|(&score, id)| Candidate { id, score })
        .collect::<Vec<_>>();
    for whole in [f64::NAN, f64::INFINITY, 0.0, 127.0] {
        let settings = Settings {
            top_k: 0,
            ..Settings::LAUNCH
        };
        assert_eq!(
            settings
                .odds_within(&scores[..MOST_KEPT], whole, WHOLE_ERROR)
                .unwrap(),
            None,
            "{whole}"
        );
    }
    // The proof is of use only if most rows need nothing else.
    assert!(proven * 2 > asked, "{proven} of {asked}");
}

/// The mean of the odds over the uniform numbers is the odds of each token.
#[test]
fn one_other_token_stands_for_all_that_were_not_selected() {
    let uniforms = Uniforms::new(12);
    for (count, keep, steps) in [(40, 4, 50_000), (3000, 128, 5_000), (128, 128, 1)] {
        let mut scores: Vec<f32> = (0..count)
            .map(|id| uniforms.at(id, 0) as f32 * 6.0)
            .collect();
        if count > keep {
            [scores[1], scores[2], scores[3]] = [f32::NAN, f32::NEG_INFINITY, -200.0];
        }
        for (temperature, min_p) in [(1.0, 0.0), (0.7, 0.0), (1.5, 0.05)] {
            let settings = Settings {
                temperature,
                top_k: 0,
                top_p: 1.0,
                min_p,
            };
            assert!(settings.is_uncut());
            let expected = settings
                .odds(&best_of(&scores, None, scores.len()))
                .unwrap();
            let best = best_of(&scores, None, keep as usize);
            let mut mean = vec![0.0; count as usize];
            for step in 0..steps {
                let found = settings
                    .odds_with_one_other(&best, &scores, (f64::from(step) + 0.5) / f64::from(steps))
                    .unwrap();
                assert!(found.len() <= best.len() + 1);
                found
                    .iter()
                    .for_each(|share| mean[share.id as usize] += share.odds / f64::from(steps));
            }
            for share in &expected {
                let error = (mean[share.id as usize] - share.odds).abs();
                assert!(
                    error < 1.0 / f64::from(steps),
                    "{count} tokens, {settings:?}, {share:?}: {error:e}"
                );
            }
            assert!((mean.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
    }
    let launch = Settings::LAUNCH;
    for cut in [
        launch,
        Settings {
            top_p: 1.0,
            ..launch
        },
        Settings { top_k: 0, ..launch },
        Settings {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        },
    ] {
        assert!(!cut.is_uncut());
    }
}

const PENALTIES: Penalties = Penalties {
    presence: 0.75,
    frequency: -0.5,
    repetition: 1.25,
};

/// Changes the scores by the text alone, without a list.
fn changed(penalties: Penalties, scores: &[f32], prompt: &[u32], reply: &[u32]) -> Vec<f32> {
    scores
        .iter()
        .zip(0..)
        .map(|(&score, token)| {
            let count = reply.iter().filter(|&&other| other == token).count() as f32;
            if count == 0.0 && !prompt.contains(&token) {
                return score;
            }
            let factor = if score > 0.0 {
                1.0 / penalties.repetition
            } else {
                penalties.repetition
            } as f32;
            let once = if count > 0.0 { penalties.presence } else { 0.0 } as f32;
            score * factor - (penalties.frequency as f32 * count + once)
        })
        .collect()
}

/// A prompt, and a reply with a path after it, over few tokens so that many repeat.
fn text(seed: u64) -> [Vec<u32>; 3] {
    let uniforms = Uniforms::new(seed);
    let part = |which, count| {
        (0..count)
            .map(|at| (uniforms.at(at, which) * 40.0) as u32)
            .collect()
    };
    [
        part(0, 9),
        part(1, seed as u32 % 30),
        part(2, 1 + seed as u32 % 16),
    ]
}

#[test]
fn penalties_count_the_text_and_the_path() {
    let row: Vec<f32> = (0..50).map(|id| id as f32 - 25.0).collect();
    for seed in 0..200 {
        let [prompt, reply, path] = text(seed);
        for penalties in [
            PENALTIES,
            Penalties {
                repetition: 1.0,
                ..PENALTIES
            },
            Penalties {
                repetition: 0.8,
                ..Penalties::NONE
            },
        ] {
            let mut history = History::new(penalties, &prompt);
            // Tokens of the prompt are read too, and count as nothing more.
            (0..)
                .zip(prompt.iter().chain(&reply))
                .for_each(|(position, &token)| history.add(position, token));
            let along =
                history.along(((prompt.len() + reply.len()) as u32..).zip(path.iter().copied()));
            let mut found = row.clone();
            history.penalize(&mut found, &along);
            assert_eq!(
                found,
                changed(penalties, &row, &prompt, &[&reply[..], &path].concat()),
                "{seed}"
            );
        }
    }
    // A pass that still reads the prompt adds nothing for it.
    let history = History::new(PENALTIES, &[5, 6]);
    assert_eq!(
        history.along([(1, 6), (2, 5), (3, 7), (4, 5)]),
        [[5, 2], [7, 1]]
    );
    PENALTIES.validate().unwrap();
    for wrong in [
        Penalties {
            presence: 2.1,
            ..PENALTIES
        },
        Penalties {
            frequency: f64::NAN,
            ..PENALTIES
        },
        Penalties {
            repetition: 0.0,
            ..PENALTIES
        },
    ] {
        assert!(wrong.validate().is_err());
    }
}

/// The token that stands for the others must not follow the draws of the reply, which
/// start from the same seed.
#[test]
fn the_numbers_of_a_seed_and_of_its_complement_are_unrelated() {
    const COUNT: u32 = 20_000;
    for seed in [0, 1, 7, u64::MAX, 0x9e37_79b9_7f4a_7c15] {
        let (own, other) = (Uniforms::new(!seed), Uniforms::new(seed));
        let mut drawn = Seeded::new(seed);
        let (mut near, mut nearer) = (0.0, 0.0);
        for position in 0..COUNT {
            let centre = own.at(position, 0) - 0.5;
            near += centre * (other.at(position, 0) - 0.5) * 12.0;
            // Two choices of equal weight tell on which side of a half the number is.
            nearer += centre * (drawn.pick(&[0.5, 0.5]) as f64 - 0.5) * 48_f64.sqrt();
        }
        // Five standard deviations of a correlation.
        let limit = 5.0 * f64::from(COUNT).sqrt();
        assert!(
            near.abs() < limit && nearer.abs() < limit,
            "{seed}: {near} {nearer}"
        );
    }
}

#[test]
fn draws_follow_the_odds_and_repeat_with_the_seed() {
    let shares = [
        Share { id: 7, odds: 0.5 },
        Share { id: 3, odds: 0.25 },
        Share { id: 9, odds: 0.25 },
    ];
    for (uniform, id) in [
        (0.0, 7),
        (0.4999, 7),
        (0.5, 3),
        (0.7499, 3),
        (0.75, 9),
        (1.0 - f64::EPSILON / 2.0, 9),
    ] {
        assert_eq!(draw(&shares, uniform), id);
    }
    let (first, again, other) = (Uniforms::new(5), Uniforms::new(5), Uniforms::new(6));
    let mut counts = [0_u32; 10];
    for position in 0..40_000 {
        let uniform = first.at(position, 0);
        assert!((0.0..1.0).contains(&uniform) && uniform == again.at(position, 0));
        assert!(uniform != other.at(position, 0) && uniform != first.at(position, 1));
        counts[draw(&shares, uniform) as usize] += 1;
    }
    // Five standard deviations of a count are 500 and 433.
    assert!(
        counts[7].abs_diff(20_000) < 500 && counts[3].abs_diff(10_000) < 433,
        "{counts:?}"
    );
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{pairs, scores, sorted, PENALTIES};
    use lwie_qwen4_metal::dense_product::Rows;
    use lwie_qwen4_metal::metal::Device;
    use lwie_qwen4_metal::output::penalties::{History, Penalize, Stored};
    use lwie_qwen4_metal::output::sampler::Uniforms;
    use lwie_qwen4_metal::output::{Selection, MOST_KEPT, WHOLE_ERROR};

    #[test]
    fn the_selection_equals_a_full_sort() {
        let device = Device::open().unwrap();
        // The size of the model, one with a last block that is not whole, and one
        // with fewer tokens than the selection keeps.
        for (vocabulary, rows) in [(248_320, 16), (5003, 5), (40, 2)] {
            let selection = Selection::new(&device, vocabulary, rows).unwrap();
            let stride = vocabulary + 7;
            let mut values = scores(rows * stride, 3);
            // Rows of equal scores, and of scores that only rise.
            values[..vocabulary].fill(1.5);
            values[stride..][..vocabulary]
                .iter_mut()
                .zip(0..)
                .for_each(|(value, id)| *value = id as f32);
            let blocks = vocabulary.div_ceil(32);
            let mut words: Vec<u32> = (0..(rows * blocks) as u32)
                .map(|word| word.wrapping_mul(0x9e37_79b9))
                .collect();
            // The last row admits three tokens.
            words[(rows - 1) * blocks..].fill(0);
            words[(rows - 1) * blocks] = 0b10110;
            let (stored, mask) = (
                device.buffer_of(&values).unwrap().whole(),
                device.buffer_of(&words).unwrap().whole(),
            );
            for admitted in [None, Some(&mask)] {
                let expected: Vec<_> = (0..rows)
                    .map(|row| {
                        let own = admitted.map(|_| &words[row * blocks..][..blocks]);
                        sorted(&values[row * stride..][..vocabulary], own, MOST_KEPT)
                    })
                    .collect();
                for keep in [1, 2, 20, 32, 33, 64, 65, 96, 100, MOST_KEPT] {
                    let best = device.buffer(Selection::bytes(keep, rows)).unwrap().whole();
                    let mut command = device.command().unwrap();
                    selection.encode(
                        &mut command,
                        Rows {
                            view: &stored,
                            stride,
                        },
                        admitted,
                        keep,
                        &best,
                        rows,
                    );
                    command.commit().wait().unwrap();
                    for (row, expected) in expected.iter().enumerate() {
                        // SAFETY: the only command that writes them has ended.
                        let found = unsafe { Selection::read(&best, keep, row) };
                        assert_eq!(
                            pairs(&found),
                            expected[..keep.min(expected.len())],
                            "{vocabulary} tokens, keep {keep}, row {row}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_whole_weight_equals_a_sum_in_doubles() {
        let device = Device::open().unwrap();
        for (vocabulary, rows) in [(248_320, 16), (5003, 5), (40, 2)] {
            let selection = Selection::new(&device, vocabulary, rows).unwrap();
            let mut values = scores(rows * vocabulary, 3);
            // Equal scores give the largest sum, and one clear token the smallest.
            values[..vocabulary].fill(-1.5);
            values[vocabulary] = 200.0;
            let words: Vec<u32> = (0..(rows * vocabulary.div_ceil(32)) as u32)
                .map(|word| word.wrapping_mul(0x9e37_79b9) | 1)
                .collect();
            let (stored, mask) = (
                device.buffer_of(&values).unwrap().whole(),
                device.buffer_of(&words).unwrap().whole(),
            );
            let weights = device.buffer(rows * 4).unwrap().whole();
            for admitted in [None, Some(&mask)] {
                for temperature in [0.05_f32, 1.0, 2.0] {
                    let operand = Rows {
                        view: &stored,
                        stride: vocabulary,
                    };
                    let mut command = device.command().unwrap();
                    selection.encode_blocks(&mut command, operand, admitted, rows);
                    command.barrier();
                    selection.encode_whole(
                        &mut command,
                        operand,
                        admitted,
                        temperature,
                        &weights,
                        rows,
                    );
                    command.commit().wait().unwrap();
                    // SAFETY: the only command that writes them has ended.
                    let found: Vec<f32> = unsafe { weights.read(0, rows) };
                    for (row, found) in found.into_iter().enumerate() {
                        let own = admitted.map(|_| {
                            &words[row * vocabulary.div_ceil(32)..][..vocabulary.div_ceil(32)]
                        });
                        let all =
                            sorted(&values[row * vocabulary..][..vocabulary], own, vocabulary);
                        let sum: f64 = all
                            .iter()
                            .map(|one| {
                                ((f64::from(one.1) - f64::from(all[0].1)) / f64::from(temperature))
                                    .exp()
                            })
                            .sum();
                        let error = (f64::from(found) / sum - 1.0).abs();
                        assert!(error < WHOLE_ERROR, "{vocabulary} tokens at {temperature}, row {row}: {found} and {sum}, {error:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_device_changes_the_scores_as_the_host_does() {
        let device = Device::open().unwrap();
        let penalize = Penalize::new(&device).unwrap();
        let (vocabulary, rows) = (5003, 16);
        let uniforms = Uniforms::new(5);
        let values: Vec<f32> = (0..(rows * vocabulary) as u32)
            .map(|at| uniforms.at(at, 0) as f32 * 40.0 - 20.0)
            .collect();
        // Lists that end before, at and after the end of a group.
        for listed in [0, 1, 239, 240, 241, 3000] {
            let prompt: Vec<u32> = (0..listed).map(|id| id * 5 % 5003).collect();
            let mut stored =
                Stored::new(&device, History::new(PENALTIES, &prompt), vocabulary).unwrap();
            let scores = device.buffer_of(&values).unwrap().whole();
            let mut expected = values.clone();
            // The second pass has more text, and changes the scores once more.
            for pass in 0..2 {
                let along: Vec<_> = (0..rows as u32)
                    .map(|row| {
                        stored.history.along(
                            (0..row).map(|at| (listed + 100 + at, (at * at * 5 + pass) % 60)),
                        )
                    })
                    .collect();
                for (row, along) in along.iter().enumerate() {
                    stored
                        .history
                        .penalize(&mut expected[row * vocabulary..][..vocabulary], along);
                }
                // SAFETY: no command runs.
                unsafe { stored.place(along) };
                let mut command = device.command().unwrap();
                penalize.encode(
                    &mut command,
                    Rows {
                        view: &scores,
                        stride: vocabulary,
                    },
                    &stored,
                    rows,
                );
                command.commit().wait().unwrap();
                // SAFETY: the only command has ended.
                let found: Vec<f32> = unsafe { scores.read(0, values.len()) };
                let error = found
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(error < 1e-5, "{listed} listed: {error:e}");
                (0..30).for_each(|at| stored.history.add(listed + at, at * 7 % 90));
            }
        }
    }
}
