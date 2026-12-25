//! The selection of the best tokens and the sampler.

use lwie_qwen4_metal::output::sampler::{draw, Settings, Share, Uniforms};
use lwie_qwen4_metal::output::{best_of, MOST_KEPT, Candidate};

/// Scores with ties, zeros of both signs, infinities and NaNs.
fn scores(count: usize, seed: u64) -> Vec<f32> {
    let uniforms = Uniforms::new(seed);
    (0..count as u32).map(|id| {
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
    }).collect()
}

/// Sorts every token, which `best_of` does not.
fn sorted(scores: &[f32], admitted: Option<&[u32]>, keep: usize) -> Vec<(u32, f32)> {
    let mut all: Vec<_> = scores.iter().enumerate()
        .filter(|(id, score)| !score.is_nan() && admitted.is_none_or(|words| words[id / 32] & 1 << (id % 32) != 0))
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
    let words: Vec<u32> = (0..3000_u32.div_ceil(32)).map(|word| word.wrapping_mul(0x9e37_79b9)).collect();
    for keep in [0, 1, 20, 64, 500, 5000] {
        for admitted in [None, Some(&words[..]), Some(&[0; 94][..])] {
            assert_eq!(pairs(&best_of(&scores, admitted, keep)), sorted(&scores, admitted, keep), "{keep}");
        }
    }
}

#[test]
fn the_odds_equal_those_of_the_fidelity_tool() {
    let lines: Vec<_> = include_str!("fixtures/output/odds.txt").lines().collect();
    assert_eq!(lines.len(), 12);
    for [scores, odds] in lines.as_chunks::<2>().0 {
        let scores: Vec<f32> = scores.split(' ').map(|score| score.parse().unwrap()).collect();
        let expected: Vec<(u32, f64)> = odds.split(' ').map(|share| {
            let (id, odds) = share.split_once(':').unwrap();
            (id.parse().unwrap(), odds.parse().unwrap())
        }).collect();
        let settings = Settings::LAUNCH;
        let found = settings.odds(&best_of(&scores, None, settings.kept().unwrap())).unwrap();
        assert_eq!(found.len(), expected.len());
        for (found, (id, odds)) in found.iter().zip(expected) {
            assert_eq!(found.id, id);
            assert!((found.odds - odds).abs() < 1e-14, "{found:?} {odds}");
        }
    }
}

fn candidates(weights: &[u32]) -> Vec<Candidate> {
    weights.iter().zip(0..).map(|(&weight, id)| Candidate { id, score: (weight as f32).ln() }).collect()
}

/// Every descending list of up to five weights from 1 to 4.
fn small_cases() -> Vec<Vec<u32>> {
    let (mut all, mut last) = (Vec::new(), vec![Vec::new()]);
    for _ in 0..5 {
        last = last.iter().flat_map(|list: &Vec<u32>| {
            (1..=*list.last().unwrap_or(&4)).map(move |weight| [&list[..], &[weight]].concat())
        }).collect();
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
                let fewest = (1..=kept.len()).find(|&count| kept[..count].iter().sum::<u32>() > half).unwrap();
                let settings = Settings { temperature: 1.0, top_k, top_p, min_p: 0.0 };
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
        assert_eq!(Settings { temperature: 1.0, top_k: 0, top_p, min_p: 0.0 }.odds(&equal).unwrap().len(), count);
    }
}

#[test]
fn temperature_and_min_p_shape_the_odds() {
    let best = candidates(&[4, 2, 1]);
    let all = Settings { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0 };
    let odds = |settings: Settings| settings.odds(&best).unwrap().iter().map(|share| share.odds).collect::<Vec<_>>();
    let near = |found: Vec<f64>, expected: &[f64]| {
        assert_eq!(found.len(), expected.len(), "{found:?}");
        assert!(found.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6), "{found:?}");
    };
    // Half the temperature squares the weights.
    near(odds(Settings { temperature: 0.5, ..all }), &[16.0 / 21.0, 4.0 / 21.0, 1.0 / 21.0]);
    near(odds(Settings { min_p: 0.4, ..all }), &[2.0 / 3.0, 1.0 / 3.0]);
    // The cut of top_p reads what min_p leaves.
    near(odds(Settings { min_p: 0.4, top_p: 0.6, ..all }), &[1.0]);
    near(odds(Settings { temperature: 0.0, ..all }), &[1.0]);
    near(odds(Settings { temperature: 1e-300, ..all }), &[1.0]);
}

#[test]
fn a_row_without_a_finite_best_score_is_an_error() {
    for best in [vec![], vec![Candidate { id: 0, score: f32::NEG_INFINITY }], vec![Candidate { id: 0, score: f32::INFINITY }]] {
        assert!(Settings::LAUNCH.odds(&best).is_err());
    }
}

#[test]
fn a_request_reads_the_whole_vocabulary_when_the_device_selected_too_few() {
    let row = scores(500, 11);
    let selected = best_of(&row, None, 20);
    let with = |temperature, top_k| Settings { temperature, top_k, top_p: 1.0, min_p: 0.0 };
    for settings in [with(1.0, 20), with(1.0, 3), with(0.0, 0)] {
        let found = settings.odds_among(&selected, || panic!("the selection is enough")).unwrap();
        assert_eq!(found, settings.odds(&selected).unwrap());
    }
    for (top_k, most) in [(21, 21), (128, 128), (0, 500)] {
        let settings = with(1.0, top_k);
        let found = settings.odds_among(&selected, || row.clone()).unwrap();
        assert!(found.len() > 20 && found.len() <= most, "{} shares", found.len());
        assert_eq!(found, settings.odds(&best_of(&row, None, 500)).unwrap());
    }
}

#[test]
fn settings_choose_the_path_and_refuse_bad_values() {
    let launch = Settings::LAUNCH;
    launch.validate().unwrap();
    assert_eq!(launch.kept(), Some(20));
    assert_eq!(Settings { temperature: 0.0, ..launch }.kept(), Some(1));
    assert_eq!(Settings { top_k: MOST_KEPT, ..launch }.kept(), Some(MOST_KEPT));
    for top_k in [0, MOST_KEPT + 1] {
        assert_eq!(Settings { top_k, ..launch }.kept(), None);
    }
    for wrong in [
        Settings { temperature: -1.0, ..launch }, Settings { temperature: f64::NAN, ..launch },
        Settings { top_p: 1.1, ..launch }, Settings { min_p: f64::NAN, ..launch },
    ] {
        assert!(wrong.validate().is_err());
    }
}

#[test]
fn draws_follow_the_odds_and_repeat_with_the_seed() {
    let shares = [Share { id: 7, odds: 0.5 }, Share { id: 3, odds: 0.25 }, Share { id: 9, odds: 0.25 }];
    for (uniform, id) in [(0.0, 7), (0.4999, 7), (0.5, 3), (0.7499, 3), (0.75, 9), (1.0 - f64::EPSILON / 2.0, 9)] {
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
    assert!(counts[7].abs_diff(20_000) < 500 && counts[3].abs_diff(10_000) < 433, "{counts:?}");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod device {
    use super::{pairs, scores, sorted};
    use lwie_qwen4_metal::decode::Format;
    use lwie_qwen4_metal::dense_product::{arrange::arrange, DenseProducts, Rows, Shape};
    use lwie_qwen4_metal::metal::Device;
    use lwie_qwen4_metal::output::{best_of, Head, Selection, MOST_KEPT};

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
            values[stride..][..vocabulary].iter_mut().zip(0..).for_each(|(value, id)| *value = id as f32);
            let blocks = vocabulary.div_ceil(32);
            let mut words: Vec<u32> = (0..(rows * blocks) as u32).map(|word| word.wrapping_mul(0x9e37_79b9)).collect();
            // The last row admits three tokens.
            words[(rows - 1) * blocks..].fill(0);
            words[(rows - 1) * blocks] = 0b10110;
            let (stored, mask) = (device.buffer_of(&values).unwrap().whole(), device.buffer_of(&words).unwrap().whole());
            for admitted in [None, Some(&mask)] {
                let expected: Vec<_> = (0..rows).map(|row| {
                    let own = admitted.map(|_| &words[row * blocks..][..blocks]);
                    sorted(&values[row * stride..][..vocabulary], own, MOST_KEPT)
                }).collect();
                for keep in [1, 2, 20, 32, 33, 64, 65, 96, 100, MOST_KEPT] {
                    let best = device.buffer(Selection::bytes(keep, rows)).unwrap().whole();
                    let mut command = device.command().unwrap();
                    selection.encode(&mut command, Rows { view: &stored, stride }, admitted, keep, &best, rows);
                    command.commit().wait().unwrap();
                    for (row, expected) in expected.iter().enumerate() {
                        // SAFETY: the only command that writes them has ended.
                        let found = unsafe { Selection::read(&best, keep, row) };
                        assert_eq!(pairs(&found), expected[..keep.min(expected.len())], "{vocabulary} tokens, keep {keep}, row {row}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_head_selects_from_its_own_scores() {
        let device = Device::open().unwrap();
        let shape = Shape { format: Format::Q6_K, inputs: 256, outputs: 4096 };
        let mut matrix: Vec<u8> = (0..shape.bytes() as u32).map(|at| (at.wrapping_mul(0x9e37_79b9) >> 24) as u8).collect();
        // Every scale is 2^-10.
        matrix.as_chunks_mut::<210>().0.iter_mut().for_each(|block| block[208..].copy_from_slice(&0x1400_u16.to_le_bytes()));
        let mut weights = vec![0.0; shape.inputs * shape.outputs];
        shape.format.decode(&matrix, &mut weights).unwrap();
        arrange(shape.format, shape.inputs, &mut matrix, 2).unwrap();
        let (rows, keep) = (2, 20);
        let hidden: Vec<f32> = scores(rows * shape.inputs, 9).iter().map(|value| if value.is_finite() { *value } else { 1.0 }).collect();
        let products = DenseProducts::new(&device, &[(shape, false)]).unwrap();
        let head = Head::new(&device, shape, rows).unwrap();
        let [matrix, input] = [device.buffer_of(&matrix).unwrap().whole(), device.buffer_of(&hidden).unwrap().whole()];
        let best = device.buffer(Selection::bytes(keep, rows)).unwrap().whole();
        let mut command = device.command().unwrap();
        head.encode(&mut command, &products, &matrix, Rows { view: &input, stride: shape.inputs }, None, keep, &best, rows);
        command.commit().wait().unwrap();
        for (row, hidden) in hidden.chunks_exact(shape.inputs).enumerate() {
            // SAFETY: the only command has ended.
            let (found, scores) = unsafe { (Selection::read(&best, keep, row), head.scores(row)) };
            assert_eq!(found, best_of(&scores, None, keep));
            let scalar = |id: u32| -> f64 {
                weights[id as usize * shape.inputs..].iter().zip(hidden).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
            };
            assert!(found.iter().all(|one| (scalar(one.id) - f64::from(one.score)).abs() < 1e-3));
        }
    }
}
