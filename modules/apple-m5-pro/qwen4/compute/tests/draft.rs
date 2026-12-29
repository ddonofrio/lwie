//! The reader of the draft, the rounding of its weights and the size of its memory.

#[path = "fixtures/draft/mod.rs"]
mod fixture;

use fixture::draft;
use lwie_qwen4_metal::draft::links::Links;
use lwie_qwen4_metal::draft::list::{List, Span, LISTED, NOBODY};
use lwie_qwen4_metal::draft::pack::{
    pack_tile, packed_bytes, round_bf16, widen, Rounded, GROUP, GROUP_BYTES, TILE,
};
use lwie_qwen4_metal::draft::{Folder, Sizes, Vocabulary, Window};
use serde_json::{json, Value};
use std::fs;

fn open(contents: &fixture::Contents) -> Result<Folder, String> {
    Folder::open(&fixture::Folder::new(contents).0).map_err(|error| error.to_string())
}

#[test]
fn a_draft_of_any_depth_opens() {
    for layers in [2, 5] {
        let found = open(&draft(layers)).unwrap();
        assert_eq!(
            (found.layers, found.mask, found.causal),
            (layers, 248_070, true)
        );
        assert_eq!(found.targets, [19, 23, 27, 31, 35]);
        assert_eq!((found.theta, found.epsilon), (1e7, 1e-6));
    }
}

#[test]
fn other_formulas_and_sizes_are_refused_by_name() {
    let own = "dflash_config";
    for (table, key, value) in [
        (own, "final_logit_softcapping", json!(30.0)),
        (own, "projector_type", json!("mlp")),
        (own, "attention_value_scale", json!(2)),
        (own, "output_multiplier", json!(0.5)),
        (own, "target_hidden_reduction", json!("stream_mean")),
        (own, "conv_group_size", json!(32)),
        (own, "selector_top_k", json!(8)),
        (own, "mask_token_id", json!(248_320)),
        (own, "target_layer_ids", json!([])),
        ("", "attention_bias", json!(true)),
        (
            "",
            "layer_types",
            json!(["sliding_attention", "full_attention"]),
        ),
        ("", "layer_types", json!([])),
        ("", "hidden_size", json!(4096)),
        ("", "sliding_window", json!(1024)),
        ("", "num_hidden_layers", json!(9)),
        ("", "is_causal", Value::Null),
        ("", "rms_norm_eps", json!(-1)),
    ] {
        let mut contents = draft(2);
        let config = &mut contents.config;
        (if table.is_empty() {
            config
        } else {
            &mut config[table]
        })[key] = value;
        let error = open(&contents).unwrap_err();
        assert!(
            error.contains(if key == "target_layer_ids" {
                "target blocks"
            } else if key == "num_hidden_layers" {
                "layers"
            } else {
                key
            }),
            "{error}"
        );
    }
    // The neutral values that a configuration may write out.
    let mut contents = draft(2);
    contents.config[own]["output_multiplier"] = json!(1);
    contents.config[own]["target_hidden_reduction"] = json!("next_layer_mix");
    open(&contents).unwrap();
}

#[test]
fn a_wrong_file_is_refused() {
    let mut missing = draft(2);
    missing.tensors.remove(0);
    let mut turned = draft(2);
    turned.tensors[0].1.reverse();
    let mut wide = draft(2);
    wide.tensors[1].2 = "F32";
    let mut short = draft(2);
    short.cut = 1;
    for (contents, needle) in [
        (missing, "fc.weight is missing"),
        (
            turned,
            "fc.weight is [10240, 2048] and this module runs [2048, 10240]",
        ),
        (wide, "hidden_norm.weight is \"F32\", expected BF16"),
        (short, "does not fit its file"),
    ] {
        let error = open(&contents).unwrap_err();
        assert!(error.contains(needle), "{error}");
    }

    let folder = fixture::Folder::new(&draft(2));
    fs::copy(
        folder.0.join("model.safetensors"),
        folder.0.join("other.safetensors"),
    )
    .unwrap();
    assert!(Folder::open(&folder.0)
        .unwrap_err()
        .to_string()
        .contains("is in two files"));
    fs::remove_file(folder.0.join("other.safetensors")).unwrap();
    fs::write(folder.0.join("mask_embedding.safetensors"), "").unwrap();
    assert!(Folder::open(&folder.0)
        .unwrap_err()
        .to_string()
        .contains("mask row"));
    fs::remove_file(folder.0.join("config.json")).unwrap();
    let error = Folder::open(&folder.0).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
    assert!(error.to_string().contains(folder.0.to_str().unwrap()));
}

#[test]
fn a_tensor_is_read_from_its_place() {
    let names = ["norm.weight", "layers.1.self_attn.k_norm.weight"];
    let place = |name: &str| names.iter().position(|own| *own == name);
    let folder = fixture::Folder::filled(&draft(2), |name, shape| {
        place(name).map(|at| (0..shape[0] as u16).map(|i| i + 7 * at as u16).collect())
    });
    let folder = Folder::open(&folder.0).unwrap();
    for name in names {
        let bytes = folder.bytes(name).unwrap();
        let first = 7 * place(name).unwrap() as u16;
        assert_eq!(
            bytes[..4],
            [first.to_le_bytes(), (first + 1).to_le_bytes()].concat()
        );
    }
    assert!(folder.fill("norm.weight", &mut [0; 4098]).is_err());
    assert!(folder.bytes("other").is_err());
}

fn values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&value| f32::from_le_bytes(value))
        .collect()
}

/// What MLX's own quantizer gives, from `benchmarks/tests/fixtures/dflash/generate.py`.
#[test]
fn weights_round_as_mlx_does() {
    let weights = values(include_bytes!("fixtures/draft/weight.f32"));
    let expected = values(include_bytes!("fixtures/draft/rounded.f32"));
    for (weights, expected) in weights
        .as_chunks::<GROUP>()
        .0
        .iter()
        .zip(expected.as_chunks::<GROUP>().0)
    {
        let rounded = Rounded::new(weights);
        assert_eq!(
            std::array::from_fn::<_, GROUP, _>(|i| rounded.value(i)),
            *expected
        );
    }
}

#[test]
fn a_bf16_is_the_nearest_with_ties_to_even() {
    for (value, expected) in [
        (1.0, 0x3F80),
        (1.0 + 1.0 / 256.0, 0x3F80),
        (1.0 + 3.0 / 256.0, 0x3F82),
        (-0.1, 0xBDCD),
        (0.0, 0),
    ] {
        assert_eq!(round_bf16(value), expected, "{value}");
    }
    assert_eq!(widen(0xBF80), -1.0);
}

#[test]
fn a_tile_keeps_every_code_in_its_place() {
    let inputs = 2 * GROUP;
    let weight = |output: usize, input: usize| {
        round_bf16(((output * 131 + input * 17) % 101) as f32 / 50.0 - 0.9)
    };
    let rows: [Vec<u8>; TILE] = std::array::from_fn(|output| {
        (0..inputs)
            .flat_map(|input| weight(output, input).to_le_bytes())
            .collect()
    });
    let mut packed = vec![0; packed_bytes(TILE, inputs)];
    pack_tile(
        &std::array::from_fn(|output| rows[output].as_slice()),
        inputs,
        &mut packed,
    );
    for output in 0..TILE {
        for group in 0..2 {
            let rounded = Rounded::new(&std::array::from_fn(|i| {
                widen(weight(output, group * GROUP + i))
            }));
            let stored = &packed[group * GROUP_BYTES..][..GROUP_BYTES];
            for (i, code) in rounded.codes.iter().enumerate() {
                assert_eq!(
                    stored[output * GROUP / 2 + i / 2] >> (i % 2 * 4) & 15,
                    *code
                );
            }
            let scales = &stored[TILE * GROUP / 2 + output * 4..][..4];
            assert_eq!(
                scales,
                [rounded.factor.to_le_bytes(), rounded.offset.to_le_bytes()].concat()
            );
        }
    }
}

#[test]
fn guesses_stay_in_the_vocabulary_of_the_last_tokens() {
    let (low, chinese, special, other) = (5, 100_000, 248_045, 200_000);
    let after = |first: u32, count: usize| [vec![first], vec![low; count]].concat();
    assert_eq!(
        Vocabulary::of(&[low, low, low, special]),
        Vocabulary::Narrow
    );
    assert_eq!(Vocabulary::of(&after(chinese, 63)), Vocabulary::Middle);
    assert_eq!(Vocabulary::of(&after(chinese, 64)), Vocabulary::Narrow);
    assert_eq!(Vocabulary::of(&after(other, 1)), Vocabulary::Whole);
    assert_eq!(Vocabulary::of(&[]), Vocabulary::Narrow);
    let all = [
        Vocabulary::Listed,
        Vocabulary::Narrow,
        Vocabulary::Middle,
        Vocabulary::Whole,
    ];
    assert_eq!(
        all.map(Vocabulary::rows),
        [33_088, 96_064, 148_608, 248_320]
    );
}

/// The listed tokens, which have to agree with the rows.
fn listed(list: &List) -> Vec<u32> {
    let mut ids: Vec<_> = list
        .ids()
        .iter()
        .copied()
        .filter(|&id| id != NOBODY)
        .collect();
    assert!(ids.iter().all(|&id| list.contains(id)));
    ids.sort_unstable();
    assert!(
        ids.windows(2).all(|pair| pair[0] < pair[1]),
        "a token has two rows"
    );
    ids
}

#[test]
fn a_list_holds_what_the_range_lacks_once() {
    let mut list = List::default();
    list.start(&[5, 32_767, 32_768, 40_000, 40_000, 248_000, 248_319]);
    assert_eq!(listed(&list), [32_768, 40_000]);
    assert_eq!(list.changes(), [0, 1]);
    list.offer([40_000, 50_000, 7]);
    assert_eq!(
        (listed(&list), list.changes()),
        (vec![32_768, 40_000, 50_000], vec![2])
    );
    // Another text leaves nothing behind.
    list.start(&[60_000]);
    assert_eq!((listed(&list), list.changes()), (vec![60_000], vec![0]));
    assert!(!list.contains(40_000) && !list.contains(5));
}

#[test]
fn a_full_list_drops_the_tokens_seen_longest_ago() {
    let first = 40_000;
    let mut list = List::default();
    list.start(&[]);
    for token in first..first + LISTED as u32 {
        list.offer([token]);
    }
    list.changes();
    // The oldest one comes again, so it stays.
    list.offer([first]);
    list.offer([200_000]);
    let ids = listed(&list);
    assert_eq!(ids.len(), LISTED - 63);
    assert!(list.contains(first) && list.contains(200_000));
    assert!((first + 1..first + 65).all(|token| !list.contains(token)));
    // Every row that changed says so, and the others keep their token.
    for token in 100_000..100_300 {
        list.offer([token]);
    }
    let changed = list.changes();
    assert_eq!(changed.len(), 301);
    assert!(list
        .ids()
        .iter()
        .enumerate()
        .all(|(row, &id)| { changed.contains(&(row as u16)) == (id >= 100_000) || id == NOBODY }));
    assert!(listed(&list).len() <= LISTED);
}

#[test]
fn the_range_grows_when_the_list_misses_tokens() {
    let mut list = List::default();
    list.start(&[1, 2, 3]);
    assert_eq!(list.range(), Vocabulary::Listed);
    list.follow(&[50_000]);
    assert_eq!(list.range(), Vocabulary::Listed);
    // A token that is listed by now is no miss.
    list.follow(&[50_000, 50_000]);
    assert_eq!(list.range(), Vocabulary::Listed);
    list.follow(&[60_000]);
    assert_eq!(list.range(), Vocabulary::Narrow);
    list.follow(&[100_000]);
    assert_eq!(list.range(), Vocabulary::Narrow);
    list.follow(&[200_000]);
    assert_eq!(list.range(), Vocabulary::Whole);
    list.follow(&[70_000]);
    // The misses leave the last 32 tokens one after another.
    let after: Vec<_> = (0..31)
        .map(|_| {
            list.follow(&[9]);
            list.range()
        })
        .collect();
    assert!(after[..29].iter().all(|&range| range == Vocabulary::Whole));
    assert_eq!(after[29..], [Vocabulary::Narrow, Vocabulary::Listed]);
}

#[test]
fn a_span_has_room_for_one_more_cycle() {
    let mut list = List::default();
    list.start(&[]);
    let span = list.span();
    assert_eq!(
        span,
        Span {
            range: Vocabulary::Listed,
            tiles: 16
        }
    );
    list.offer(40_000..40_328);
    assert!(listed(&list).len() <= span.tiles * 32);
    list.offer(50_000..50_300);
    assert!(listed(&list).len() > span.tiles * 32 && listed(&list).len() <= list.span().tiles * 32);
    list.offer(50_000..56_000);
    assert_eq!(list.span().tiles * 32, LISTED);
}

#[test]
fn a_text_that_was_cut_back_starts_the_list_again() {
    let mut list = List::default();
    list.go_on(&[50_000, 60_000], None);
    list.go_on(&[50_000, 60_000, 70_000], Some(2));
    list.offer([80_000]);
    assert!([50_000, 60_000, 70_000, 80_000]
        .iter()
        .all(|&token| list.contains(token)));
    // The same text again changes nothing.
    list.go_on(&[50_000, 60_000, 70_000], Some(3));
    assert!(list.contains(80_000));
    list.go_on(&[50_000, 90_000], Some(3));
    let mut anew = List::default();
    anew.go_on(&[50_000, 90_000], None);
    assert_eq!((list.ids(), list.span()), (anew.ids(), anew.span()));
    assert!(!list.contains(60_000) && !list.contains(80_000));
    // No token at all is a start too, and what is offered after it stays.
    list.go_on(&[], None);
    list.offer([80_000]);
    list.go_on(&[], Some(0));
    assert_eq!(listed(&list).len(), 1);
}

#[test]
fn the_memory_of_a_draft_is_known_from_its_folder() {
    let folder = open(&draft(5)).unwrap();
    let (wide, narrow) = (
        Sizes::new(&folder, Window::Fp32),
        Sizes::new(&folder, Window::Int8),
    );
    assert_eq!(wide.books, 254_279_680);
    assert_eq!(Sizes::new(&folder, Window::Bf16).cache, wide.cache / 2);
    // A scale of four bytes for each 128 values.
    assert_eq!(narrow.cache, wide.cache / 4 / 32 * 33);
    assert_eq!(wide.cache, 20_971_520);
    // 4.5 bits for each weight of the matrices.
    let weights =
        2048 * 10_240 + 256 * 2048 + 5 * (2048 * (2 * 512 + 2560 + 2048) + 3 * 2048 * 6144);
    assert_eq!(wide.matrices, weights / 16 * 9);
    assert_eq!(wide.listed, 4096 * 1680);
    assert_eq!(wide.total(), 439_400_192 + 4096 * 1680 + 2 * 16_384);
    assert_eq!(
        Sizes::planned(&folder).total(),
        wide.total() - wide.cache / 2
    );
}

#[test]
fn links_are_those_of_the_two_tables() {
    use lwie_qwen4_metal::draft::{CANDIDATES, LEVELS};
    const RANK: usize = 256;
    let folder = open(&draft(2)).unwrap();
    let book = |name: &str| -> Vec<f32> {
        let bytes = folder.bytes(&format!("candidate_selector.{name}")).unwrap();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&value| widen(u16::from_le_bytes(value)))
            .collect()
    };
    let (before, after) = (book("predecessor_codebook"), book("successor_codebook"));
    // Tokens of all the vocabulary, so most rows come from the file.
    let id = |level: usize, place: usize| ((level * CANDIDATES + place) * 104_729 % 248_320) as u32;
    let ids: [[u32; CANDIDATES]; LEVELS] =
        std::array::from_fn(|level| std::array::from_fn(|place| id(level, place)));
    let scores: [[f32; CANDIDATES]; LEVELS] =
        std::array::from_fn(|level| std::array::from_fn(|place| (level + place) as f32));
    let keys: [[f32; RANK]; LEVELS] = std::array::from_fn(|level| {
        std::array::from_fn(|at| (level * 7 + at) as f32 / 256.0 - 0.5)
    });
    let mut links = Links::open(&folder).unwrap();
    for anchor in [3, 248_319] {
        let table = links.table(anchor, &ids, &scores, &keys).unwrap();
        for level in 0..LEVELS {
            for place in 0..if level == 0 { 1 } else { CANDIDATES } {
                let token = if level == 0 {
                    anchor
                } else {
                    ids[level - 1][place]
                } as usize;
                for candidate in 0..CANDIDATES {
                    let next = ids[level][candidate] as usize;
                    let edge: f32 = (0..RANK)
                        .map(|at| {
                            before[token * RANK + at] * keys[level][at] * after[next * RANK + at]
                        })
                        .sum();
                    let found = table[(level * CANDIDATES + place) * CANDIDATES + candidate];
                    let expected = scores[level][candidate] + edge;
                    assert!(
                        (found - expected).abs() <= 1e-4 * (1.0 + expected.abs()),
                        "{found} and {expected}"
                    );
                }
            }
        }
    }
}
