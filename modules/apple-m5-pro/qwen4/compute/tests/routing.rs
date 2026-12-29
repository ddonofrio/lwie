#[path = "fixtures/routing/mod.rs"]
mod fixture;

use fixture::{synthetic, Draws};
use lwie_qwen4_metal::routing::store::{run, Ahead, Load, Policy, Replay, Use, PARTS};
use lwie_qwen4_metal::routing::{
    covered, covering, distinct, ranked, read, recalled, repeated, uses,
};
use lwie_qwen4_metal::routing::{Predictions, Session, BLOCKS, EXPERTS, KEYS, PREDICTED, USED};
use std::fs;

/// A session whose experts come from `chosen(token, block)`, the first of 8 that follow one another.
fn session(tokens: usize, prompt: usize, chosen: impl Fn(usize, usize) -> usize) -> Session {
    let mut experts = Vec::new();
    for token in 0..tokens {
        for block in 0..BLOCKS {
            experts.extend((0..USED).map(|at| ((chosen(token, block) + at) % EXPERTS) as u16));
        }
    }
    Session {
        name: "text".into(),
        prompt,
        tokens: (0..tokens as u32).collect(),
        experts,
        predictions: None,
    }
}

#[test]
fn adaptive_replacement_reads_what_splash_reads() {
    let sessions = synthetic();
    let mut lines = 0;
    for line in include_str!("fixtures/routing/adaptive.tsv").lines() {
        let numbers: Vec<u64> = line
            .split('\t')
            .map(|number| number.parse().unwrap())
            .collect();
        let (slots, rows) = (numbers[0] as usize, numbers[1] as usize);
        let replay = Replay::new(&sessions, 0, rows, 100);
        let outcome = run(&replay, &sessions, &Policy::Adaptive, slots);
        assert_eq!(
            outcome.other_reads, numbers[2],
            "{slots} slots, {rows} rows"
        );
        let misses: Vec<_> = outcome.parts.iter().map(|part| part.1).collect();
        assert_eq!(misses, numbers[3..], "{slots} slots, {rows} rows");
        assert_eq!((outcome.tokens, outcome.misses), (960, misses.iter().sum()));
        lines += 1;
    }
    assert_eq!(lines, 6);
}

/// The fewest counted misses, by trying every choice of what to keep.
fn fewest(loads: &[(u32, bool)], slots: u32) -> u64 {
    let mut states = std::collections::HashMap::from([(0u32, 0u64)]);
    for &(needed, counted) in loads {
        let mut after = std::collections::HashMap::new();
        for (held, misses) in states {
            let misses = misses
                + if counted {
                    u64::from((needed & !held).count_ones())
                } else {
                    0
                };
            let others = held & !needed;
            // Every subset of the other experts that still fits.
            let mut kept = others;
            loop {
                if (kept | needed).count_ones() <= slots {
                    after
                        .entry(kept | needed)
                        .and_modify(|best: &mut u64| *best = misses.min(*best))
                        .or_insert(misses);
                }
                if kept == 0 {
                    break;
                }
                kept = (kept - 1) & others;
            }
        }
        states = after;
    }
    states.into_values().min().unwrap()
}

#[test]
fn no_choice_of_experts_misses_less_than_the_optimum() {
    let mut draws = Draws(7);
    let mut better = 0;
    for _ in 0..400 {
        let (keys, slots, count) = (4 + draws.below(4), 2 + draws.below(3), 4 + draws.below(20));
        let mut replay = Replay {
            uses: Vec::new(),
            loads: Vec::new(),
        };
        let mut loads = Vec::new();
        for token in 0..count {
            let mut needed = 0;
            for _ in 0..1 + draws.below(slots) {
                needed |= 1 << draws.below(keys);
            }
            let counted = draws.below(3) > 0;
            loads.push((needed, counted));
            let start = replay.uses.len();
            replay.uses.extend(
                (0..keys as u32)
                    .filter(|key| needed >> key & 1 == 1)
                    .map(|key| Use { key, rows: 1 }),
            );
            replay.loads.push(Load {
                uses: start..replay.uses.len(),
                session: 0,
                token,
                rows: 1,
                block: 0,
                counted,
                clock: token,
            });
        }
        let sessions = [session(count, 0, |_, _| 0)];
        let least = fewest(&loads, slots as u32);
        assert_eq!(
            run(&replay, &sessions, &Policy::Optimum, slots).misses,
            least,
            "{slots} slots, {loads:?}"
        );
        for policy in [
            Policy::Adaptive,
            Policy::Recent,
            Policy::Frequent(4.0),
            Policy::Switching(4.0),
        ] {
            let misses = run(&replay, &sessions, &policy, slots).misses;
            assert!(
                misses >= least,
                "{policy:?} misses {misses}, fewer than {least}"
            );
            better += misses - least;
        }
    }
    assert!(better > 0, "the cases must tell the policies apart");
}

/// Replays single experts, one for each load, and returns the misses.
fn misses(policy: &Policy, slots: usize, keys: &[u32]) -> u64 {
    let replay = Replay {
        uses: keys.iter().map(|&key| Use { key, rows: 1 }).collect(),
        loads: (0..keys.len())
            .map(|at| Load {
                uses: at..at + 1,
                session: 0,
                token: at,
                rows: 1,
                block: 0,
                counted: true,
                clock: at,
            })
            .collect(),
    };
    run(&replay, &[session(keys.len(), 0, |_, _| 0)], policy, slots).misses
}

#[test]
fn each_policy_evicts_by_its_own_rule() {
    // Expert 1 is used often, then 2 and 3 pass by.
    let keys = [1, 1, 1, 2, 3, 1];
    assert_eq!(misses(&Policy::Recent, 2, &keys), 4);
    assert_eq!(misses(&Policy::Frequent(1000.0), 2, &keys), 3);
    // With a short half-life the three old uses weigh less than one new use.
    assert_eq!(misses(&Policy::Frequent(0.5), 2, &keys), 4);
    assert_eq!(misses(&Policy::Optimum, 2, &keys), 3);
    // Only the first experts of the fixed set have a slot, and the rest are read each time.
    assert_eq!(misses(&Policy::Fixed(vec![1, 2, 3]), 2, &keys), 1);
    assert_eq!(misses(&Policy::Fixed(vec![2, 3, 1]), 2, &keys), 4);
}

#[test]
fn switching_follows_the_side_that_missed_less() {
    // Both sides miss 1, 2 and 3 alike, so recency decides and expert 1 leaves. Counting uses keeps it, and
    // from its return on the store follows that side: experts 4 and 5 push each other out and 1 stays.
    let keys = [1, 1, 1, 2, 3, 1, 4, 5, 1];
    assert_eq!(misses(&Policy::Recent, 2, &keys), 7);
    assert_eq!(misses(&Policy::Frequent(1000.0), 2, &keys), 5);
    assert_eq!(misses(&Policy::Switching(1000.0), 2, &keys), 6);
    // Recency hits expert 3 once, and counting uses missed it: the store is back at recency and drops 1.
    let keys = [1, 1, 1, 2, 3, 2, 3, 2, 3, 4, 1];
    assert_eq!(misses(&Policy::Recent, 2, &keys), 5);
    assert_eq!(misses(&Policy::Switching(1000.0), 2, &keys), 5);
}

#[test]
fn a_replay_splits_prompts_and_replies_into_passes() {
    // Two tokens in a row share four experts of each block.
    let sessions = [
        session(4, 0, |_, _| 0),
        session(110, 100, |token, _| token * 4),
    ];
    let replay = Replay::new(&sessions, 1, 4, 98);
    let passes: Vec<_> = replay
        .loads
        .iter()
        .step_by(BLOCKS)
        .map(|load| {
            (
                load.session,
                load.token,
                load.rows,
                load.counted,
                load.scan(),
                load.clock,
            )
        })
        .collect();
    assert_eq!(
        passes,
        [
            (0, 0, 4, false, false, 0),
            (1, 0, 98, false, true, 4),
            (1, 98, 2, false, false, 102),
            (1, 100, 4, true, false, 104),
            (1, 104, 4, true, false, 108),
            (1, 108, 2, true, false, 112),
        ]
    );
    // Tokens 98 and 99 of block 3 start at expert 392 - 256 = 136 and at 140.
    let load = &replay.loads[2 * BLOCKS + 3];
    let experts: Vec<_> = replay.uses[load.uses.clone()]
        .iter()
        .map(|one| (one.key as usize - 3 * EXPERTS, one.rows))
        .collect();
    let expected: Vec<_> = (136..148)
        .map(|expert| (expert, if (140..144).contains(&expert) { 2 } else { 1 }))
        .collect();
    assert_eq!(experts, expected);
    assert_eq!(replay.widest(), EXPERTS);
}

#[test]
fn a_store_that_holds_every_expert_reads_each_one_once() {
    let sessions = synthetic();
    let replay = Replay::new(&sessions, 1, 2, 2048);
    let mut before = uses(&sessions[0], 0..440);
    let mut first = 0;
    for session in &sessions[1..] {
        for range in [0..session.prompt, session.generated()] {
            let counted = range.start > 0;
            let counts = uses(session, range);
            first += (0..KEYS)
                .filter(|&key| counted && before[key] == 0 && counts[key] > 0)
                .count() as u64;
            before
                .iter_mut()
                .zip(counts)
                .for_each(|(all, one)| *all += one);
        }
    }
    for policy in [
        Policy::Adaptive,
        Policy::Recent,
        Policy::Frequent(64.0),
        Policy::Switching(64.0),
        Policy::Optimum,
    ] {
        let outcome = run(&replay, &sessions, &policy, KEYS);
        assert_eq!(outcome.misses, first, "{policy:?}");
        assert!(
            outcome.parts[..PARTS].iter().all(|part| *part == (0, 0)),
            "the earlier session is not counted"
        );
        assert_eq!(outcome.tokens, 640);
    }
}

#[test]
fn concentration_counts_the_fewest_experts() {
    let counts = [0, 5, 90, 4, 1];
    assert_eq!(ranked(&counts), [2, 1, 3, 4]);
    assert_eq!(covering(&counts, 900), [2]);
    assert_eq!(covering(&counts, 950), [2, 1]);
    assert_eq!(covering(&counts, 951), [2, 1, 3]);
    assert_eq!(covering(&counts, 1000), [2, 1, 3, 4]);
    assert_eq!(covered(&counts, &[2, 3]), 0.94);
}

#[test]
fn repeats_and_distinct_experts_follow_the_text() {
    // The experts of a block move by four each token and come back every third token.
    let sessions = [session(9, 3, |token, block| token % 3 * 4 + block)];
    // A token shares four with the one before, and none when the cycle starts again.
    assert_eq!(repeated(&sessions, 1), 16.0 / 48.0);
    assert_eq!(repeated(&sessions, 3), 1.0);
    let all = [&sessions[0]];
    assert_eq!(distinct([vec![(0, 3)], vec![(0, 5)]], &all), Some(8.0));
    assert_eq!(
        distinct([vec![(0, 3), (0, 4)], vec![(0, 5), (0, 6)]], &all),
        Some(14.0)
    );
    assert_eq!(distinct([], &all), None);
}

/// Predicts, for every block, the 16 experts from `first(token, block)` on, with falling scores.
fn predict(session: &mut Session, first: impl Fn(usize, usize) -> usize, step: f32) {
    let mut predictions = Predictions {
        experts: Vec::new(),
        scores: Vec::new(),
    };
    for token in 0..session.tokens.len() {
        for block in 0..BLOCKS - 1 {
            predictions
                .experts
                .extend((0..PREDICTED).map(|at| ((first(token, block) + at) % EXPERTS) as u16));
            predictions
                .scores
                .extend((0..PREDICTED).map(|at| -(at as f32) * step));
        }
    }
    session.predictions = Some(predictions);
}

#[test]
fn predictions_are_compared_with_the_next_block() {
    let mut sessions = [session(8, 0, |token, block| token * 8 + block)];
    assert_eq!(recalled(&sessions, 8), None);
    // Row b names block b + 1 exactly.
    predict(&mut sessions[0], |token, block| token * 8 + block + 1, 1.0);
    assert_eq!(recalled(&sessions, 8), Some(1.0));
    predict(
        &mut sessions[0],
        |token, block| token * 8 + block + EXPERTS - 5,
        1.0,
    );
    assert_eq!(recalled(&sessions, 8), Some(2.0 / 8.0));
    assert_eq!(recalled(&sessions, 12), Some(6.0 / 8.0));
    assert_eq!(recalled(&sessions, 16), Some(1.0));
}

#[test]
fn reading_ahead_takes_the_likeliest_absent_experts() {
    // Every token needs 8 experts that no token before it used, so each block but the first reads all of them.
    let mut sessions = [session(4, 0, |token, _| token * 8)];
    let replay = Replay::new(&sessions, 0, 1, 1);
    // The prediction starts 6 experts early: with 8 weights, only the last two are right.
    predict(&mut sessions[0], |token, _| token * 8 + EXPERTS - 6, 1.0);
    let ahead = |sessions: &[Session], replay: &Replay| {
        run(replay, sessions, &Policy::Recent, KEYS).ahead.unwrap()
    };
    // Token 0 predicts six experts that are never held. Tokens 1 to 3 predict six that the token before left.
    let blocks = BLOCKS as u64 - 1;
    // Block 0 has no prediction, so its 4 loads always wait.
    assert_eq!(
        ahead(&sessions, &replay),
        [
            Ahead {
                reads: 4 * blocks,
                right: 3 * blocks,
                waits: 4 * blocks + 4
            },
            Ahead {
                reads: 8 * blocks,
                right: 6 * blocks,
                waits: 4 * blocks + 4
            },
            Ahead {
                reads: 10 * blocks,
                right: 6 * blocks,
                waits: 4 * blocks + 4
            },
            Ahead {
                reads: 14 * blocks,
                right: 8 * blocks,
                waits: 4 * blocks + 4
            },
        ]
    );

    // Each score is one below the last, so the likeliest expert leads the ninth by 8. After token 0 the
    // two likeliest are held from the token before, and the first absent one leads by 6.
    let mut sure = |step| {
        predict(&mut sessions[0], |token, _| token * 8 + EXPERTS - 2, step);
        run(&replay, &sessions, &Policy::Recent, KEYS)
            .sure
            .unwrap()
            .map(|ahead| (ahead.reads, ahead.right))
    };
    assert_eq!(sure(1.0), [(4 * blocks, 3 * blocks); 5]);
    // Now the leads are 1 and 0.75.
    assert_eq!(
        sure(0.125),
        [
            (4 * blocks, 3 * blocks),
            (4 * blocks, 3 * blocks),
            (4 * blocks, 3 * blocks),
            (blocks, 0),
            (0, 0)
        ]
    );

    // Two rows predict experts 0 to 7 and 7 to 14 with equal weights. The sum puts expert 7, the only
    // one that the next blocks use, before the others.
    let mut sessions = [session(2, 0, |_, block| if block == 0 { 0 } else { 100 })];
    for row in sessions[0]
        .experts
        .as_chunks_mut::<USED>()
        .0
        .iter_mut()
        .filter(|row| row[0] == 100)
    {
        row[0] = 7;
    }
    predict(&mut sessions[0], |token, _| token * 7, 0.0);
    let replay = Replay::new(&sessions, 0, 2, 1);
    assert_eq!(
        ahead(&sessions, &replay)[0],
        Ahead {
            reads: blocks,
            right: blocks,
            waits: blocks + 1
        }
    );
}

#[test]
fn a_record_folder_is_read_and_checked() {
    let folder = std::env::temp_dir().join(format!("lwie-routing-{}", std::process::id()));
    let _ = fs::remove_dir_all(&folder);
    fs::create_dir(&folder).unwrap();
    let mut texts = [
        session(3, 0, |token, block| token + block),
        session(2, 0, |token, block| 90 + token + block),
    ];
    texts
        .iter_mut()
        .for_each(|text| predict(text, |token, block| token * 3 + block, 0.5));
    let bytes =
        |rows: &dyn Fn(&Session) -> Vec<u8>| texts.iter().flat_map(rows).collect::<Vec<u8>>();
    let write = |name: &str, bytes: &[u8]| fs::write(folder.join(name), bytes).unwrap();
    let error = || {
        read(&folder)
            .err()
            .expect("the folder must be refused")
            .to_string()
    };
    let ahead = |text: &Session| -> Vec<u8> {
        text.predictions
            .as_ref()
            .unwrap()
            .experts
            .iter()
            .flat_map(|expert| expert.to_le_bytes())
            .collect()
    };
    let scores = |text: &Session| -> Vec<u8> {
        text.predictions
            .as_ref()
            .unwrap()
            .scores
            .iter()
            .flat_map(|score| score.to_le_bytes())
            .collect()
    };

    write("sequences.txt", b"0 1 2\n0 1\n");
    assert!(error().contains("experts.u16"));
    let mut experts = bytes(&|text| {
        text.experts
            .iter()
            .flat_map(|expert| expert.to_le_bytes())
            .collect()
    });
    write("experts.u16", &experts);
    let sessions = read(&folder).unwrap();
    assert!(sessions[0].predictions.is_none());
    write("next-experts.u16", &bytes(&ahead));
    assert!(
        error().contains("next-scores.f32"),
        "both files of the predictions are needed"
    );
    write("next-scores.f32", &bytes(&scores));

    let sessions = read(&folder).unwrap();
    assert_eq!(sessions.len(), 2);
    for (session, text) in sessions.iter().zip(&texts) {
        assert_eq!(
            (&session.tokens, &session.experts),
            (&text.tokens, &text.experts)
        );
        let (read, written) = (
            session.predictions.as_ref().unwrap(),
            text.predictions.as_ref().unwrap(),
        );
        assert_eq!(
            (&read.experts, &read.scores),
            (&written.experts, &written.scores)
        );
    }
    assert!(sessions[1].name.ends_with("/1"));

    experts[2] = experts[0];
    write("experts.u16", &experts);
    assert!(error().contains("row 0 repeats"));
    write("experts.u16", &experts[1..]);
    assert!(error().contains("3199 bytes instead of 3200"));
    fs::remove_dir_all(&folder).unwrap();
}
