//! Checks the replay of recorded texts against cycles that gave their own text.

use lwie_qwen4_metal::speculation::replay::{replay, Arm, Rows, Run, Saving, Table, Tally, Text};
use lwie_qwen4_metal::speculation::{
    accept, Chances, Copied, Copier, Copies, Costs, Draws, Lattice, Seeded, Shape, Share, Start,
    Tree, CANDIDATES, LEVELS, ROWS,
};

const TOKENS: usize = 6;
const LENGTH: usize = 400;

/// Odds that depend on the last token and on the place in the text.
struct Models {
    target: Vec<Vec<Share>>,
    ids: [[u32; CANDIDATES]; LEVELS],
    scores: Vec<Vec<f32>>,
}

impl Models {
    fn new() -> Self {
        let mut seed = Seeded::new(7);
        let mut row = |sharp: f64| {
            let own: Vec<f64> = (0..TOKENS)
                .map(|_| (sharp * seed.pick(&[1.0; 64]) as f64 / 64.0).exp())
                .collect();
            let sum: f64 = own.iter().sum();
            own.into_iter().map(|share| share / sum).collect::<Vec<_>>()
        };
        let target: Vec<Vec<Share>> = (0..3 * TOKENS)
            .map(|_| (0..).zip(row(6.0)).collect())
            .collect();
        // The draft knows the target's odds, with an error, and lacks its last token.
        let scores = (0..3)
            .map(|at| {
                (0..LEVELS * CANDIDATES)
                    .flat_map(|place| {
                        let (level, before) = (place / CANDIDATES, place % CANDIDATES);
                        let odds = &target[(at + level) % 3 * TOKENS + before % TOKENS];
                        let error = row(1.0);
                        (0..CANDIDATES)
                            .map(|token| {
                                if token + 1 < TOKENS {
                                    (odds[token].1 * error[token]).ln() as f32
                                } else {
                                    f32::NEG_INFINITY
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect()
            })
            .collect();
        Self {
            target,
            ids: std::array::from_fn(|_| std::array::from_fn(|place| place as u32)),
            scores,
        }
    }

    /// The odds after `known` tokens that end with `last`.
    fn odds(&self, known: usize, last: u32) -> &Vec<Share> {
        &self.target[known % 3 * TOKENS + last as usize]
    }

    fn run(&self, known: usize, last: u32) -> Run {
        let mut scores = self.scores[known % 3].clone();
        scores.copy_within(
            last as usize * CANDIDATES..(last as usize + 1) * CANDIDATES,
            0,
        );
        Run {
            ids: self.ids,
            scores,
            levels: LEVELS,
        }
    }

    /// A text that the loop wrote, with its cycles and rows.
    fn write(&self, shape: Shape, floor: f64, seed: u64) -> (Text, u64, u64) {
        let (mut draws, mut tokens, mut cycles, mut rows) = (Seeded::new(seed), vec![0], 0, 0);
        let (mut chances, mut copies, mut copier) = (
            Chances::new(shape.temperature),
            Copies::new(0.0),
            Copier::default(),
        );
        while tokens.len() < LENGTH {
            let (known, last) = (tokens.len(), *tokens.last().unwrap());
            let run = self.run(known, last);
            let copied = shape.lookup.map_or_else(Copied::default, |shortest| {
                copier.read(&tokens, (shortest, shape.trust), &mut copies)
            });
            let start = Start {
                token: last,
                copied: &copied,
                left: LENGTH - known,
                stops: &[],
            };
            let mut tree = Tree::grow(
                &start,
                &run.lattice(),
                &shape,
                (&chances, &copies),
                &mut draws,
            );
            // A row with a sibling before it has a lower floor.
            tree.rows = 1 + tree.nodes[1..]
                .iter()
                .zip(&shape.beside[1..])
                .take_while(|(node, less)| {
                    node.chance >= floor - if node.beside { **less } else { 0.0 }
                })
                .count();
            let kept = accept(&tree, &mut draws, |row| {
                Ok(self
                    .odds(known + tree.nodes[row].level, tree.nodes[row].token)
                    .clone())
            })
            .unwrap();
            chances.learn(&tree, &kept);
            copies.learn(&tree, &kept);
            (cycles, rows) = (cycles + 1, rows + tree.rows as u64);
            tokens.extend(kept.tokens);
        }
        let odds = (0..LENGTH)
            .map(|known| {
                if known == 0 {
                    vec![]
                } else {
                    self.odds(known, tokens[known - 1]).clone()
                }
            })
            .collect();
        (
            Text {
                name: "small".into(),
                starts: 1..=LENGTH - 1,
                odds,
                tokens,
            },
            cycles,
            rows,
        )
    }
}

fn arm(shape: Shape, floor: f64) -> Arm {
    Arm {
        shape,
        rows: Rows::Floors([floor; ROWS]),
        whole: false,
        costs: Costs::line(1.0, 0.1),
        saving: Saving::default(),
    }
}

fn table() -> Table {
    Table {
        pass: std::array::from_fn(|rows| 5.0 + rows as f64),
        alone: [0.0; ROWS],
        beside: [0.0; ROWS],
        draft: 1.0,
        rest: 0.5,
    }
}

fn replayed(models: &Models, text: &Text, arm: &Arm, seed: u64) -> Tally {
    replay(
        text,
        |known, _| models.run(known, text.tokens[known - 1]),
        &table(),
        arm,
        &mut Copies::new(0.0),
        seed,
    )
    .unwrap()
}

/// If the condition were wrong, the replay of a text would take other cycles than
/// those that wrote it.
#[test]
fn a_replay_takes_the_cycles_that_wrote_the_text() {
    let models = Models::new();
    let shape = |children, levels| Shape {
        children,
        levels,
        ..Shape::new(1.0)
    };
    let copied = |children, trust| Shape {
        lookup: Some(3),
        trust,
        ..shape(children, 5)
    };
    let beside = Shape {
        beside: [0.1; ROWS],
        ..shape(4, 5)
    };
    for (shape, floor) in [
        (beside, 0.2),
        (shape(1, 7), 0.0),
        (shape(3, 7), 0.1),
        (shape(4, 3), 0.3),
        (shape(2, 7), 1.1),
        (copied(4, 0.0), 0.1),
        (copied(1, 0.0), 0.0),
        (copied(2, 1.0), 0.1),
    ] {
        let mut sums = [[0.0; 3]; 2];
        for seed in 0..300 {
            let (text, cycles, rows) = models.write(shape, floor, seed);
            let tally = replayed(&models, &text, &arm(shape, floor), seed + 10_000);
            assert_eq!(tally.tokens as usize, LENGTH - 1);
            for (value, sum) in [
                cycles as f64 - tally.cycles as f64,
                rows as f64 - tally.rows as f64,
            ]
            .into_iter()
            .zip(&mut sums)
            {
                *sum = [
                    sum[0] + value,
                    sum[1] + value * value,
                    sum[2] + cycles as f64,
                ];
            }
        }
        for [sum, squares, cycles] in sums {
            assert!(
                sum.abs() < 4.0 * squares.sqrt() + 1e-9,
                "{shape:?} {floor}: {sum} of {cycles} cycles, noise {}",
                squares.sqrt()
            );
        }
    }
}

#[test]
fn a_greedy_text_keeps_the_guesses_that_are_its_tokens() {
    let models = Models::new();
    let tokens: Vec<u32> = (0..LENGTH).map(|at| (at * at % 5) as u32).collect();
    let odds = tokens.iter().map(|&token| vec![(token, 1.0)]).collect();
    let text = Text {
        name: "greedy".into(),
        starts: 1..=LENGTH - 1,
        odds,
        tokens,
    };
    let shape = Shape {
        children: 1,
        ..Shape::new(0.0)
    };
    let tally = replayed(&models, &text, &arm(shape, 0.0), 1);
    let mut start = 1;
    let mut cycles = 0;
    while start < LENGTH {
        let run = models.run(start, text.tokens[start - 1]);
        let (mut before, mut kept) = (0, 0);
        while kept < LEVELS && start + kept < LENGTH {
            let row = &run.scores[(kept * CANDIDATES + before) * CANDIDATES..][..CANDIDATES];
            before = (0..CANDIDATES)
                .rev()
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap();
            if run.ids[kept][before] != text.tokens[start + kept] {
                break;
            }
            kept += 1;
        }
        start += kept + 1;
        cycles += 1;
    }
    assert_eq!(tally.cycles, cycles);
}

#[test]
fn the_rest_of_a_run_starts_after_the_kept_tokens() {
    let mut run = Run {
        ids: [[0; CANDIDATES]; LEVELS],
        scores: vec![0.0; Lattice::SCORES],
        levels: LEVELS,
    };
    for (level, ids) in run.ids.iter_mut().enumerate() {
        *ids = std::array::from_fn(|place| (100 * level + place) as u32);
    }
    run.scores
        .iter_mut()
        .enumerate()
        .for_each(|(place, score)| *score = place as f32);
    let rest = run.rest(2, 103).unwrap();
    assert_eq!((rest.levels, rest.ids[0][5], rest.ids[4][0]), (5, 205, 600));
    // Level 2 after candidate 3 of level 1, then level 3 after each candidate of level 2.
    assert_eq!(rest.scores[1], (2 * 256 + 3 * 16 + 1) as f32);
    assert_eq!(rest.scores[256 + 16 * 4 + 7], (3 * 256 + 16 * 4 + 7) as f32);
    assert!(run.rest(2, 999).is_none() && run.rest(7, 600).is_none() && run.rest(0, 0).is_none());
}

#[test]
fn a_cycle_takes_the_time_of_its_rows_and_its_draft() {
    let models = Models::new();
    let (text, ..) = models.write(Shape::new(1.0), 0.0, 3);
    let plain = replayed(
        &models,
        &text,
        &arm(
            Shape {
                levels: 0,
                ..Shape::new(1.0)
            },
            0.0,
        ),
        5,
    );
    assert_eq!(
        (plain.cycles, plain.rows),
        (LENGTH as u64 - 1, LENGTH as u64 - 1)
    );
    let mut own = arm(Shape::new(1.0), 0.2);
    own.saving = Saving {
        leftover: Some(0.0),
        poor: Some(0.5),
    };
    let tally = replayed(&models, &text, &own, 5);
    assert!(tally.drafts < tally.cycles && tally.tokens as usize == LENGTH - 1);
    let time: f64 = tally
        .sizes
        .iter()
        .zip(table().pass)
        .map(|(&count, time)| count as f64 * time)
        .sum();
    assert!(
        (tally.milliseconds - time - 0.5 * tally.cycles as f64 - tally.drafts as f64).abs() < 1e-6
    );
}

#[test]
fn a_row_beside_a_sibling_has_its_own_price() {
    let models = Models::new();
    // Odds that are not flatter give both kinds of row.
    let plain = Shape {
        flat: 1.0,
        ..Shape::new(1.0)
    };
    let (text, ..) = models.write(plain, 0.0, 3);
    let run = |shape: Shape, table: &Table| {
        let draft = |known: usize, _: &Tally| models.run(known, text.tokens[known - 1]);
        replay(
            &text,
            draft,
            table,
            &arm(shape, 0.2),
            &mut Copies::new(0.0),
            5,
        )
        .unwrap()
    };
    let own = Table {
        alone: [0.25; ROWS],
        beside: [-0.5; ROWS],
        ..table()
    };
    let (flat, priced) = (run(plain, &table()), run(plain, &own));
    let alone = flat.rows - flat.cycles - flat.beside;
    assert!(
        alone > 0 && flat.beside > 0 && (flat.rows, flat.beside) == (priced.rows, priced.beside)
    );
    assert!(
        (priced.milliseconds - flat.milliseconds - 0.25 * alone as f64 + 0.5 * flat.beside as f64)
            .abs()
            < 1e-6
    );
    let lower = run(
        Shape {
            beside: [0.1; ROWS],
            ..plain
        },
        &table(),
    );
    assert!(lower.beside * flat.cycles > flat.beside * lower.cycles);
    // One child of a row never stands beside another.
    assert_eq!(
        run(
            Shape {
                children: 1,
                ..plain
            },
            &table()
        )
        .beside,
        0
    );
}

#[test]
fn a_text_that_its_odds_cannot_give_is_an_error() {
    let models = Models::new();
    let (mut text, ..) = models.write(Shape::new(1.0), 0.2, 3);
    let token = text.tokens[100];
    let run = |text: &Text, temperature| {
        let draft = |known: usize, _: &Tally| models.run(known, text.tokens[known - 1]);
        replay(
            text,
            draft,
            &table(),
            &arm(Shape::new(temperature), 0.2),
            &mut Copies::new(0.0),
            5,
        )
    };
    text.odds[100]
        .iter_mut()
        .find(|share| share.0 == token)
        .unwrap()
        .1 = 0.0;
    let error = run(&text, 1.0).unwrap_err().to_string();
    assert!(error.contains("small") && error.contains("100"), "{error}");
    text.odds[100].retain(|share| share.0 != token);
    assert!(run(&text, 1.0).is_err());
    // A cycle from the last start still reaches it.
    text.starts = 1..=99;
    assert!(run(&text, 1.0).is_err());
}
