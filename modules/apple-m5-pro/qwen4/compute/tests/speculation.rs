//! Checks the speculation loop against the odds of small targets, over every draw.

use lwie_qwen4_metal::speculation::{
    accept, Agreement, Chances, Copied, Copier, Copies, Costs, Cycle, Doing, Draws, Engine,
    Generation, Guesses, Kept, Label, Lattice, Lookup, Match, Pace, Recorder, Reply, Seeded, Shape,
    Share, Speculation, Start, Tree, CANDIDATES, LEVELS, LONGEST, ROWS, SHORTEST,
};
use std::collections::HashMap;
use std::io;

/// Tokens of the small target. The draft also has candidates it never guesses.
const TOKENS: usize = 3;
fn costs() -> Costs {
    Costs::line(1.0, 0.1)
}

/// Repeats a run once for every sequence of choices, with its probability.
struct Script {
    path: Vec<(usize, Vec<usize>)>,
    at: usize,
    odds: f64,
}

impl Draws for Script {
    fn pick(&mut self, weights: &[f64]) -> usize {
        if self.at == self.path.len() {
            let choices = (0..weights.len())
                .filter(|&index| weights[index] > 0.0)
                .collect();
            self.path.push((0, choices));
        }
        let (own, choices) = &self.path[self.at];
        let choice = choices[*own];
        self.at += 1;
        self.odds *= weights[choice] / weights.iter().sum::<f64>();
        choice
    }
}

fn every<T>(mut run: impl FnMut(&mut Script) -> T) -> Vec<(T, f64)> {
    let (mut found, mut script) = (
        Vec::new(),
        Script {
            path: Vec::new(),
            at: 0,
            odds: 1.0,
        },
    );
    loop {
        (script.at, script.odds) = (0, 1.0);
        let value = run(&mut script);
        found.push((value, script.odds));
        while script
            .path
            .last()
            .is_some_and(|(own, choices)| own + 1 == choices.len())
        {
            script.path.pop();
        }
        match script.path.last_mut() {
            Some((own, _)) => *own += 1,
            None => return found,
        }
    }
}

/// A target and a draft whose odds depend on the last token and the position.
struct Models {
    target: Vec<[[f64; TOKENS]; TOKENS]>,
    /// By token before the run, position of its start.
    scores: Vec<Vec<Vec<f32>>>,
    ids: [[u32; CANDIDATES]; LEVELS],
}

impl Models {
    fn new(seed: u32) -> Self {
        let mut state = seed;
        let mut value = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state >> 8) / f64::from(1_u32 << 24)
        };
        let mut row = |empty: usize| {
            let own: [f64; TOKENS] =
                std::array::from_fn(|token| if token == empty { 0.0 } else { 0.05 + value() });
            own.map(|share| share / own.iter().sum::<f64>())
        };
        // Some rows leave out a token that the other side has.
        let target = (0..4)
            .map(|at| std::array::from_fn(|last| row(if at == last { last } else { TOKENS })))
            .collect();
        let scores = (0..4)
            .map(|at| {
                (0..TOKENS)
                    .map(|last| {
                        (0..LEVELS * CANDIDATES)
                            .flat_map(|before| {
                                let odds = row(if (at + last + before) % 4 == 0 {
                                    before % TOKENS
                                } else {
                                    TOKENS
                                });
                                (0..CANDIDATES).map(move |place| {
                                    if place < TOKENS {
                                        odds[place].ln() as f32
                                    } else {
                                        f32::NEG_INFINITY
                                    }
                                })
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let ids = std::array::from_fn(|_| std::array::from_fn(|place| place as u32));
        Self {
            target,
            scores,
            ids,
        }
    }

    fn lattice(&self, at: usize, last: u32) -> Lattice<'_> {
        Lattice {
            ids: &self.ids,
            scores: &self.scores[at][last as usize],
        }
    }

    fn odds(&self, tree: &Tree, at: usize, row: usize) -> Vec<Share> {
        let node = &tree.nodes[row];
        (0..)
            .zip(self.target[at + node.level][node.token as usize])
            .collect()
    }

    /// The odds of every text of `length` tokens after token 0.
    fn texts(&self, length: usize) -> HashMap<Vec<u32>, f64> {
        let mut texts = HashMap::from([(vec![], 1.0)]);
        for step in &self.target[..length] {
            texts = texts
                .into_iter()
                .flat_map(|(text, odds): (Vec<u32>, f64)| {
                    let last = text.last().copied().unwrap_or(0) as usize;
                    (0..)
                        .zip(step[last])
                        .map(move |(token, share)| ([&text[..], &[token]].concat(), odds * share))
                })
                .collect();
        }
        texts.retain(|_, odds| *odds > 0.0);
        texts
    }
}

fn largest_difference(found: &HashMap<Vec<u32>, f64>, wanted: &HashMap<Vec<u32>, f64>) -> f64 {
    let odds = |texts: &HashMap<Vec<u32>, f64>, text| texts.get(text).copied().unwrap_or(0.0);
    found
        .keys()
        .chain(wanted.keys())
        .map(|text| (odds(found, text) - odds(wanted, text)).abs())
        .fold(0.0, f64::max)
}

/// A tree with the starting chances and nothing copied.
fn grow(
    token: u32,
    guesses: &Lattice,
    shape: &Shape,
    left: usize,
    stops: &[u32],
    draws: &mut impl Draws,
) -> Tree {
    grow_beside(
        &Copied::default(),
        token,
        guesses,
        shape,
        left,
        stops,
        draws,
    )
}

fn grow_beside(
    copied: &Copied,
    token: u32,
    guesses: &Lattice,
    shape: &Shape,
    left: usize,
    stops: &[u32],
    draws: &mut impl Draws,
) -> Tree {
    Tree::grow(
        &Start {
            token,
            copied,
            left,
            stops,
        },
        guesses,
        shape,
        (
            &Chances::new(if shape.by_place {
                shape.temperature
            } else {
                0.0
            }),
            &Copies::new(shape.temperature),
        ),
        draws,
    )
}

fn small() -> Shape {
    Shape {
        children: 2,
        levels: 2,
        rows: 4,
        ..Shape::new(1.0)
    }
}

/// The odds of each text of `length` tokens when `choose` picks the rows of every cycle.
fn decode(
    models: &Models,
    shape: Shape,
    length: usize,
    choose: impl Fn(&mut Tree),
    see: impl FnMut(&Tree, &Kept),
) -> HashMap<Vec<u32>, f64> {
    decode_beside(models, shape, length, |_| Copied::default(), choose, see)
}

/// `copy` gives the copied guesses after a text.
fn decode_beside(
    models: &Models,
    shape: Shape,
    length: usize,
    copy: impl Fn(&[u32]) -> Copied,
    choose: impl Fn(&mut Tree),
    mut see: impl FnMut(&Tree, &Kept),
) -> HashMap<Vec<u32>, f64> {
    let mut open = HashMap::from([(vec![], 1.0)]);
    let mut done = HashMap::new();
    let mut cycles = HashMap::new();
    while let Some(text) = open
        .keys()
        .min_by_key(|text: &&Vec<u32>| text.len())
        .cloned()
    {
        let odds = open.remove(&text).unwrap();
        let (at, last) = (text.len(), text.last().copied().unwrap_or(0));
        let copied = copy(&text);
        let cycle = cycles
            .entry((at, last, copied.tokens.clone()))
            .or_insert_with(|| {
                every(|draws| {
                    let guesses = models.lattice(at, last);
                    let mut tree =
                        grow_beside(&copied, last, &guesses, &shape, length - at, &[], draws);
                    choose(&mut tree);
                    let kept = accept(&tree, draws, |row| Ok(models.odds(&tree, at, row))).unwrap();
                    see(&tree, &kept);
                    kept.tokens
                })
            });
        for (tokens, share) in cycle.iter() {
            let text = [&text[..], tokens].concat();
            assert!(
                text.len() <= length,
                "a cycle gives no more tokens than wanted"
            );
            let place = if text.len() == length {
                &mut done
            } else {
                &mut open
            };
            *place.entry(text).or_insert(0.0) += odds * share;
        }
    }
    done
}

#[test]
fn text_follows_the_target_under_the_loops_choice_of_rows() {
    let (mut without_row, mut kept_rows) = (0, [0; 4]);
    for seed in 1..=4 {
        let models = Models::new(seed);
        for (most, floor, children, cut) in [
            (4, 0.0, 2, 1.0),
            (4, 0.3, 2, 1.0),
            (2, 0.0, 2, 0.7),
            (3, 0.2, 1, 1.0),
            (1, 0.0, 2, 1.0),
        ] {
            for (by_place, less) in [(true, 0.0), (false, 0.0), (true, 0.15)] {
                let shape = Shape {
                    children,
                    cut,
                    by_place,
                    beside: [less; ROWS],
                    ..small()
                };
                let found = decode(
                    &models,
                    shape,
                    3,
                    |tree| tree.cut(most, &[floor; ROWS]),
                    |_, kept| {
                        without_row += usize::from(kept.guesses == kept.rows.len());
                        kept_rows[kept.rows.len()] += 1;
                    },
                );
                let error = largest_difference(&found, &models.texts(3));
                assert!(error < 1e-12, "seed {seed}, up to {most} rows from {floor}, by place {by_place}, siblings {less} lower: {error}");
            }
        }
    }
    assert!(without_row > 0 && kept_rows[1..].iter().all(|&count| count > 0));
}

/// The rule the tree keeps by construction: this one gives a guess a row by the
/// child that the guess itself drew, and the text no longer follows the target.
#[test]
fn a_row_chosen_by_its_own_draws_would_change_the_text() {
    let models = Models::new(1);
    let own = |tree: &mut Tree| {
        let first = tree.nodes.get(1).and_then(|node| node.children.first());
        tree.rows = if first.is_some_and(|child| child.token == 0) {
            2
        } else {
            1
        };
    };
    let found = decode(
        &models,
        Shape {
            children: 1,
            ..small()
        },
        3,
        own,
        |_, _| (),
    );
    assert!(largest_difference(&found, &models.texts(3)) > 1e-3);
}

#[test]
fn a_request_that_learns_from_its_cycles_follows_the_target() {
    let models = Models::new(5);
    let mut sizes = [0; 17];
    let runs = every(|draws| {
        let costs = Costs {
            sizes: [0.0, 3.0, 6.0, 9.0, 12.0],
            ..Costs::line(3.0, 0.1)
        };
        let mut own = Speculation::new(
            Shape {
                children: 1,
                ..small()
            },
            costs,
            false,
            draws,
        );
        let mut text = vec![0];
        while text.len() < 5 {
            let (at, last) = (text.len() - 1, *text.last().unwrap());
            sizes[own.size()] += 1;
            let tree = own.grow(last, &models.lattice(at, last), 5 - text.len(), &[]);
            let kept = own
                .accept(&tree, |row| Ok(models.odds(&tree, at, row)))
                .unwrap();
            own.finish(&tree, &kept, 0, 10.0 + 5.0 * tree.rows as f64);
            text.extend(&kept.tokens);
        }
        text.split_off(1)
    });
    let mut found = HashMap::new();
    runs.into_iter()
        .for_each(|(text, odds)| *found.entry(text).or_insert(0.0) += odds);
    assert!(largest_difference(&found, &models.texts(4)) < 1e-12);
    assert!(
        sizes.iter().filter(|&&count| count > 0).count() > 1,
        "the cycles have to choose different sizes"
    );
}

/// `benchmarks/drafts.py`, `accepted`: a single guess is kept with the overlap of
/// both odds.
#[test]
fn a_single_guess_is_kept_as_often_as_the_scoring_tool_says() {
    let models = Models::new(9);
    for last in 0..TOKENS as u32 {
        let shape = Shape {
            children: 1,
            levels: 1,
            rows: 1,
            ..small()
        };
        let runs = every(|draws| {
            let tree = grow(last, &models.lattice(1, last), &shape, 9, &[], draws);
            (
                tree.nodes[0].odds,
                accept(&tree, draws, |row| Ok(models.odds(&tree, 1, row)))
                    .unwrap()
                    .guesses,
            )
        });
        let kept: f64 = runs
            .iter()
            .map(|((_, guesses), odds)| *guesses as f64 * odds)
            .sum();
        let overlap: f64 = (0..TOKENS)
            .map(|token| runs[0].0 .0[token].min(models.target[1][last as usize][token]))
            .sum();
        assert!((kept - overlap).abs() < 1e-12);
    }
}

/// Real sizes: the odds of 16 candidates that favor `best` after any other.
fn favoring(best: impl Fn(usize) -> usize) -> ([[u32; CANDIDATES]; LEVELS], Vec<f32>) {
    let ids =
        std::array::from_fn(|level| std::array::from_fn(|place| (100 * level + place) as u32));
    let scores = (0..LEVELS * CANDIDATES * CANDIDATES)
        .map(|index| {
            let (level, place) = (index / CANDIDATES / CANDIDATES, index % CANDIDATES);
            if place == best(level) {
                4.0
            } else {
                -0.1 * place as f32
            }
        })
        .collect();
    (ids, scores)
}

#[test]
fn temperature_zero_takes_the_best_candidates_and_keeps_the_first_choice() {
    let (ids, scores) = favoring(|level| level + 1);
    let lattice = Lattice {
        ids: &ids,
        scores: &scores,
    };
    let mut draws = Seeded::new(1);
    let tree = grow(7, &lattice, &Shape::new(0.0), 100, &[], &mut draws);
    assert_eq!(tree.nodes.len(), 16);
    assert_eq!(
        tree.nodes[0]
            .children
            .iter()
            .map(|child| child.token)
            .collect::<Vec<_>>(),
        [1, 0, 2, 3]
    );
    assert!(tree
        .nodes
        .windows(2)
        .all(|pair| pair[0].chance >= pair[1].chance));
    assert!(tree
        .parents()
        .iter()
        .enumerate()
        .all(|(row, parent)| parent.is_none_or(|parent| parent < row)));

    // The target agrees with four guesses, then takes the second candidate.
    let wanted = [1, 102, 203, 304, 400, 9];
    let kept = accept(&tree, &mut draws, |row| {
        Ok(vec![(wanted[tree.nodes[row].level], 1.0)])
    })
    .unwrap();
    assert_eq!(kept.tokens, wanted[..kept.tokens.len()]);
    assert!(kept.guesses >= 4);
}

#[test]
fn wanted_tokens_and_stops_bound_the_rows() {
    let (ids, scores) = favoring(|_| 0);
    let lattice = Lattice {
        ids: &ids,
        scores: &scores,
    };
    let after = |left, stops: &[u32]| {
        grow(
            7,
            &lattice,
            &Shape::new(1.0),
            left,
            stops,
            &mut Seeded::new(3),
        )
    };
    assert_eq!(after(1, &[]).nodes.len(), 1);
    assert_eq!(after(1, &[]).nodes[0].children.len(), 4);
    assert!(after(3, &[]).nodes.iter().all(|node| node.level < 3));
    let tree = after(100, &[0]);
    assert!(tree.nodes.iter().all(|node| node.token != 0));
    assert!(tree.nodes[0].children.iter().any(|child| child.token == 0));
}

#[test]
fn a_draft_without_finite_scores_leaves_a_plain_step() {
    let (ids, _) = favoring(|_| 0);
    let scores = vec![f32::NAN; LEVELS * CANDIDATES * CANDIDATES];
    let lattice = Lattice {
        ids: &ids,
        scores: &scores,
    };
    let mut draws = Seeded::new(1);
    let tree = grow(7, &lattice, &Shape::new(1.0), 100, &[], &mut draws);
    assert_eq!((tree.nodes.len(), tree.nodes[0].children.len()), (1, 0));
    let kept = accept(&tree, &mut draws, |_| Ok(vec![(5, 1.0)])).unwrap();
    assert_eq!(
        kept,
        Kept {
            tokens: vec![5],
            rows: vec![0],
            guesses: 0
        }
    );
    for odds in [vec![], vec![(5, 0.0)], vec![(5, f64::NAN)]] {
        assert!(accept(&tree, &mut draws, |_| Ok(odds.clone())).is_err());
    }
}

#[test]
fn chances_learn_how_the_target_chooses() {
    let logit = |odds: f64| (odds / (1.0 - odds)).ln();
    let truth = |level: usize, odds: f64| {
        1.0 / (1.0 + (-(1.2 * logit(odds) + 0.5 - 0.3 * level as f64)).exp())
    };
    let mut random = Seeded::new(11);
    let mut chances = Chances::new(0.0);
    let probes = [(0, 0.1), (1, 0.5), (3, 0.8), (6, 0.9)];
    let error = |chances: &Chances| {
        probes
            .iter()
            .map(|&(level, odds)| (chances.of(level, 0, odds, 1.0) - truth(level, odds)).abs())
            .fold(0.0, f64::max)
    };
    assert!(error(&chances) > 0.1);
    for guess in 0..20_000 {
        let odds = 0.02 + 0.96 * random.pick(&[1.0; 97]) as f64 / 96.0;
        let level = guess % LEVELS;
        let chance = truth(level, odds);
        chances.observe(Label {
            level,
            order: 0,
            odds,
            cap: 1.0,
            chosen: random.pick(&[chance, 1.0 - chance]) == 0,
        });
    }
    assert!(error(&chances) < 0.03, "{}", error(&chances));
    assert_eq!(chances.of(0, 0, 0.9, 0.2), 0.2);
}

/// A drawn guess is kept with min(1, p / q), so the first one is kept more often than
/// its odds say and the ones after a refusal less often.
#[test]
fn chances_of_drawn_guesses_follow_their_place() {
    let mut random = Seeded::new(5);
    let mut chances = Chances::new(1.0);
    // Four tokens. The target and the draft agree on half of their odds.
    let mut found = [[0.0; 3]; 3];
    for _ in 0..40_000 {
        let mut row = || {
            std::array::from_fn::<f64, 4, _>(|_| {
                (4.0 * random.pick(&[1.0; 64]) as f64 / 64.0).exp()
            })
        };
        let (common, own, other) = (row(), row(), row());
        let mix = |side: [f64; 4]| {
            let shares: [f64; 4] = std::array::from_fn(|token| {
                common[token] / common.iter().sum::<f64>() + side[token] / side.iter().sum::<f64>()
            });
            shares.map(|share| share / 2.0)
        };
        let (mut target, mut draft, mut cap) = (mix(own), mix(other), 1.0);
        for (order, found) in found.iter_mut().enumerate() {
            let guess = random.pick(&draft);
            let odds = draft[guess] / draft.iter().sum::<f64>();
            let chance = chances.of(0, order, odds, cap);
            let keep = (target[guess] / odds).min(1.0);
            let chosen = random.pick(&[keep, 1.0 - keep]) == 0;
            *found = [
                found[0] + 1.0,
                found[1] + f64::from(u8::from(chosen)),
                found[2] + chance / cap,
            ];
            chances.observe(Label {
                level: 0,
                order,
                odds,
                cap,
                chosen,
            });
            let total: f64 = draft.iter().sum();
            let rest: [f64; 4] =
                std::array::from_fn(|token| (target[token] - draft[token] / total).max(0.0));
            if chosen || rest.iter().sum::<f64>() <= 0.0 {
                break;
            }
            target = rest.map(|share| share / rest.iter().sum::<f64>());
            draft[guess] = 0.0;
            cap -= chance;
        }
    }
    for [seen, kept, expected] in found {
        assert!(
            (kept - expected).abs() / seen < 0.02,
            "kept {} expected {}",
            kept / seen,
            expected / seen
        );
    }
    // An unlikely token is a likely one to stay once it is drawn, if it is the first.
    assert!(chances.of(0, 0, 0.1, 1.0) > chances.of(0, 2, 0.1, 1.0));
}

fn cycle(rows: usize) -> Tree {
    let (ids, scores) = favoring(|_| 0);
    let mut tree = grow(
        7,
        &Lattice {
            ids: &ids,
            scores: &scores,
        },
        &Shape::new(0.0),
        100,
        &[],
        &mut Seeded::new(1),
    );
    tree.cut(rows, &[0.0; ROWS]);
    tree
}

#[test]
fn the_cost_line_follows_the_cycles() {
    let start = Costs::line(0.86, 0.11);
    let (mut pace, mut fixed) = (Pace::new(start, false), Pace::new(start, true));
    let near = |found: f64, expected: f64| {
        assert!(
            (found - expected).abs() < 1e-9,
            "{found} and not {expected}"
        )
    };
    near(pace.floors()[1], 0.86 * 0.11);
    for index in 0..200 {
        let rows = [2, 5, 3, 8][index % 4];
        for pace in [&mut pace, &mut fixed] {
            pace.observe(&cycle(rows), 8, 3, 14.0 + 1.5 * rows as f64);
        }
    }
    assert!(
        (0.86 * pace.factor() - 1.5).abs() < 0.05,
        "{}",
        pace.factor()
    );
    assert!(
        (pace.rate() - 0.9 * 3.0 / 20.75).abs() < 0.01,
        "{}",
        pace.rate()
    );
    near(fixed.floors()[15], 0.86 * 0.11);
    // A cycle that the machine holds up counts as twice the line at most.
    pace.observe(&cycle(2), 8, 3, 5000.0);
    assert!(pace.rate() > 0.9 * 0.12, "{}", pace.rate());
}

/// A second child brings fewer new experts, so it pays from a lower chance and comes
/// before a deeper row that is a little more likely.
#[test]
fn a_row_beside_a_sibling_costs_less() {
    let costs = Costs {
        alone: [0.5; ROWS],
        beside: [-0.5; ROWS],
        ..Costs::line(1.0, 0.1)
    };
    let pace = Pace::new(costs, true);
    assert!(
        pace.floors()[1..]
            .iter()
            .all(|floor| (floor - 0.15).abs() < 1e-9)
            && pace.less().iter().all(|less| (less - 0.1).abs() < 1e-9)
    );
    let (ids, scores) = favoring(|_| 0);
    let grown = |beside| {
        let shape = Shape {
            beside,
            ..Shape::new(0.0)
        };
        grow(
            7,
            &Lattice {
                ids: &ids,
                scores: &scores,
            },
            &shape,
            100,
            &[],
            &mut Seeded::new(1),
        )
    };
    let siblings = |tree: &Tree| tree.nodes[..8].iter().filter(|node| node.beside).count();
    let (flat, mut priced) = (grown([0.0; ROWS]), grown([0.3; ROWS]));
    assert!(siblings(&priced) > siblings(&flat));
    for (index, node) in priced.nodes.iter().enumerate() {
        assert_eq!(
            node.beside,
            priced.nodes[..index]
                .iter()
                .any(|other| node.parent.is_some() && other.parent == node.parent)
        );
    }
    // The time of a pass follows its shape.
    priced.rows = 8;
    let beside = siblings(&priced) as f64;
    assert!((costs.of(&priced) - 7.0 - 0.5 * (7.0 - beside) + 0.5 * beside).abs() < 1e-9);
    // The lower floor also decides where the pass ends.
    let row = priced.nodes.iter().position(|node| node.beside).unwrap();
    priced.nodes[..row]
        .iter_mut()
        .for_each(|node| node.chance = 1.0);
    priced.nodes[row].chance = 0.5;
    priced.nodes[row + 1..]
        .iter_mut()
        .for_each(|node| node.chance = 0.0);
    priced.cut(16, &[0.7; ROWS]);
    assert_eq!(priced.rows, row + 1);
    priced.cut(16, &[0.9; ROWS]);
    assert_eq!(priced.rows, row);
}

/// A dear row stops the tree, whatever the ones after it cost.
#[test]
fn each_row_pays_for_what_it_adds() {
    let mut pass = std::array::from_fn(|row| 10.0 + 0.1 * row as f64);
    pass[3..].iter_mut().for_each(|time| *time += 9.0);
    let costs = Costs {
        pass,
        ..Costs::line(0.0, 0.1)
    };
    let pace = Pace::new(costs, true);
    let floors = pace.cut();
    assert!(
        (floors[2] - 0.01).abs() < 1e-9
            && (floors[3] - 0.91).abs() < 1e-9
            && (floors[4] - 0.01).abs() < 1e-9,
        "{floors:?}"
    );
    let mut tree = cycle(8);
    tree.nodes[1..]
        .iter_mut()
        .for_each(|node| node.chance = 0.5);
    tree.cut(16, &floors);
    assert_eq!(tree.rows, 3);

    // Cycles that take twice the table's time for a row double the floors.
    let mut pace = Pace::new(Costs::MEASURED, false);
    for index in 0..200 {
        // Sizes far apart, so that the first guess of the factor, 1, weighs little.
        let rows = [2, 12, 3, 16][index % 4];
        pace.observe(
            &cycle(rows),
            16,
            3,
            5.0 + 2.0 * Costs::MEASURED.of(&cycle(rows)),
        );
    }
    assert!((pace.factor() - 2.0).abs() < 0.05, "{}", pace.factor());
}

#[test]
fn equal_cycles_lead_to_one_with_other_rows() {
    let mut pace = Pace::new(costs(), false);
    let cuts: Vec<_> = (0..64)
        .map(|_| {
            let seen = (pace.cut() == [0.0; ROWS], pace.size(16, &[]));
            pace.observe(&cycle(8), 8, 3, 20.0);
            seen
        })
        .collect();
    assert_eq!(
        (0..64).filter(|&index| cuts[index].0).collect::<Vec<_>>(),
        [31, 63]
    );
    assert_eq!(cuts[31].1, 4);
}

#[test]
fn a_larger_pass_has_to_pay_for_itself() {
    let sized = |sizes| {
        let mut pace = Pace::new(
            Costs {
                sizes,
                ..Costs::line(0.1, 0.1)
            },
            true,
        );
        pace.observe(&cycle(8), 8, 3, 20.0);
        pace.size(16, &[])
    };
    assert_eq!(sized([0.0; 5]), 16);
    assert!(sized([0.0, 0.0, 0.0, 0.0, 100.0]) == 8);
    assert!(sized([0.0, 100.0, 100.0, 100.0, 100.0]) == 1);
    assert_eq!(Pace::new(costs(), true).size(4, &[]), 4);
}

#[test]
fn a_seed_repeats_a_reply_whatever_the_clock_says() {
    let models = Models::new(3);
    let reply = |seed, repeatable, clock: f64| {
        let mut own = Speculation::new(
            Shape {
                levels: 3,
                ..Shape::new(1.0)
            },
            costs(),
            repeatable,
            Seeded::new(seed),
        );
        let mut text = vec![0_u32];
        while text.len() < 200 {
            let last = *text.last().unwrap();
            let tree = own.grow(last, &models.lattice(0, last), 200 - text.len(), &[]);
            let kept = own
                .accept(&tree, |row| Ok(models.odds(&tree, 0, row)))
                .unwrap();
            own.finish(&tree, &kept, 2, clock * (1 + text.len() % 7) as f64);
            text.extend(kept.tokens);
        }
        let counts = own.counts();
        assert_eq!(
            (counts.tokens, counts.missing_experts),
            (199, 2 * counts.cycles)
        );
        assert!(
            counts.rows <= counts.pass_rows
                && counts.kept.windows(2).all(|pair| pair[0] >= pair[1])
        );
        text
    };
    assert_eq!(reply(1, true, 1.0), reply(1, true, 50.0));
    assert_ne!(reply(1, true, 1.0), reply(2, true, 1.0));
}

/// Stands in for the device: small models that follow the text by the rows kept,
/// and refuse a call out of order.
struct Stage<'a> {
    models: &'a Models,
    /// What the target has read.
    read: Vec<u32>,
    pass: Vec<(u32, Option<usize>)>,
    size: usize,
    next: &'static str,
    /// The call that fails, if any.
    fails: &'static str,
}

impl<'a> Stage<'a> {
    fn new(models: &'a Models) -> Self {
        Self {
            models,
            read: Vec::new(),
            pass: Vec::new(),
            size: 0,
            next: "draft",
            fails: "",
        }
    }

    fn call(&mut self, name: &'static str, next: &'static str) -> io::Result<()> {
        assert_eq!(self.next, name);
        self.next = next;
        if self.fails == name {
            Err(io::Error::other(name))
        } else {
            Ok(())
        }
    }

    fn keep(&mut self, kept: &[usize]) {
        let mut before = None;
        for &row in kept {
            assert_eq!(self.pass[row].1, before, "the kept rows are one path");
            self.read.push(self.pass[row].0);
            before = Some(row);
        }
    }
}

impl Engine for Stage<'_> {
    fn begin(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn draft(&mut self, text: &[u32], kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        assert_eq!(self.read, text[..text.len() - 1]);
        self.pass = vec![(text[text.len() - 1], None)];
        self.call("draft", "prepare")
    }

    fn prepare(&mut self, size: usize) -> io::Result<()> {
        self.size = size;
        self.call("prepare", "guesses")
    }

    fn guesses(&mut self) -> io::Result<Guesses> {
        self.call("guesses", "verify")?;
        let (at, last) = (self.read.len(), self.pass[0].0);
        Ok(Guesses {
            ids: self.models.ids,
            scores: self.models.scores[at % 4][last as usize].clone(),
        })
    }

    fn verify(&mut self, tokens: &[u32], parents: &[Option<usize>]) -> io::Result<()> {
        assert!(tokens.len() == parents.len() && (1..=self.size).contains(&tokens.len()));
        assert_eq!(tokens[0], self.pass[0].0);
        self.pass = tokens
            .iter()
            .copied()
            .zip(parents.iter().copied())
            .collect();
        self.call("verify", "finish")
    }

    fn finish(&mut self) -> io::Result<u64> {
        self.call("finish", "draft").map(|()| 1)
    }

    fn odds(&mut self, row: usize) -> io::Result<Vec<Share>> {
        let level = std::iter::successors(self.pass[row].1, |&row| self.pass[row].1).count();
        Ok((0..)
            .zip(self.models.target[(self.read.len() + level) % 4][self.pass[row].0 as usize])
            .collect())
    }

    fn settle(&mut self, kept: &[usize]) -> io::Result<()> {
        self.keep(kept);
        self.call("draft", "nothing")
    }
}

fn reply(tokens: usize, stops: &[u32]) -> Reply {
    Reply {
        shape: small(),
        costs: costs(),
        repeatable: true,
        tokens,
        stops: stops.to_vec(),
    }
}

#[test]
fn joined_cycles_follow_the_target() {
    for by_place in [true, false] {
        joined_cycles_follow(&Models::new(2), by_place);
    }
}

fn joined_cycles_follow(models: &Models, by_place: bool) {
    let asked = || Reply {
        shape: Shape {
            by_place,
            ..small()
        },
        ..reply(3, &[])
    };
    let mut found = HashMap::new();
    let mut runs = 0;
    for (text, odds) in every(|draws| {
        let mut own = Generation::start(Stage::new(models), vec![0], asked(), draws).unwrap();
        let mut given = vec![0];
        while let Some(tokens) = own.next_tokens().unwrap() {
            given.extend(tokens);
        }
        let (stage, text, counts) = own.end().unwrap();
        assert_eq!(
            (&given, stage.read.as_slice(), counts.tokens),
            (&text, &text[..3], 3)
        );
        text[1..].to_vec()
    }) {
        runs += 1;
        *found.entry(text).or_insert(0.0) += odds;
    }
    assert!(runs > 500);
    assert!(largest_difference(&found, &models.texts(3)) < 1e-12);
}

#[test]
fn a_reply_ends_at_a_stop_or_when_the_caller_leaves() {
    let models = Models::new(2);
    let start = |tokens, stops: &[u32], seed| {
        Generation::start(
            Stage::new(&models),
            vec![0],
            reply(tokens, stops),
            Seeded::new(seed),
        )
        .unwrap()
    };
    for seed in 0..50 {
        let mut own = start(1000, &[2], seed);
        while own.next_tokens().unwrap().is_some() {}
        let (stage, text, _) = own.end().unwrap();
        assert_eq!(
            text.iter().position(|&token| token == 2),
            Some(text.len() - 1)
        );
        assert_eq!(stage.read, text[..text.len() - 1]);

        let mut left = start(1000, &[], seed);
        left.next_tokens().unwrap();
        let (stage, text, _) = left.end().unwrap();
        assert_eq!(stage.read, text[..text.len() - 1]);
    }
    for (tokens, stops) in [(0, vec![]), (5, vec![0])] {
        let mut own = start(tokens, &stops, 1);
        assert_eq!(own.next_tokens().unwrap(), None);
        assert_eq!(own.end().unwrap().0.next, "draft", "nothing started");
    }
}

/// The next prompt can lack the end of a reply. Its last cycle can still leave that out.
#[test]
fn a_reply_ends_earlier_where_its_last_cycle_allows_it() {
    let models = Models::new(2);
    let mut reached = [0, 0];
    for seed in 0..200 {
        let run = |lasts: usize| {
            let mut own = Generation::start(
                Stage::new(&models),
                vec![0],
                reply(9, &[]),
                Seeded::new(seed),
            )
            .unwrap();
            let mut cycle = 0;
            while let Some(tokens) = own.next_tokens().unwrap() {
                cycle = tokens.len();
            }
            let (stage, text, _) = own.end_at(|text| text.len() - lasts).unwrap();
            (stage.read, text, cycle)
        };
        let (read, text, cycle) = run(0);
        assert_eq!((text.len(), read.as_slice()), (10, &text[..9]));
        for back in 1..6 {
            let (read, same, _) = run(back);
            assert_eq!(same, text);
            // The last token was not read. The cycle read as many as it gave.
            let within = back - 1 <= cycle;
            reached[usize::from(within)] += 1;
            assert_eq!(read, text[..if within { 10 - back } else { 9 }]);
        }
    }
    assert!(reached.iter().all(|&count| count > 100), "{reached:?}");
}

#[test]
fn a_slow_caller_does_not_count_as_the_time_of_a_cycle() {
    let models = Models::new(2);
    let mut own =
        Generation::start(Stage::new(&models), vec![0], reply(40, &[]), Seeded::new(1)).unwrap();
    let pause = std::time::Duration::from_millis(20);
    let mut slept = 0.0;
    while own.next_tokens().unwrap().is_some() {
        std::thread::sleep(pause);
        slept += 20.0;
    }
    let counts = own.counts();
    assert!(
        counts.cycles > 4 && counts.milliseconds < slept / 2.0,
        "{counts:?}"
    );
}

#[test]
fn a_failed_call_ends_the_reply() {
    let models = Models::new(2);
    assert!(Generation::start(Stage::new(&models), vec![], reply(9, &[]), Seeded::new(1)).is_err());
    for fails in ["guesses", "verify", "finish"] {
        let stage = Stage {
            fails,
            ..Stage::new(&models)
        };
        let mut own = Generation::start(stage, vec![0], reply(9, &[]), Seeded::new(1)).unwrap();
        assert_eq!(own.next_tokens().unwrap_err().to_string(), fails);
        assert_eq!(own.next_tokens().unwrap(), None);
    }
}

/// The longest run of last tokens that ends earlier, by a plain search.
fn searched(text: &[u32]) -> Option<Match> {
    let run = |end: usize| {
        (0..LONGEST.min(end + 1))
            .take_while(|&back| text[end - back] == text[text.len() - 1 - back])
            .count()
    };
    (0..text.len().saturating_sub(1))
        .map(|end| Match {
            length: run(end),
            end,
        })
        .filter(|found| found.length >= SHORTEST)
        .max_by_key(|found| (found.length, found.end))
}

#[test]
fn the_index_finds_the_match_of_a_plain_search() {
    let mut random = Seeded::new(8);
    // Few tokens repeat by chance. The last text also repeats runs longer than the most compared.
    for (tokens, copies) in [(1, 0), (2, 0), (3, 0), (12, 0), (50, 12)] {
        let mut text = Vec::new();
        let mut lookup = Lookup::default();
        let mut lengths = [0; LONGEST + 1];
        while text.len() < 2500 {
            if copies > 0 && text.len() > 200 && random.pick(&[1.0, 40.0]) == 0 {
                let start = random.pick(&vec![1.0; text.len() - 150]);
                text.extend_from_within(start..start + 1 + random.pick(&[1.0; 150]));
            } else {
                text.push(random.pick(&vec![1.0; tokens]) as u32);
            }
            let found = lookup.read(&text);
            assert_eq!(
                found,
                searched(&text),
                "after {} of {tokens} tokens",
                text.len()
            );
            lengths[found.map_or(0, |found| found.length)] += 1;
        }
        assert!(
            copies == 0 || lengths[LONGEST] > 0 && lengths[8..LONGEST].iter().sum::<i32>() > 0,
            "{lengths:?}"
        );
    }
}

#[test]
fn a_copy_goes_on_over_its_own_tokens() {
    let text = [9, 1, 2, 3, 1, 2, 3, 1, 2];
    let found = Lookup::default().read(&text).unwrap();
    assert_eq!(found, Match { length: 5, end: 5 });
    assert_eq!(found.copy(&text, 7), [3, 1, 2, 3, 1, 2, 3]);
    assert_eq!(Match { length: 3, end: 2 }.copy(&text, 3), [3, 1, 2]);
    assert_eq!(Lookup::default().read(&[4, 4]), None);
}

/// Copied tokens beside the draft's children: some are candidates, some are not, and
/// some are tokens that the target never takes.
#[test]
fn text_follows_the_target_with_copied_guesses() {
    let mut refused = [0; 3];
    let (mut joined, mut alone, mut whole) = (0, 0, 0);
    for seed in 1..=4 {
        let mut models = Models::new(seed);
        // Token 2 is no candidate of the first and the third level.
        (models.ids[0][2], models.ids[2][2]) = (20, 20);
        for (most, floor, children, levels, cut) in [
            (4, 0.0, 2, 2, 1.0),
            (4, 0.3, 2, 2, 1.0),
            (2, 0.0, 1, 3, 0.7),
            (3, 0.0, 1, 1, 1.0),
            (1, 0.0, 2, 2, 1.0),
            (4, 0.0, 0, 0, 1.0),
        ] {
            let shape = Shape {
                children,
                cut,
                levels,
                ..small()
            };
            let copy = |text: &[u32]| {
                let sum = text.iter().sum::<u32>() + seed;
                Copied {
                    length: 3 + 20 * (text.len() % 2),
                    tokens: (0..3)
                        .map(|next| (sum + next * next) % TOKENS as u32)
                        .collect(),
                }
            };
            let found = decode_beside(
                &models,
                shape,
                4,
                copy,
                |tree| tree.cut(most, &[floor; ROWS]),
                |tree, kept| {
                    for (level, (&row, token)) in kept.rows.iter().zip(&kept.tokens).enumerate() {
                        let Some(child) = tree.nodes[row]
                            .children
                            .first()
                            .filter(|child| child.copied.is_some())
                        else {
                            break;
                        };
                        joined += usize::from(child.odds > 0.0);
                        alone += usize::from(child.place.is_none());
                        refused[level] += usize::from(child.token != *token);
                    }
                    whole += usize::from(kept.guesses == 3 && kept.rows.len() == 3);
                },
            );
            let error = largest_difference(&found, &models.texts(4));
            assert!(
                error < 1e-12,
                "seed {seed}, up to {most} rows from {floor}: {error}"
            );
        }
    }
    assert!(
        joined > 0 && alone > 0 && whole > 0 && refused.iter().all(|&count| count > 0),
        "{joined} {alone} {whole} {refused:?}"
    );
}

#[test]
fn a_reply_that_copies_from_its_own_text_follows_the_target() {
    let models = Models::new(6);
    let prompt = [
        0, 0, 0, 1, 0, 0, 2, 0, 1, 1, 0, 1, 2, 0, 2, 1, 0, 2, 2, 1, 1, 1, 2, 1, 2, 2, 2, 0, 0, 1, 0,
    ];
    // With 0.2, one right token turns the copies on and a wrong one turns them off.
    for trust in [0.0, 0.2] {
        let (mut cycles, mut matches) = (0, 0);
        let mut found = HashMap::new();
        for (text, odds) in every(|draws| {
            let shape = Shape {
                children: 1,
                lookup: Some(3),
                trust,
                ..small()
            };
            let mut own = Speculation::new(shape, Costs::line(3.0, 0.1), false, draws);
            let mut text = prompt.to_vec();
            while text.len() < prompt.len() + 4 {
                let (at, last) = (text.len() - prompt.len(), *text.last().unwrap());
                own.read(&text);
                let tree = own.grow(
                    last,
                    &models.lattice(at, last),
                    prompt.len() + 4 - text.len(),
                    &[],
                );
                let kept = own
                    .accept(&tree, |row| Ok(models.odds(&tree, at, row)))
                    .unwrap();
                own.finish(&tree, &kept, 0, 10.0 + 5.0 * tree.rows as f64);
                text.extend(&kept.tokens);
            }
            cycles += own.counts().cycles;
            matches += own.counts().matches;
            text.split_off(prompt.len())
        }) {
            *found.entry(text).or_insert(0.0) += odds;
        }
        assert!(
            matches > 0 && (trust == 0.0 || matches < cycles),
            "{matches} of {cycles}"
        );
        assert!(largest_difference(&found, &models.texts(4)) < 1e-12);
    }
}

#[test]
fn copied_guesses_reach_past_the_draft() {
    let (ids, scores) = favoring(|_| 0);
    let lattice = Lattice {
        ids: &ids,
        scores: &scores,
    };
    // The draft's second choice, its first, no candidate, then candidates again.
    let copied = Copied {
        length: 64,
        tokens: [1, 100, 7, 300, 400, 500, 600]
            .into_iter()
            .chain(1000..1008)
            .collect(),
    };
    let mut draws = Seeded::new(1);
    let tree = grow_beside(&copied, 7, &lattice, &Shape::new(0.0), 100, &[], &mut draws);
    let chain: Vec<_> = tree
        .nodes
        .iter()
        .filter(|node| {
            node.children
                .first()
                .is_some_and(|child| child.copied.is_some())
        })
        .collect();
    let agreements: Vec<_> = chain
        .iter()
        .map(|node| node.children[0].copied.unwrap())
        .collect();
    use Agreement::{Absent, Best, Candidate, Unknown};
    assert_eq!(
        agreements[..8],
        [Candidate, Best, Absent, Best, Best, Best, Best, Unknown]
    );
    assert_eq!(
        chain[0]
            .children
            .iter()
            .map(|child| child.token)
            .collect::<Vec<_>>(),
        [1, 0, 2, 3, 4]
    );
    // After a token that is no candidate, only the copied one is left.
    assert_eq!(
        (
            chain[3].children.len(),
            chain[4].children.len(),
            chain[7].children.len()
        ),
        (1, 5, 1)
    );

    // The target takes the whole copy.
    let wanted: Vec<_> = copied.tokens.iter().copied().chain([5]).collect();
    let kept = accept(&tree, &mut draws, |row| {
        Ok(vec![(wanted[tree.nodes[row].level], 1.0)])
    })
    .unwrap();
    assert_eq!(kept.tokens, wanted[..kept.tokens.len()]);
    assert!(kept.guesses > LEVELS, "{}", kept.guesses);
    // A stop ends the copy.
    let tree = grow_beside(
        &copied,
        7,
        &lattice,
        &Shape::new(0.0),
        100,
        &[7],
        &mut draws,
    );
    assert!(tree.nodes[1..].iter().all(|node| node.token != 7));
}

#[test]
fn a_known_copy_makes_the_pass_larger() {
    let mut pace = Pace::new(
        Costs {
            sizes: [0.0, 1.0, 2.0, 3.0, 4.0],
            ..Costs::line(1.0, 0.1)
        },
        true,
    );
    assert_eq!(
        pace.size(16, &[0.9; 15]),
        8,
        "the first cycle has nothing to go by"
    );
    let nothing = Lattice {
        ids: &[[0; CANDIDATES]; LEVELS],
        scores: &vec![f32::NAN; Lattice::SCORES],
    };
    pace.observe(
        &grow(7, &nothing, &Shape::new(0.0), 9, &[], &mut Seeded::new(1)),
        1,
        1,
        20.0,
    );
    assert_eq!(
        (
            pace.size(16, &[]),
            pace.size(16, &[0.9; 3]),
            pace.size(16, &[0.95; 15])
        ),
        (1, 4, 16)
    );
}

#[test]
fn copies_learn_how_often_the_target_takes_them() {
    let mut copies = Copies::new(0.0);
    assert!((copies.of(3, 0, Agreement::Absent) - 0.125).abs() < 1e-12);
    assert!((copies.of(64, 9, Agreement::Unknown) - 0.998).abs() < 1e-12);
    assert!((copies.of(7, 3, Agreement::Best) - 0.985).abs() < 1e-12);
    for guess in 0..4000 {
        copies.observe(5, 0, Agreement::Best, guess % 10 < 6);
    }
    assert!((copies.of(4, 0, Agreement::Best) - 0.6).abs() < 0.02);
    assert!((copies.of(4, 0, Agreement::Unknown) - 0.6).abs() < 0.02);
    assert!((copies.of(8, 0, Agreement::Best) - 0.981).abs() < 1e-12);
}

#[test]
fn a_sampled_reply_expects_less_of_its_copies() {
    let (greedy, sampled) = (Copies::new(0.0), Copies::new(1.0));
    assert!((sampled.of(3, 0, Agreement::Unknown) - 0.36).abs() < 1e-12);
    assert!((sampled.of(40, 2, Agreement::Unknown) - 0.97).abs() < 1e-12);
    for (length, level) in [(3, 0), (5, 2), (9, 7), (20, 14), (64, 0)] {
        let chances = [Agreement::Best, Agreement::Candidate, Agreement::Absent]
            .map(|agreement| sampled.of(length, level, agreement));
        assert!(
            chances[0] > sampled.of(length, level, Agreement::Unknown)
                && chances[0] > chances[1]
                && chances[0] < 1.0
        );
        assert!(
            length > 9
                || sampled.of(length, level, Agreement::Best)
                    < greedy.of(length, level, Agreement::Best)
        );
    }
}

/// The text decides when copies are guesses, not whether they were guesses before.
#[test]
fn copies_wait_until_the_text_repeats() {
    let mut random = Seeded::new(9);
    let mut page: Vec<u32> = (0..400).map(|_| random.pick(&[1.0; 1000]) as u32).collect();
    // Runs of four that go on in another way are no reason to copy.
    for place in 0..20 {
        page.extend_from_within(place * 8..place * 8 + 4);
        page.extend((0..4).map(|next| 2000 + 4 * place as u32 + next));
    }
    let start = page.len();
    page.extend_from_within(..200);
    let mut copies = Copies::new(0.0);
    let mut copier = Copier::default();
    let mut always = Copier::default();
    let (mut early, mut first) = (0, None);
    for known in 1..page.len() {
        let copied = copier.read(&page[..known], (3, 4.0), &mut copies);
        early += usize::from(
            !always
                .read(&page[..known], (3, 0.0), &mut Copies::new(0.0))
                .tokens
                .is_empty()
                && known < start,
        );
        if !copied.tokens.is_empty() {
            first.get_or_insert(known - start);
        }
    }
    assert!(early >= 20, "{early}");
    // The first copy is that of the last run and goes wrong after a token. The next one,
    // from the fifth token on, is right 15 times. Its trial ends after 20 tokens, but a
    // match of 16 does not wait for it.
    assert_eq!(first, Some(16));
    // The next reply of the same kind goes on from there.
    assert!(!Copier::default()
        .read(&[5, 6, 7, 8, 5, 6, 7], (3, 4.0), &mut copies)
        .tokens
        .is_empty());
    assert!(Copier::default()
        .read(&[5, 6, 7, 8, 5, 6, 7], (3, 4.0), &mut Copies::new(0.0))
        .tokens
        .is_empty());
}

#[test]
fn a_reply_goes_on_from_the_copies_of_another() {
    let models = Models::new(2);
    let start = |repeatable| {
        let asked = Reply {
            shape: Shape {
                lookup: Some(3),
                trust: 0.0,
                ..small()
            },
            repeatable,
            ..reply(100, &[])
        };
        Generation::start(Stage::new(&models), vec![0], asked, Seeded::new(4)).unwrap()
    };
    let mut first = start(false);
    while first.next_tokens().unwrap().is_some() {}
    let chance = |copies: &Copies| copies.of(4, 0, Agreement::Unknown);
    let learned = chance(first.copies());
    assert_ne!(learned, chance(&Copies::new(1.0)));
    assert_eq!(
        chance(start(false).learned(first.copies().clone()).copies()),
        learned
    );
    assert_eq!(
        chance(start(true).learned(first.copies().clone()).copies()),
        chance(&Copies::new(1.0))
    );
}

#[test]
fn a_reply_reads_its_prompt_for_copies() {
    let models = Models::new(2);
    let run = |lookup| {
        let asked = Reply {
            shape: Shape {
                lookup,
                trust: 0.0,
                ..small()
            },
            ..reply(400, &[])
        };
        let mut own =
            Generation::start(Stage::new(&models), vec![0], asked, Seeded::new(4)).unwrap();
        while own.next_tokens().unwrap().is_some() {}
        own.end().unwrap().2
    };
    let (without, with) = (run(None), run(Some(3)));
    assert_eq!((without.matches, without.copied), (0, [0; 15]));
    assert!(with.matches > with.cycles / 2 && with.copied[0] > 0);
    assert!(with
        .copied
        .iter()
        .zip(&with.kept)
        .all(|(copied, kept)| copied <= kept));
}

#[test]
fn a_record_fills_each_cycle_with_the_parts_of_the_host() {
    let mut record = Recorder::default();
    record.mark(Doing::Learn, 0.5); // No cycle runs yet.
    record.end(&[], 1.0);
    record.start(1.0);
    record.mark(Doing::Commit, 1.5);
    record.mark(Doing::Lost, 1.25); // It is earlier than the last mark.
    record.running().unwrap().tokens = vec![7, 8];
    record.end(&[0, 1], 2.0);
    record.start(2.0);
    record.mark(Doing::Commit, 2.25);
    // The second cycle has not ended.
    let expected = Cycle {
        span: (1.0, 2.0),
        tokens: vec![7, 8],
        kept: vec![0, 1],
        host: vec![(Doing::Commit, (1.0, 1.5)), (Doing::Test, (1.5, 2.0))],
        ..Cycle::default()
    };
    assert_eq!(record.cycles(), [expected]);
}

#[test]
fn the_draft_gets_flatter_odds_only_when_sampling() {
    let mut scores = vec![f32::NEG_INFINITY; Lattice::SCORES];
    scores[..2].copy_from_slice(&[1.0, 0.0]);
    let ids =
        std::array::from_fn(|level| std::array::from_fn(|place| (100 * level + place) as u32));
    let share = |temperature: f64, flat: f64| {
        let shape = Shape {
            children: 1,
            levels: 1,
            rows: 1,
            flat,
            ..Shape::new(temperature)
        };
        let node = &grow(
            7,
            &Lattice {
                ids: &ids,
                scores: &scores,
            },
            &shape,
            9,
            &[],
            &mut Seeded::new(1),
        )
        .nodes[0];
        node.odds[0] / node.odds[1]
    };
    let near = |found: f64, power: f64| {
        assert!(
            (found.ln() - power).abs() < 1e-6,
            "{found} is not e^{power}"
        )
    };
    near(share(1.0, 1.0), 1.0);
    near(share(1.0, 0.75), 0.75);
    // Half the temperature takes half of it, and a higher one no more.
    near(share(0.5, 0.75), 2.0 * 0.875);
    near(share(2.0, 0.75), 0.5 * 0.75);
    assert!(share(0.0, 0.75).is_infinite() || share(0.0, 0.75) == share(0.0, 1.0));
}
