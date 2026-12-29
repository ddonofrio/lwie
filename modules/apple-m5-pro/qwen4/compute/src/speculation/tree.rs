//! The tree of a cycle and the test of its guesses.

use super::{Agreement, Chances, Copied, Copies, Draws, Share, CANDIDATES, LEVELS, ROWS};
use std::io;

/// On the recorded replies the draft's guesses add 1.4 to 1.7 tokens to a cycle.
const TRUST: f64 = 4.0;

/// Which trees a request may use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// 0 takes the best candidates and the target's best token.
    pub temperature: f64,
    /// The share of the draft's odds that children are drawn from, best first.
    /// 1 keeps all candidates.
    pub cut: f64,
    /// What the draft's scores are multiplied by at temperature 1. Below 1 the odds are
    /// flatter. Lower temperatures take it in part, and temperature 0 not at all.
    pub flat: f64,
    /// Children of a row. 1 makes chains.
    pub children: usize,
    pub levels: usize,
    pub rows: usize,
    /// The shortest match whose next tokens are guesses too. None copies nothing.
    pub lookup: Option<usize>,
    /// Copies are guesses once the recent ones were right for this many tokens in a
    /// row, on average. 0 takes them from the start.
    pub trust: f64,
    /// When sampling, gives a guess the chance that fits its place among the
    /// children. Without it, the chance that fits temperature 0.
    pub by_place: bool,
    /// By row: how much lower the floor of a row with a sibling before it lies. It
    /// brings fewer new experts than a deeper row.
    pub beside: [f64; ROWS],
}

/// Issue #140: in the replay of four sampled replies, 0.7 to 0.8 gives the most speed.
const FLAT: f64 = 0.75;

impl Shape {
    /// Trees as wide as Splash's, with every candidate of the draft.
    pub fn new(temperature: f64) -> Self {
        Self {
            temperature,
            cut: 1.0,
            flat: FLAT,
            children: 4,
            levels: LEVELS,
            rows: ROWS,
            lookup: None,
            trust: TRUST,
            by_place: true,
            beside: [0.0; ROWS],
        }
    }
}

/// The candidates of a run of the draft.
#[derive(Debug, Clone, Copy)]
pub struct Lattice<'a> {
    /// By level. The candidates of a level are different tokens.
    pub ids: &'a [[u32; CANDIDATES]; LEVELS],
    /// [level][candidate of the level before][candidate]: the score after that
    /// candidate. The first level has place 0 only.
    pub scores: &'a [f32],
}

impl Lattice<'_> {
    pub const SCORES: usize = LEVELS * CANDIDATES * CANDIDATES;

    /// The place of `token` among the candidates of a level, and what that says.
    fn find(&self, level: usize, token: u32) -> (Option<usize>, Agreement) {
        const LEVEL: usize = CANDIDATES * CANDIDATES;
        let known = self
            .scores
            .chunks(LEVEL)
            .nth(level)
            .is_some_and(|scores| scores.iter().any(|score| score.is_finite()));
        if !known {
            return (None, Agreement::Unknown);
        }
        match self.ids[level].iter().position(|&id| id == token) {
            Some(0) => (Some(0), Agreement::Best),
            Some(place) => (Some(place), Agreement::Candidate),
            None => (None, Agreement::Absent),
        }
    }

    /// The odds of a level's candidates after `before`, whole and after the cut.
    /// A score that is not finite has none.
    fn odds(&self, level: usize, before: usize, shape: &Shape) -> [[f64; CANDIDATES]; 2] {
        let start = (level * CANDIDATES + before) * CANDIDATES;
        let scores = &self.scores[start..start + CANDIDATES];
        let best = scores
            .iter()
            .copied()
            .filter(|score| score.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let heat = shape.temperature;
        let temperature = if heat == 0.0 {
            1.0
        } else {
            heat / (1.0 + (shape.flat - 1.0) * heat.min(1.0))
        };
        let mut odds: [f64; CANDIDATES] = std::array::from_fn(|place| {
            let score = scores[place];
            if score.is_finite() {
                ((f64::from(score) - f64::from(best)) / temperature).exp()
            } else {
                0.0
            }
        });
        let total: f64 = odds.iter().sum();
        if total > 0.0 {
            odds.iter_mut().for_each(|share| *share /= total);
        }
        let mut left = odds;
        if shape.cut < 1.0 {
            let mut order: [usize; CANDIDATES] = std::array::from_fn(|place| place);
            order.sort_by(|&a, &b| odds[b].total_cmp(&odds[a]));
            let mut sum = 0.0;
            for place in order {
                if sum > shape.cut {
                    left[place] = 0.0;
                }
                sum += odds[place];
            }
        }
        [odds, left]
    }
}

/// What a tree starts from.
#[derive(Debug, Clone, Copy)]
pub struct Start<'a> {
    /// The last token of the text.
    pub token: u32,
    pub copied: &'a Copied,
    /// Tokens still wanted.
    pub left: usize,
    /// None is wanted after one of these.
    pub stops: &'a [u32],
}

/// A guess after a row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Child {
    pub token: u32,
    /// Its place among the candidates of its level. A copied token may have none.
    pub place: Option<usize>,
    /// Set for a token copied from the text. The others are drawn from the draft.
    pub copied: Option<Agreement>,
    /// The draft's odds of it: among those left to draw if its chance goes by its
    /// place, else before the cut.
    pub odds: f64,
    /// The chance that the text goes on with it after its row.
    pub chance: f64,
    /// What the chances of the children before it left of 1.
    pub cap: f64,
    /// The node of the tree that it became.
    pub node: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub token: u32,
    /// The node before it, which has a lower index.
    pub parent: Option<usize>,
    /// Tokens after the last one of the text.
    pub level: usize,
    /// The chance that every guess up to this one is kept. A row adds a token
    /// with this chance.
    pub chance: f64,
    /// A copied one, then the others in the order drawn. The target tests all of them.
    pub children: Vec<Child>,
    /// Another child of its parent has a row before it, copied or drawn.
    pub beside: bool,
    /// What the children were drawn from, by candidate. A copied child has none.
    pub odds: [f64; CANDIDATES],
    /// Its place among the candidates of the level before, on which the draft's
    /// scores depend. The first node has place 0.
    place: Option<usize>,
    /// Every guess up to this one is a copied token.
    along: bool,
}

impl Node {
    fn new(token: u32) -> Self {
        Self {
            token,
            parent: None,
            level: 0,
            chance: 1.0,
            children: Vec::new(),
            beside: false,
            odds: [0.0; CANDIDATES],
            place: Some(0),
            along: true,
        }
    }
}

/// The rows of a cycle, first those with the most chance above their floor.
#[derive(Debug, Clone, PartialEq)]
pub struct Tree {
    /// More nodes than the pass has rows show whether a larger one would pay.
    pub nodes: Vec<Node>,
    /// The first nodes are the rows of the pass.
    pub rows: usize,
    /// Tokens of the match that the copied guesses come from.
    pub matched: usize,
    /// The `beside` of its shape.
    less: [f64; ROWS],
    ids: [[u32; CANDIDATES]; LEVELS],
}

/// A guess that can become a row.
struct Open {
    parent: usize,
    child: usize,
    chance: f64,
}

impl Tree {
    /// Takes the guess with the most chance above its floor after the other, up to the
    /// rows of `shape`.
    ///
    /// A node has its place before it draws its children. So its own draws never
    /// decide whether it gets a row, which keeps the text exact.
    pub fn grow(
        start: &Start<'_>,
        guesses: &Lattice,
        shape: &Shape,
        (chances, copies): (&Chances, &Copies),
        draws: &mut impl Draws,
    ) -> Self {
        let copied = start.copied;
        let mut tree = Self {
            nodes: Vec::with_capacity(ROWS),
            rows: 1,
            matched: copied.length,
            less: shape.beside,
            ids: *guesses.ids,
        };
        let mut open: Vec<Open> = Vec::new();
        let mut next = Node::new(start.token);
        loop {
            let mut node = next;
            let mut cap = 1.0;
            if let Some(&token) = copied.tokens.get(node.level).filter(|_| node.along) {
                node.copy(token, copied.length, guesses, shape, chances, copies);
                cap -= node.children[0].chance;
            }
            draws.enter(&tree.nodes, &node);
            if node.level < shape.levels.min(LEVELS) {
                node.draw(guesses, shape, chances, cap, draws);
            }
            // The row of a guess gives the token after it, if one is wanted.
            if node.level + 1 < start.left {
                open.extend(
                    node.children
                        .iter()
                        .enumerate()
                        .filter(|(_, child)| !start.stops.contains(&child.token))
                        .map(|(place, child)| Open {
                            parent: tree.nodes.len(),
                            child: place,
                            chance: node.chance * child.chance,
                        }),
                );
            }
            tree.nodes.push(node);
            if tree.nodes.len() >= shape.rows.min(ROWS) {
                break;
            }
            let less = shape.beside[tree.nodes.len()];
            let worth = |guess: &Open| {
                guess.chance
                    + if tree.nodes[guess.parent].has_row() {
                        less
                    } else {
                        0.0
                    }
            };
            // The first of the best ones.
            let best = open
                .iter()
                .enumerate()
                .rev()
                .max_by(|a, b| worth(a.1).total_cmp(&worth(b.1)));
            let Some(taken) = best.map(|(index, _)| index).map(|index| open.remove(index)) else {
                break;
            };
            let index = tree.nodes.len();
            let parent = &mut tree.nodes[taken.parent];
            let beside = parent.has_row();
            let child = &mut parent.children[taken.child];
            child.node = Some(index);
            next = Node {
                parent: Some(taken.parent),
                level: parent.level + 1,
                chance: taken.chance,
                place: child.place,
                beside,
                along: parent.along && child.copied.is_some(),
                ..Node::new(child.token)
            };
        }
        tree.rows = tree.nodes.len();
        tree
    }

    /// Keeps the rows up to the first whose chance is below its floor, and at most
    /// `most`. No later row counts, because its draws would then decide this one.
    /// `floors` are those of rows without a sibling before them.
    pub fn cut(&mut self, most: usize, floors: &[f64; ROWS]) {
        self.rows = 1 + self
            .gains(floors)
            .skip(1)
            .take(most.saturating_sub(1))
            .take_while(|&gain| gain >= 0.0)
            .count();
    }

    /// The chance of each node above its floor.
    pub fn gains<'a>(&'a self, floors: &'a [f64; ROWS]) -> impl Iterator<Item = f64> + 'a {
        self.nodes
            .iter()
            .zip(floors)
            .zip(&self.less)
            .map(|((node, floor), less)| {
                node.chance - floor + if node.beside { *less } else { 0.0 }
            })
    }

    /// The token of each row.
    pub fn tokens(&self) -> Vec<u32> {
        self.nodes[..self.rows]
            .iter()
            .map(|node| node.token)
            .collect()
    }

    /// The row before each row, always an earlier one.
    pub fn parents(&self) -> Vec<Option<usize>> {
        self.nodes[..self.rows]
            .iter()
            .map(|node| node.parent)
            .collect()
    }
}

impl Node {
    /// Whether one of its children is a row already.
    fn has_row(&self) -> bool {
        self.children.iter().any(|child| child.node.is_some())
    }

    /// Adds the copied token as the first child. It comes from the text, so it is
    /// known before anything is drawn.
    fn copy(
        &mut self,
        token: u32,
        length: usize,
        guesses: &Lattice,
        shape: &Shape,
        chances: &Chances,
        copies: &Copies,
    ) {
        let (place, agreement) = guesses.find(self.level, token);
        let mut chance = copies.of(length, self.level, agreement);
        let mut odds = 0.0;
        if let (Some(before), Some(place)) = (self.place, place) {
            odds = guesses.odds(self.level, before, shape)[0][place];
            chance = chance.max(chances.of(self.level, 0, odds, 1.0));
        }
        self.children.push(Child {
            token,
            place,
            copied: Some(agreement),
            odds,
            chance,
            cap: 1.0,
            node: None,
        });
    }

    /// Draws children from the draft's odds without the copied token, which the
    /// target has refused when it tests them. After a token that is no candidate
    /// the draft has no odds.
    fn draw(
        &mut self,
        guesses: &Lattice,
        shape: &Shape,
        chances: &Chances,
        mut cap: f64,
        draws: &mut impl Draws,
    ) {
        let Some(before) = self.place else { return };
        let [whole, mut odds] = guesses.odds(self.level, before, shape);
        if let Some(place) = self.children.first().and_then(|copied| copied.place) {
            odds[place] = 0.0;
        }
        self.odds = odds;
        let mut left = odds;
        for order in 0..shape.children {
            let total: f64 = left.iter().sum();
            if total <= 0.0 {
                break;
            }
            let place = if shape.temperature == 0.0 {
                (0..CANDIDATES)
                    .rev()
                    .max_by(|&a, &b| left[a].total_cmp(&left[b]))
                    .expect("a level has candidates")
            } else {
                draws.pick(&left)
            };
            // The odds that the test compares with the target's.
            let odds = if chances.sampled() {
                left[place] / total
            } else {
                whole[place]
            };
            left[place] = 0.0;
            let chance = chances.of(self.level, order, odds, cap);
            self.children.push(Child {
                token: guesses.ids[self.level][place],
                place: Some(place),
                copied: None,
                odds,
                chance,
                cap,
                node: None,
            });
            cap -= chance;
        }
    }
}

/// What stays of a pass.
#[derive(Debug, Clone, PartialEq)]
pub struct Kept {
    /// The new tokens. The last one is the known token of the next cycle.
    pub tokens: Vec<u32>,
    /// The rows of the pass whose tokens belong to the text, a path from row 0.
    pub rows: Vec<usize>,
    /// How many of the new tokens were guesses.
    pub guesses: usize,
}

/// Tests the guesses of a pass and draws the token after the last one kept.
///
/// A guess is kept with probability min(1, p / q). After a refusal the test goes
/// on with what is left: the target's max(p - q, 0) and the draft's odds without
/// that guess. A copied guess is one with odds q of 1. With the target's odds on
/// one token this keeps the best token only.
pub fn accept(
    tree: &Tree,
    draws: &mut impl Draws,
    mut target: impl FnMut(usize) -> io::Result<Vec<Share>>,
) -> io::Result<Kept> {
    let mut kept = Kept {
        tokens: Vec::new(),
        rows: vec![0],
        guesses: 0,
    };
    let mut row = 0;
    loop {
        let node = &tree.nodes[row];
        let mut odds = target(row)?;
        let total: f64 = odds.iter().map(|share| share.1).sum();
        if !(total > 0.0 && total.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("row {row} has no odds for the next token"),
            ));
        }
        odds.iter_mut().for_each(|share| share.1 /= total);
        let guess = node
            .children
            .iter()
            .enumerate()
            .find(|&(place, child)| keeps(node, place, child, &tree.ids, &mut odds, draws))
            .map(|(_, child)| child);
        let Some(guess) = guess else {
            let weights: Vec<_> = odds.iter().map(|share| share.1).collect();
            kept.tokens.push(odds[draws.pick(&weights)].0);
            return Ok(kept);
        };
        kept.tokens.push(guess.token);
        kept.guesses += 1;
        match guess.node.filter(|&node| node < tree.rows) {
            Some(next) => row = next,
            None => return Ok(kept),
        }
        kept.rows.push(row);
    }
}

/// Whether the target keeps a child. After a refusal `odds` is what is left.
fn keeps(
    node: &Node,
    order: usize,
    child: &Child,
    ids: &[[u32; CANDIDATES]; LEVELS],
    odds: &mut Vec<Share>,
    draws: &mut impl Draws,
) -> bool {
    let mut draft = node.odds;
    node.children[..order]
        .iter()
        .filter_map(|refused| refused.place)
        .for_each(|place| draft[place] = 0.0);
    let total: f64 = draft.iter().sum();
    let guessed = |token| match child.copied {
        Some(_) => f64::from(u8::from(token == child.token)),
        None => ids[node.level]
            .iter()
            .position(|&id| id == token)
            .map_or(0.0, |place| draft[place] / total),
    };
    let wanted = odds
        .iter()
        .find(|share| share.0 == child.token)
        .map_or(0.0, |share| share.1);
    let keep = (wanted / guessed(child.token)).min(1.0);
    if draws.pick(&[keep, 1.0 - keep]) == 0 {
        return true;
    }
    let rest: Vec<_> = odds
        .iter()
        .map(|&(token, share)| (token, (share - guessed(token)).max(0.0)))
        .collect();
    let sum: f64 = rest.iter().map(|share| share.1).sum();
    // Only rounding refuses a guess and leaves nothing: both sides are equal then.
    if sum <= 0.0 {
        return true;
    }
    *odds = rest
        .into_iter()
        .map(|(token, share)| (token, share / sum))
        .collect();
    false
}
