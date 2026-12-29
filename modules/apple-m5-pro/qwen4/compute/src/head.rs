//! Upper bounds on the scores of the Q6_K output head, to select the best tokens
//! without reading every weight.
//!
//! This is an offline study, not an engine path. A first pass reads a small part
//! of each head row and gives an estimate of its score and an upper bound. The
//! exact scores of a few seed rows give a cutoff, and only the rows whose bound
//! reaches the cutoff need their other bytes. `../../head.md` states the
//! schemes, their costs and the results.
//!
//! The exact score of a row is the f32 that `reference` computes. Every bound
//! holds for that f32, rounding included.

use crate::decode::{q6_k_codes, scale, Format};
use crate::reference::weights::dot;
use std::cmp::Ordering;
use std::io;

/// Tokens that the sampler keeps.
pub const BEST: usize = 20;

const BLOCK: usize = 256;
const BLOCK_BYTES: usize = Format::Q6_K.block_bytes();
/// Weights that share one multiplier.
const GROUP: usize = 16;
const GROUPS: usize = BLOCK / GROUP;
/// Bytes of a block's multipliers and scale.
const SCALE_BYTES: usize = 18;
const CODE_BITS: u32 = 6;

/// `dot` over 2,048 values rounds a product and at most 144 sums on the way of
/// each term, so its error is below 145 · 2^-24 of the product of both norms,
/// 8.7e-6. This margin covers the score, the estimate and the f64 work of a bound.
/// It belongs to the 16 lanes of `dot`, so another order of sums needs its own. It
/// is relative, and leaves out products below the normal range of f32.
const ROUNDING: f64 = 2e-5;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

/// What the first pass reads of each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// The scales as the file stores them, and no code. Every code takes its worst value.
    Scales,
    /// One stored norm for each 16 weights.
    Norms,
    /// The `bits` high bits of each code with the scales, and the products of the
    /// remainder with `directions` stored directions. Stored norms bound what is left.
    Planes { bits: u32, directions: usize },
}

impl Scheme {
    /// Bytes of one row that the first pass reads from the head's own weights.
    pub fn head_bytes(self, width: usize) -> usize {
        match self {
            Self::Scales => width / BLOCK * SCALE_BYTES,
            Self::Norms | Self::Planes { bits: 0, .. } => 0,
            Self::Planes { bits, .. } => width / 8 * bits as usize + width / BLOCK * SCALE_BYTES,
        }
    }

    /// Bytes of one row that the first pass reads beside the head. They take memory.
    pub fn extra_bytes(self, width: usize) -> usize {
        const F32: usize = size_of::<f32>();
        match self {
            Self::Scales => 0,
            // One byte for each norm and their unit.
            Self::Norms => width / GROUP + F32,
            // The norms and their unit, the margin, and the products and their unit.
            Self::Planes { directions, .. } => {
                width / BLOCK + 2 * F32 + if directions > 0 { directions + F32 } else { 0 }
            }
        }
    }

    pub fn first_pass_bytes(self, width: usize) -> usize {
        self.head_bytes(width) + self.extra_bytes(width)
    }

    /// Bytes that complete one row after the first pass.
    pub fn rest_bytes(self, width: usize) -> usize {
        width / BLOCK * BLOCK_BYTES - self.head_bytes(width)
    }
}

/// A Q6_K matrix of one row for each token.
#[derive(Debug)]
pub struct Head {
    packed: Vec<u8>,
    width: usize,
}

impl Head {
    pub fn new(packed: Vec<u8>, width: usize) -> io::Result<Self> {
        if width == 0 || !width.is_multiple_of(BLOCK) {
            return Err(invalid("The head width is not a whole number of blocks"));
        }
        if packed.is_empty() || !packed.len().is_multiple_of(width / BLOCK * BLOCK_BYTES) {
            return Err(invalid("The head is not a whole number of rows"));
        }
        for block in packed.as_chunks::<BLOCK_BYTES>().0 {
            scale(block, BLOCK_BYTES - 2)?;
        }
        Ok(Self { packed, width })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn rows(&self) -> usize {
        self.packed.len() / self.row_bytes()
    }

    pub fn row_bytes(&self) -> usize {
        self.width / BLOCK * BLOCK_BYTES
    }

    fn row(&self, row: usize) -> Row {
        let packed = &self.packed[row * self.row_bytes()..][..self.row_bytes()];
        let mut codes = Vec::with_capacity(self.width);
        let mut scales = Vec::with_capacity(self.width / GROUP);
        for block in packed.as_chunks::<BLOCK_BYTES>().0 {
            let scale = scale(block, BLOCK_BYTES - 2).expect("`new` checked every scale");
            codes.extend(q6_k_codes(block));
            // Exact: 11 and 8 significant bits.
            scales.extend(
                block[192..192 + GROUPS]
                    .iter()
                    .map(|&multiplier| scale * f32::from(multiplier as i8)),
            );
        }
        Row { codes, scales }
    }
}

struct Row {
    codes: Vec<u8>,
    /// Scale times multiplier, for each 16 codes.
    scales: Vec<f32>,
}

impl Row {
    /// The weights when only the `bits` high bits of each code are known. The
    /// low bits take the middle of their range, and with no bits a weight is zero.
    fn known(&self, bits: u32) -> Vec<f32> {
        if bits == 0 {
            return vec![0.0; self.codes.len()];
        }
        let low = CODE_BITS - bits;
        let middle = ((1 << low) - 1) as f32 / 2.0 - 32.0;
        let known = |code: u8| f32::from(code >> low << low) + middle;
        self.codes
            .iter()
            .enumerate()
            .map(|(i, &code)| self.scales[i / GROUP] * known(code))
            .collect()
    }
}

fn dot64(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0.0; 8];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in a.iter().zip(b) {
        for lane in 0..8 {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    lanes.iter().sum::<f64>() + a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum::<f64>()
}

fn norm(values: &[f64]) -> f64 {
    dot64(values, values).sqrt()
}

fn subtract(values: &mut [f64], factor: f64, other: &[f64]) {
    values
        .iter_mut()
        .zip(other)
        .for_each(|(value, other)| *value -= factor * other);
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&value| value.into()).collect()
}

/// The nearest f32 that is not below `value`.
fn up(value: f64) -> f32 {
    let near = value as f32;
    if f64::from(near) < value {
        near.next_up()
    } else {
        near
    }
}

/// Orthonormal directions, best first.
#[derive(Debug)]
pub struct Directions {
    values: Vec<f64>,
    width: usize,
}

impl Directions {
    pub fn none(width: usize) -> Self {
        Self {
            values: Vec::new(),
            width,
        }
    }

    /// The `count` directions that hold most of the energy of the hidden rows, by
    /// subspace iteration. Any orthonormal set gives valid bounds, so the
    /// precision of the iteration changes only how tight they are.
    pub fn fit(hidden: &[f32], width: usize, count: usize) -> io::Result<Self> {
        const ROUNDS: usize = 12;
        if count > width || hidden.is_empty() || !hidden.len().is_multiple_of(width) {
            return Err(invalid(
                "The directions need whole hidden rows and at most one for each value",
            ));
        }
        let rows: Vec<_> = hidden
            .chunks_exact(width)
            .map(|row| {
                let row = widen(row);
                let length = norm(&row).max(f64::MIN_POSITIVE);
                row.iter().map(|value| value / length).collect::<Vec<_>>()
            })
            .collect();
        let mut seed = 1;
        let mut found = Self {
            values: (0..count * width).map(|_| noise(&mut seed)).collect(),
            width,
        };
        found.orthonormalize(&mut seed);
        for _ in 0..ROUNDS {
            parallel(&mut found.values, width, |_, direction| {
                let mut next = vec![0.0; width];
                for row in &rows {
                    subtract(&mut next, -dot64(row, direction), row);
                }
                direction.copy_from_slice(&next);
            });
            found.orthonormalize(&mut seed);
        }
        Ok(found)
    }

    pub fn count(&self) -> usize {
        self.values.len() / self.width
    }

    fn iter(&self) -> impl Iterator<Item = &[f64]> {
        self.values.chunks_exact(self.width)
    }

    fn orthonormalize(&mut self, seed: &mut u64) {
        for index in 0..self.count() {
            let (before, rest) = self.values.split_at_mut(index * self.width);
            let direction = &mut rest[..self.width];
            loop {
                let length = norm(direction);
                // Twice, because the first pass leaves rounding when most cancels.
                for _ in 0..2 {
                    for other in before.chunks_exact(self.width) {
                        subtract(direction, dot64(direction, other), other);
                    }
                }
                let left = norm(direction);
                if left > 1e-9 * length {
                    direction.iter_mut().for_each(|value| *value /= left);
                    break;
                }
                // The hidden rows span fewer directions. Any other one is valid.
                direction.iter_mut().for_each(|value| *value = noise(seed));
            }
        }
    }

    /// Splits `values` into its products with the first `count` directions and the rest.
    fn split(&self, count: usize, values: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut rest = values.to_vec();
        let products = self
            .iter()
            .take(count)
            .map(|direction| {
                let product = dot64(direction, values);
                subtract(&mut rest, product, direction);
                product
            })
            .collect();
        (products, rest)
    }
}

/// Values from -0.5 to 0.5 (splitmix64), the same in every run.
fn noise(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut bits = *state;
    bits = (bits ^ bits >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ bits >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    (bits ^ bits >> 31) as f64 / u64::MAX as f64 - 0.5
}

/// Runs `work` on each piece of `width` items, over all the threads.
fn parallel<T: Send>(items: &mut [T], width: usize, work: impl Fn(usize, &mut [T]) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let share = (items.len() / width).div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (index, items) in items.chunks_mut(share * width).enumerate() {
            let work = &work;
            scope.spawn(move || {
                items
                    .chunks_exact_mut(width)
                    .enumerate()
                    .for_each(|(piece, items)| work(index * share + piece, items));
            });
        }
    });
}

/// Norms in one byte each, rounded up, with their common unit.
#[derive(Debug, Clone, Default)]
struct Norms {
    unit: f32,
    codes: Vec<u8>,
}

impl Norms {
    fn new(values: &[f64], piece: usize) -> Self {
        let norms: Vec<_> = values.chunks_exact(piece).map(norm).collect();
        let unit = up(norms.iter().copied().fold(0.0, f64::max) / 255.0);
        let code = |norm: f64| {
            if unit == 0.0 {
                0
            } else {
                (norm / f64::from(unit)).ceil().min(255.0) as u8
            }
        };
        Self {
            unit,
            codes: norms.into_iter().map(code).collect(),
        }
    }

    /// The most that the values behind these norms can add to a score.
    fn bound(&self, input: &[f64]) -> f64 {
        f64::from(self.unit)
            * self
                .codes
                .iter()
                .zip(input)
                .map(|(&code, norm)| f64::from(code) * norm)
                .sum::<f64>()
    }
}

/// What a scheme keeps for one row beside the head.
#[derive(Debug, Clone, Default)]
struct Extra {
    norms: Norms,
    /// Times the norm of the input: rounding, and the error of `products`.
    margin: f32,
    products: Vec<i8>,
    unit: f32,
}

/// One scheme made ready for a head.
#[derive(Debug)]
pub struct Prepared<'a> {
    scheme: Scheme,
    directions: &'a Directions,
    rows: Vec<Extra>,
}

/// What a bound needs of one hidden row.
struct Input {
    norm: f64,
    /// Sums of the positive values and of the others without their sign, for each 16.
    sums: Vec<[f64; 2]>,
    /// Norms of each 16 values.
    groups: Vec<f64>,
    /// Products with the directions, and the norms of the rest for each block.
    products: Vec<f64>,
    blocks: Vec<f64>,
}

impl<'a> Prepared<'a> {
    pub fn new(head: &Head, scheme: Scheme, directions: &'a Directions) -> io::Result<Self> {
        if let Scheme::Planes {
            bits,
            directions: count,
        } = scheme
        {
            if bits >= CODE_BITS || count > directions.count() || directions.width != head.width {
                return Err(invalid(
                    "A scheme takes fewer than 6 bits and directions that were found",
                ));
            }
        }
        let mut rows = vec![Extra::default(); head.rows()];
        parallel(&mut rows, 1, |row, extra| {
            extra[0] = Self::extra(&head.row(row), scheme, directions)
        });
        Ok(Self {
            scheme,
            directions,
            rows,
        })
    }

    pub fn scheme(&self) -> Scheme {
        self.scheme
    }

    fn extra(row: &Row, scheme: Scheme, directions: &Directions) -> Extra {
        let weights = widen(&row.known(CODE_BITS));
        match scheme {
            Scheme::Scales => Extra::default(),
            Scheme::Norms => Extra {
                norms: Norms::new(&weights, GROUP),
                ..Extra::default()
            },
            Scheme::Planes {
                bits,
                directions: count,
            } => {
                let mut left = weights.clone();
                subtract(&mut left, 1.0, &widen(&row.known(bits)));
                let (products, rest) = directions.split(count, &left);
                let largest = products
                    .iter()
                    .fold(0.0_f64, |most, product| most.max(product.abs()));
                let unit = up(largest / 127.0);
                let codes: Vec<_> = products
                    .iter()
                    .map(|product| {
                        if unit == 0.0 {
                            0
                        } else {
                            (product / f64::from(unit)).round() as i8
                        }
                    })
                    .collect();
                let errors: Vec<_> = products
                    .iter()
                    .zip(&codes)
                    .map(|(product, &code)| product - f64::from(unit) * f64::from(code))
                    .collect();
                Extra {
                    norms: Norms::new(&rest, BLOCK),
                    margin: up(norm(&errors) + ROUNDING * (norm(&weights) + norm(&left))),
                    products: codes,
                    unit,
                }
            }
        }
    }

    fn input(&self, hidden: &[f32]) -> Input {
        let hidden = widen(hidden);
        let count = if let Scheme::Planes { directions, .. } = self.scheme {
            directions
        } else {
            0
        };
        let (products, rest) = self.directions.split(count, &hidden);
        Input {
            norm: norm(&hidden),
            sums: hidden
                .as_chunks::<GROUP>()
                .0
                .iter()
                .map(|values| {
                    let positive = values.iter().filter(|value| **value > 0.0).sum::<f64>();
                    [positive, positive - values.iter().sum::<f64>()]
                })
                .collect(),
            groups: hidden
                .as_chunks::<GROUP>()
                .0
                .iter()
                .map(|values| norm(values))
                .collect(),
            products,
            blocks: rest
                .as_chunks::<BLOCK>()
                .0
                .iter()
                .map(|values| norm(values))
                .collect(),
        }
    }

    /// The estimate and the upper bound of a row's score. `known` is the product
    /// of the hidden row with the weights that the scheme's high bits give.
    fn bound(&self, index: usize, row: &Row, known: f32, input: &Input) -> Bound {
        let extra = &self.rows[index];
        let (estimate, radius) = match self.scheme {
            Scheme::Scales => {
                // The codes go from -32 to 31.
                let most = |(&scale, &[positive, negative]): (&f32, &[f64; 2])| {
                    let (with, against) = if scale > 0.0 {
                        (positive, negative)
                    } else {
                        (negative, positive)
                    };
                    f64::from(scale.abs()) * (31.0 * with + 32.0 * against)
                };
                (
                    0.0,
                    row.scales.iter().zip(&input.sums).map(most).sum::<f64>()
                        * (1.0 + 2.0 * ROUNDING),
                )
            }
            Scheme::Norms => (
                0.0,
                extra.norms.bound(&input.groups) * (1.0 + 2.0 * ROUNDING),
            ),
            Scheme::Planes { .. } => {
                let products = extra
                    .products
                    .iter()
                    .zip(&input.products)
                    .map(|(&code, product)| f64::from(code) * product)
                    .sum::<f64>();
                let estimate = f64::from(known) + f64::from(extra.unit) * products;
                (
                    estimate,
                    extra.norms.bound(&input.blocks) + f64::from(extra.margin) * input.norm,
                )
            }
        };
        Bound {
            estimate: estimate as f32,
            upper: up(estimate + radius),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Bound {
    /// Zero in the schemes that read no code.
    pub estimate: f32,
    /// At least the exact score.
    pub upper: f32,
}

/// Orders tokens as Splash does: the higher score first, then the lower ID.
/// Zeros of both signs are equal.
fn best_first(scores: &[f32], a: u32, b: u32) -> Ordering {
    let order = scores[b as usize]
        .partial_cmp(&scores[a as usize])
        .expect("scores are finite");
    order.then(a.cmp(&b))
}

/// The best `BEST` rows in order.
pub fn best(scores: &[f32]) -> Vec<u32> {
    let mut order: Vec<_> = (0..scores.len() as u32).collect();
    let count = BEST.min(order.len());
    order.select_nth_unstable_by(count - 1, |&a, &b| best_first(scores, a, b));
    order.truncate(count);
    order.sort_unstable_by(|&a, &b| best_first(scores, a, b));
    order
}

/// Every row's exact score and bounds for some hidden rows.
#[derive(Debug)]
pub struct Scores {
    /// For each hidden row, the score of each head row.
    pub exact: Vec<Vec<f32>>,
    /// For each scheme and hidden row, the bound of each head row.
    pub bounds: Vec<Vec<Vec<Bound>>>,
}

impl Scores {
    pub fn new(head: &Head, schemes: &[Prepared], hidden: &[f32]) -> io::Result<Self> {
        if hidden.is_empty()
            || !hidden.len().is_multiple_of(head.width)
            || hidden.iter().any(|value| !value.is_finite())
        {
            return Err(invalid("The hidden rows are not whole and finite"));
        }
        let hidden: Vec<_> = hidden.chunks_exact(head.width).collect();
        let inputs: Vec<Vec<_>> = schemes
            .iter()
            .map(|scheme| hidden.iter().map(|hidden| scheme.input(hidden)).collect())
            .collect();
        // One line for each head row, so that a row is decoded once.
        let line = hidden.len() * (1 + schemes.len());
        let mut lines = vec![Bound::default(); head.rows() * line];
        parallel(&mut lines, line, |index, line| {
            let row = head.row(index);
            let (exact, bounds) = line.split_at_mut(hidden.len());
            let score = |bits| {
                let weights = row.known(bits);
                hidden
                    .iter()
                    .map(|hidden| dot(&weights, hidden))
                    .collect::<Vec<_>>()
            };
            for (bound, score) in exact.iter_mut().zip(score(CODE_BITS)) {
                bound.estimate = score;
            }
            // Schemes with the same high bits share their products.
            let mut known: [Option<Vec<f32>>; CODE_BITS as usize] = Default::default();
            for ((scheme, inputs), bounds) in schemes
                .iter()
                .zip(&inputs)
                .zip(bounds.chunks_exact_mut(hidden.len()))
            {
                let bits = if let Scheme::Planes { bits, .. } = scheme.scheme {
                    bits
                } else {
                    0
                };
                let known = known[bits as usize].get_or_insert_with(|| {
                    if bits == 0 {
                        vec![0.0; hidden.len()]
                    } else {
                        score(bits)
                    }
                });
                for ((bound, &known), input) in bounds.iter_mut().zip(known.iter()).zip(inputs) {
                    *bound = scheme.bound(index, &row, known, input);
                }
            }
        });
        let column = |at: usize| lines.iter().skip(at).step_by(line).copied();
        Ok(Self {
            exact: (0..hidden.len())
                .map(|at| column(at).map(|bound| bound.estimate).collect())
                .collect(),
            bounds: (1..=schemes.len())
                .map(|scheme| {
                    (0..hidden.len())
                        .map(|at| column(scheme * hidden.len() + at).collect())
                        .collect()
                })
                .collect(),
        })
    }

    /// The rows whose first pass looks best: by estimate, and by bound in the
    /// schemes without one.
    pub fn first_pass_best(&self, scheme: usize, position: usize) -> Vec<u32> {
        let bounds = &self.bounds[scheme][position];
        let estimated = bounds.iter().any(|bound| bound.estimate != 0.0);
        best(
            &bounds
                .iter()
                .map(|bound| {
                    if estimated {
                        bound.estimate
                    } else {
                        bound.upper
                    }
                })
                .collect::<Vec<_>>(),
        )
    }

    /// The rows that can be among the best when the exact scores of `seeds` are
    /// known. The lowest of those scores is the cutoff. A row that reaches it
    /// stays, because a tie can go to its lower ID. All the seeds stay. A repeated
    /// seed would set the cutoff too high, so it is refused.
    pub fn survivors(&self, scheme: usize, position: usize, seeds: &[u32]) -> Vec<u32> {
        let exact = &self.exact[position];
        assert!(
            seeds
                .iter()
                .enumerate()
                .all(|(at, seed)| !seeds[..at].contains(seed)),
            "a seed is repeated"
        );
        let cutoff = seeds
            .iter()
            .map(|&row| exact[row as usize])
            .fold(f32::INFINITY, f32::min);
        // Fewer seeds than the selection keeps give no cutoff.
        let cutoff = if seeds.len() < BEST.min(exact.len()) {
            f32::NEG_INFINITY
        } else {
            cutoff
        };
        self.bounds[scheme][position]
            .iter()
            .zip(0..)
            .filter(|(bound, _)| bound.upper >= cutoff)
            .map(|(_, row)| row)
            .collect()
    }
}
