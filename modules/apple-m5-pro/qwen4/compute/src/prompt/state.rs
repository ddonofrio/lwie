//! One value head of the recurrent state over the rows of a prompt, in f64, row
//! after row, and in blocks of rows.
//!
//! A row updates the state by `S' = d S + b (v - d S k) k'` and reads `S' q`. For a
//! block of rows let `m = S k` be what its keys read of the state before it. Row `t`
//! finds there the state times the decays up to it, and the updates of the rows
//! before it in the block, which are multiples of their keys. So every update is a sum
//! over the residuals `v - A m` of the block, with factors that need only the keys,
//! the queries and the gates of its rows. The block then costs three products: the
//! state with the keys and queries, the residuals with the factors, and the updates
//! with the keys.

use crate::decode::{from_bf16, to_bf16};

/// Rows of a block.
pub const BLOCK: usize = 16;
/// A scan in blocks sets its scales anew every so many rows, `FRESH` of
/// recurrent_blocks.metal.
pub const FRESH: usize = 64;
/// Values of a key, a query and a value, and rows and columns of the state.
pub const HEAD: usize = crate::qwen4::RECURRENT_HEAD as usize;

/// What the rows bring for one value head: normed keys and queries, the values, and a
/// decay and a beta for each row.
#[derive(Debug, Clone, Copy)]
pub struct Rows<'a> {
    pub keys: &'a [f32],
    pub queries: &'a [f32],
    pub values: &'a [f32],
    pub decays: &'a [f32],
    pub betas: &'a [f32],
}

/// How the matrix units take the keys and queries of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Keys {
    /// In f32, which only the general registers multiply.
    Whole,
    /// As two numbers in FP16.
    Halves,
    /// Rounded to BF16, as are the values and what the rows read.
    Rounded,
}

fn row<T>(values: &[T], row: usize) -> &[T] {
    &values[row * HEAD..][..HEAD]
}

/// Advances the state and gives what each row reads of it, in f64.
pub fn exact(rows: &Rows<'_>, state: &mut [f64]) -> Vec<f64> {
    let count = rows.decays.len();
    let mut lines = vec![0.0; count * HEAD];
    let wide = |values: &[f32]| {
        values
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>()
    };
    for (at, lines) in lines.chunks_mut(HEAD).enumerate() {
        let (key, query) = (wide(row(rows.keys, at)), wide(row(rows.queries, at)));
        let (decay, beta) = (f64::from(rows.decays[at]), f64::from(rows.betas[at]));
        for ((line, state), &value) in lines
            .iter_mut()
            .zip(state.chunks_mut(HEAD))
            .zip(row(rows.values, at))
        {
            let read: f64 = state.iter().zip(&key).map(|(state, key)| state * key).sum();
            let change = beta * (f64::from(value) - decay * read);
            for (state, key) in state.iter_mut().zip(&key) {
                *state = *state * decay + change * key;
            }
            *line = state
                .iter()
                .zip(&query)
                .map(|(state, query)| state * query)
                .sum();
        }
    }
    lines
}

/// A row of the state times a key or a query, in the order of recurrent.metal.
fn across(state: &[f32], row: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 16];
    for (state, row) in state
        .as_chunks::<16>()
        .0
        .iter()
        .zip(row.as_chunks::<16>().0)
    {
        for ((sum, state), row) in sums.iter_mut().zip(state).zip(row) {
            *sum = state.mul_add(*row, *sum);
        }
    }
    let lane = |at: usize| (sums[at] + sums[at + 1]) + (sums[at + 2] + sums[at + 3]);
    (lane(0) + lane(4)) + (lane(8) + lane(12))
}

/// As `exact`, in the operations of `lwie_prompt_recurrent_scan`.
pub fn by_rows(rows: &Rows<'_>, state: &mut [f32]) -> Vec<f32> {
    let count = rows.decays.len();
    let mut lines = vec![0.0; count * HEAD];
    for (at, lines) in lines.chunks_mut(HEAD).enumerate() {
        let (key, query, decay) = (row(rows.keys, at), row(rows.queries, at), rows.decays[at]);
        let cross: f32 = dot(query, key);
        for ((line, state), &value) in lines
            .iter_mut()
            .zip(state.chunks_mut(HEAD))
            .zip(row(rows.values, at))
        {
            let change = (-decay).mul_add(across(state, key), value) * rows.betas[at];
            *line = decay.mul_add(across(state, query), change * cross);
            for (state, key) in state.iter_mut().zip(key) {
                *state = state.mul_add(decay, change * key);
            }
        }
    }
    lines
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.chunks(4)
        .zip(b.chunks(4))
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>())
        .sum()
}

/// The factors of a block, for a unit residual in each row (the first index).
struct Factors {
    /// In the update of each row, decayed to the end of the block.
    updates: [[f32; BLOCK]; BLOCK],
    /// In what each row reads.
    reads: [[f32; BLOCK]; BLOCK],
    /// The product of the decays up to each row.
    decays: [f32; BLOCK],
    /// What the last of them has lost by rounding.
    rest: f32,
}

/// The recurrence itself, over the rows of the block in place of the state.
fn factors(
    keys: &[[f32; HEAD]],
    queries: &[[f32; HEAD]],
    decays: &[f32],
    betas: &[f32],
) -> Factors {
    let mut factors = Factors {
        updates: [[0.0; BLOCK]; BLOCK],
        reads: [[0.0; BLOCK]; BLOCK],
        decays: [1.0; BLOCK],
        rest: 0.0,
    };
    let (mut reached, mut rest) = (1.0_f32, 0.0_f32);
    for at in 0..BLOCK {
        // A short block ends with rows that change nothing.
        let (decay, beta) = (
            decays.get(at).copied().unwrap_or(1.0),
            betas.get(at).copied().unwrap_or(0.0),
        );
        let product = reached * decay;
        let lost = rest.mul_add(decay, reached.mul_add(decay, -product));
        reached = product + lost;
        rest = lost - (reached - product);
        factors.decays[at] = reached;
        for unit in 0..BLOCK {
            let updates = &mut factors.updates[unit];
            let (mut known, mut read) = (0.0_f32, 0.0_f32);
            for before in 0..at {
                updates[before] *= decay;
                known = dot(&keys[at], &keys[before]).mul_add(updates[before], known);
                read = dot(&queries[at], &keys[before]).mul_add(updates[before], read);
            }
            updates[at] = beta * (f32::from(u8::from(unit == at)) - known);
            factors.reads[unit][at] = dot(&queries[at], &keys[at]).mul_add(updates[at], read);
        }
    }
    factors.rest = rest;
    factors
}

/// A value of up to 2^15 as the sum of two numbers in FP16, and none of the first when
/// it stays whole.
fn halves(value: f32) -> [f32; 2] {
    let high = to_half(value);
    [to_half(value - high), high]
}

/// The nearest number of FP16. Ties go to the even one.
fn to_half(value: f32) -> f32 {
    // One step of FP16 at this size: eleven bits, and none under 2^-24.
    let exponent = ((value.to_bits() >> 23) & 0xFF) as i32 - 127;
    let step = 2.0_f32.powi((exponent - 10).max(-24));
    (value / step).round_ties_even() * step
}

/// The power of two that brings values of up to `most` under 2^15.
fn scale(most: f32) -> f32 {
    2.0_f32.powi(14 - (((most.to_bits() >> 23) & 0xFF) as i32 - 127).max(-60))
}

/// A product of the matrix units: the operands in parts, the small ones first. The
/// product of the two small parts is under the last place of the sum, and left out.
fn product(
    sum: &mut f32,
    left: impl Iterator<Item = [f32; 2]> + Clone,
    right: impl Iterator<Item = [f32; 2]> + Clone,
) {
    for (a, b) in [(0, 1), (1, 0), (1, 1)] {
        for (left, right) in left.clone().zip(right.clone()) {
            *sum = left[a].mul_add(right[b], *sum);
        }
    }
}

/// As `exact`, in the operations of the kernel for blocks of rows.
pub fn by_blocks(rows: &Rows<'_>, state: &mut [f32], form: Keys) -> Vec<f32> {
    let count = rows.decays.len();
    let mut lines = vec![0.0; count * HEAD];
    let rounded = |value: f32| {
        if form == Keys::Rounded {
            from_bf16(to_bf16(value))
        } else {
            value
        }
    };
    // What the products of the decays have lost, as a part of the state.
    let mut carry = 0.0_f32;
    for first in (0..count).step_by(BLOCK) {
        let taken = BLOCK.min(count - first);
        let operands = |values: &[f32]| {
            let mut block = [[0.0_f32; HEAD]; BLOCK];
            for (at, to) in block[..taken].iter_mut().enumerate() {
                for (to, &from) in to.iter_mut().zip(row(values, first + at)) {
                    *to = rounded(from);
                }
            }
            block
        };
        let (keys, queries) = (operands(rows.keys), operands(rows.queries));
        let own = factors(
            &keys,
            &queries,
            &rows.decays[first..first + taken],
            &rows.betas[first..first + taken],
        );
        // A key's values are at most one. 2^14 lifts them to the top of FP16.
        const LIFT: f32 = 16384.0;
        let parted = |value: f32| match form {
            Keys::Whole | Keys::Rounded => [0.0, value],
            Keys::Halves => halves(value * LIFT).map(|part| part / LIFT),
        };
        let split = |value: f32, scale: f32| match form {
            Keys::Whole => [0.0, value],
            _ => halves(value * scale).map(|part| part / scale),
        };
        let end = own.decays[BLOCK - 1];
        let rest = own.rest + carry * end;
        let decay = end + rest;
        carry = if decay > 0.0 {
            (rest - (decay - end)) / decay
        } else {
            0.0
        };
        for (dimension, state) in state.chunks_mut(HEAD).enumerate() {
            let most = scale(largest(state));
            let left = state.iter().map(|&state| split(state, most));
            let read = |row: &[f32; HEAD]| {
                let mut sum = 0.0;
                product(
                    &mut sum,
                    left.clone(),
                    row.iter().map(|&value| parted(value)),
                );
                sum
            };
            let mut residuals = [0.0_f32; BLOCK];
            for at in 0..taken {
                residuals[at] = (-own.decays[at]).mul_add(
                    read(&keys[at]),
                    rounded(row(rows.values, first + at)[dimension]),
                );
            }
            let most = scale(largest(&residuals));
            let left = residuals.iter().map(|&residual| split(residual, most));
            let solve = |factors: &[[f32; BLOCK]; BLOCK], at: usize| {
                let column = factors.map(|factors| factors[at]);
                let most = scale(largest(&column));
                let mut sum = 0.0;
                product(
                    &mut sum,
                    left.clone(),
                    column.into_iter().map(|factor| split(factor, most)),
                );
                sum
            };
            for at in 0..taken {
                lines[(first + at) * HEAD + dimension] =
                    rounded(own.decays[at].mul_add(read(&queries[at]), solve(&own.reads, at)));
            }
            let updates: [f32; BLOCK] = std::array::from_fn(|at| solve(&own.updates, at));
            let most = scale(largest(&updates).max(largest(state)));
            let left = updates.iter().map(|&update| split(update, most));
            for (column, state) in state.iter_mut().enumerate() {
                *state *= decay;
                product(
                    state,
                    left.clone(),
                    keys.iter().map(|key| parted(key[column])),
                );
            }
        }
    }
    lines
}

fn largest(values: &[f32]) -> f32 {
    values.iter().fold(0.0, |most, value| most.max(value.abs()))
}

/// The root mean square of the errors over that of the expected values, in 2^-24.
pub fn distance(expected: &[f64], found: &[f32]) -> f64 {
    assert_eq!(expected.len(), found.len());
    let errors: f64 = expected
        .iter()
        .zip(found)
        .map(|(expected, &found)| (expected - f64::from(found)).powi(2))
        .sum();
    let size: f64 = expected.iter().map(|value| value * value).sum();
    if errors == 0.0 {
        0.0
    } else {
        (errors / size).sqrt() * f64::from(1 << 24)
    }
}
