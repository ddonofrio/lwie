//! The gated rows of a recurrent block in f64, from the products of the reference,
//! and how far rounding in f32 can move each value.

use lwie_qwen4_metal::qwen4;

const HEAD: usize = qwen4::RECURRENT_HEAD as usize;
const HEADS: usize = qwen4::RECURRENT_RANK as usize;
const RAW: usize = qwen4::RECURRENT_QKV as usize;
const KEYS: usize = RAW / 4;
const WIDTH: usize = RAW + HEAD * HEADS;
const EPSILON: f64 = 1e-6;

/// Half a unit in the last place of f32, over the value.
const UNIT: f64 = 1.0 / (1 << 24) as f64;
/// Roundings on the longest way through a sum of 128 products: four in a lane, and
/// 32 lanes that may be added one after another.
const SUM: f64 = 36.0 * UNIT;
/// A few operations in a row, the exponential included.
const FEW: f64 = 8.0 * UNIT;
/// The exponential of a closed gate leaves the range of f32, which gives zero.
const SMALLEST: f64 = 100.0 * f32::MIN_POSITIVE as f64;

pub struct Weights {
    pub taps: Vec<f32>,
    pub a: Vec<f32>,
    pub bias: Vec<f32>,
    pub norm: Vec<f32>,
}

pub struct Rows {
    pub values: Vec<f64>,
    pub bounds: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The sum of the sizes of the terms of `dot`.
fn sizes(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a * b).abs()).sum()
}

fn length(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// A normed query or key and the length of its error.
fn unit(values: &[f64], errors: &[f64]) -> (Vec<f64>, f64) {
    let scale = 1.0 / (dot(values, values) + EPSILON).sqrt();
    (
        values.iter().map(|value| value * scale).collect(),
        2.0 * length(errors) * scale + SUM,
    )
}

/// The bounds are of first order. An update multiplies a row of the state by
/// `decay (1 - beta k k')`, which lengthens no error, because `k` has length one. So
/// the error of a state row, by its length, is at most the sum of what each update
/// adds: the rounding of its terms and the errors of its key, value and gates.
pub fn exact(weights: &Weights, projected: &[f32], gates: &[f32]) -> Rows {
    let rows = projected.len() / WIDTH;
    // The values after the taps and silu, whose slope is at most 1.1, and their errors.
    let (mixed, errors): (Vec<_>, Vec<_>) = (0..rows * RAW)
        .map(|at| {
            let (row, channel) = (at / RAW, at % RAW);
            let (mut sum, mut size) = (0.0, 0.0);
            for tap in (0..4).filter(|tap| row + tap >= 3) {
                let term = f64::from(weights.taps[channel * 4 + tap])
                    * f64::from(projected[(row + tap - 3) * WIDTH + channel]);
                sum += term;
                size += term.abs();
            }
            let value = sum * sigmoid(sum);
            (value, 1.1 * 4.0 * UNIT * size + FEW * value.abs())
        })
        .unzip();

    let mut output = Rows {
        values: vec![0.0; rows * HEADS * HEAD],
        bounds: vec![0.0; rows * HEADS * HEAD],
    };
    for head in 0..HEADS {
        let mut state = vec![0.0; HEAD * HEAD];
        let mut state_errors = [0.0; HEAD];
        for row in 0..rows {
            let (inputs, input_errors) = (&mixed[row * RAW..][..RAW], &errors[row * RAW..][..RAW]);
            let part = |from: usize| {
                let from = from + head * HEAD % KEYS;
                unit(&inputs[from..][..HEAD], &input_errors[from..][..HEAD])
            };
            let ((query, query_error), (key, key_error)) = (part(0), part(KEYS));
            let gates = &gates[row * 2 * HEADS..][..2 * HEADS];
            let beta = sigmoid(gates[head].into());
            let (x, a) = (
                f64::from(gates[HEADS + head]) + f64::from(weights.bias[head]),
                f64::from(weights.a[head]),
            );
            let softplus = x.exp().ln_1p();
            let decay = (softplus * a).exp();
            let decay_error =
                UNIT * (a.abs() * (x.abs() + 4.0 * softplus + 2.0) + (softplus * a).abs()) + FEW;

            let (mut lines, mut line_errors) = ([0.0; HEAD], [0.0; HEAD]);
            for (line, state) in state.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let at = 2 * KEYS + head * HEAD + line;
                let (value, before) = (inputs[at], length(state));
                let (state_key, key_size) = (dot(state, &key), sizes(state, &key));
                let change = (value - decay * state_key) * beta;
                // `S' q = S z + c v`, as the kernel computes it.
                let take = beta * dot(&key, &query);
                let turned: Vec<_> = query
                    .iter()
                    .zip(&key)
                    .map(|(query, key)| decay * (query - take * key))
                    .collect();
                let read = SUM * (sizes(state, &turned) + (take * value).abs())
                    + (before + value.abs()) * (query_error + 2.0 * key_error + SUM);

                state
                    .iter_mut()
                    .zip(&key)
                    .for_each(|(state, key)| *state = *state * decay + change * key);
                state_errors[line] = decay * state_errors[line]
                    + (decay_error + 2.0 * UNIT) * decay * before
                    + beta * (input_errors[at] + decay * (SUM * key_size + before * key_error))
                    + change.abs() * (key_error + FEW)
                    + FEW * beta * (value.abs() + (decay * state_key).abs());
                lines[line] = dot(state, &query);
                line_errors[line] = state_errors[line] + SUM * sizes(state, &query) + read;
            }
            let root = (HEAD as f64).sqrt();
            let scale = 1.0 / (dot(&lines, &lines) / (HEAD * HEAD) as f64 + EPSILON).sqrt() / root;
            // The errors of the whole head move its norm.
            let moved = scale * length(&line_errors) / root + SUM;
            for line in 0..HEAD {
                let gate = sigmoid(projected[row * WIDTH + RAW + head * HEAD + line].into());
                let factor = scale * f64::from(weights.norm[line]) * gate;
                let at = (row * HEADS + head) * HEAD + line;
                output.values[at] = lines[line] * factor;
                output.bounds[at] =
                    (line_errors[line] + lines[line].abs() * moved) * factor.abs() + SMALLEST;
            }
        }
    }
    output
}

/// A sum of 128 products as the kernel adds them for a query or a key: four in a
/// lane, then the lanes. The device may add the lanes in another order.
fn across_group(a: &[f32], b: &[f32]) -> f32 {
    a.chunks(4)
        .zip(b.chunks(4))
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>())
        .sum()
}

/// A state row by a row, as the kernel adds it: 16 sums of eight fused products.
fn across_row(state: &[f32], row: &[f32]) -> f32 {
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

/// The kernel's operations in f32 on the CPU, one row at a time. What the device
/// adds to the rounding of the formulas is its distance from these rows.
pub fn rounded(weights: &Weights, projected: &[f32], gates: &[f32]) -> Vec<f32> {
    let sigmoid = |x: f32| 1.0 / (1.0 + (-x).exp());
    let rows = projected.len() / WIDTH;
    let mixed: Vec<f32> = (0..rows * RAW)
        .map(|at| {
            let (row, channel) = (at / RAW, at % RAW);
            let sum: f32 = (0..4)
                .filter(|tap| row + tap >= 3)
                .map(|tap| {
                    weights.taps[channel * 4 + tap] * projected[(row + tap - 3) * WIDTH + channel]
                })
                .sum();
            sum * sigmoid(sum)
        })
        .collect();
    let root = 1.0 / (HEAD as f32).sqrt();
    let mut output = vec![0.0; rows * HEADS * HEAD];
    for head in 0..HEADS {
        let mut state = vec![0.0; HEAD * HEAD];
        for row in 0..rows {
            let inputs = &mixed[row * RAW..][..RAW];
            let unit = |from: usize| {
                let values = &inputs[from + head * HEAD % KEYS..][..HEAD];
                let scale = 1.0 / (across_group(values, values) + EPSILON as f32).sqrt();
                values.iter().map(|value| value * scale).collect::<Vec<_>>()
            };
            let (query, key) = (unit(0), unit(KEYS));
            let gates = &gates[row * 2 * HEADS..][..2 * HEADS];
            let beta = sigmoid(gates[head]);
            let x = gates[HEADS + head] + weights.bias[head];
            let decay = ((x.max(0.0) + (-x.abs()).exp().ln_1p()) * weights.a[head]).exp();
            let take = beta * across_group(&key, &query);
            let turned: Vec<_> = query
                .iter()
                .zip(&key)
                .map(|(query, key)| decay * (-take).mul_add(*key, *query))
                .collect();
            let mut lines = [0.0; HEAD];
            for (line, state) in state.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                let value = inputs[2 * KEYS + head * HEAD + line];
                lines[line] = take.mul_add(value, across_row(state, &turned)) * root;
                let change = (-decay).mul_add(across_row(state, &key), value) * beta;
                state
                    .iter_mut()
                    .zip(&key)
                    .for_each(|(state, key)| *state = state.mul_add(decay, change * key));
            }
            let scale = 1.0 / (across_group(&lines, &lines) / HEAD as f32 + EPSILON as f32).sqrt();
            for line in 0..HEAD {
                let gate = sigmoid(projected[row * WIDTH + RAW + head * HEAD + line]);
                output[(row * HEADS + head) * HEAD + line] =
                    lines[line] * scale * weights.norm[line] * gate;
            }
        }
    }
    output
}
